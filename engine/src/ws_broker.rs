//! Process-1 memory-safe `WebSocket` broker for sandboxed `MonelWebCore`.
//!
//! Process 2 runs inside `heel::DenyAll` with zero direct socket or DNS
//! authority. [`WebSocketBroker`] accepts validated `EngineToHost::Ws*` IPC
//! requests, opens `rustls`-backed `ws://` / `wss://` connections through
//! [`monel_network::websocket`] (honoring both platform trust roots and
//! `SSL_CERT_FILE`), streams `HostToEngine::Ws*` events back asynchronously
//! without blocking the Tokio runtime, and revokes all page or session sockets
//! immediately on page teardown, crash, restart, or shutdown.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use hyper::HeaderMap;
use hyper::header::{HeaderName, HeaderValue};
use monel_ipc::{
    HostToEngine, MAX_ERROR_BYTES, MAX_WS_DATA_BYTES, MAX_WS_HEADER_BYTES, MAX_WS_REASON_BYTES,
};
use monel_network::websocket::{self, WebSocketCommands, WebSocketEvent};
use tokio::runtime::Handle;
use tokio::sync::mpsc;
use tracing::{debug, trace, warn};

/// Maximum number of concurrently active brokered `WebSocket` connections per host.
pub const MAX_ACTIVE_WEBSOCKETS: usize = 256;

/// Outbound command queue depth per active `WebSocket` connection.
const WS_COMMAND_QUEUE_CAPACITY: usize = 256;

/// Event channel capacity between the `monel-network` driver and the IPC forwarder.
const WS_EVENT_CHANNEL_CAPACITY: usize = 128;

const SEC_WEBSOCKET_PROTOCOL: &str = "sec-websocket-protocol";
const SEC_WEBSOCKET_EXTENSIONS: &str = "sec-websocket-extensions";

#[derive(Debug)]
struct TrackedWebSocket {
    page_id: u64,
    commands: WebSocketCommands,
}

/// Process-1 broker owning all active `ws://` / `wss://` connections for a
/// sandboxed engine instance.
#[derive(Clone, Debug)]
pub struct WebSocketBroker {
    handle: Handle,
    sockets: Arc<Mutex<BTreeMap<u64, TrackedWebSocket>>>,
}

impl WebSocketBroker {
    /// Creates a new [`WebSocketBroker`] scheduled on `handle`.
    #[must_use]
    pub fn new(handle: Handle) -> Self {
        Self {
            handle,
            sockets: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    /// Returns the number of currently active `WebSocket` connections.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.sockets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Opens a `ws://` or `wss://` connection asynchronously and streams
    /// `HostToEngine::Ws*` replies into `reply_tx`.
    pub fn connect(
        &self,
        ws_id: u64,
        page_id: u64,
        url: &str,
        protocols: &[String],
        reply_tx: mpsc::UnboundedSender<HostToEngine>,
    ) {
        let mut headers = HeaderMap::new();
        if !protocols.is_empty() {
            let joined = protocols.join(", ");
            match HeaderValue::from_str(&joined) {
                Ok(val) => {
                    headers.insert(HeaderName::from_static(SEC_WEBSOCKET_PROTOCOL), val);
                }
                Err(err) => {
                    emit_ws_failure(
                        &reply_tx,
                        ws_id,
                        &format!("invalid Sec-WebSocket-Protocol header: {err}"),
                    );
                    return;
                }
            }
        }

        {
            let map = self
                .sockets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if map.contains_key(&ws_id) {
                emit_ws_failure(
                    &reply_tx,
                    ws_id,
                    &format!("WebSocket id {ws_id} already exists"),
                );
                return;
            }
            if map.len() >= MAX_ACTIVE_WEBSOCKETS {
                emit_ws_failure(
                    &reply_tx,
                    ws_id,
                    &format!("active WebSocket limit ({MAX_ACTIVE_WEBSOCKETS}) reached"),
                );
                return;
            }
        }

        let (created, commands) =
            match websocket::create_with_capacity(url, &headers, WS_COMMAND_QUEUE_CAPACITY) {
                Ok(pair) => pair,
                Err(err) => {
                    emit_ws_failure(&reply_tx, ws_id, &err.to_string());
                    return;
                }
            };

        {
            let mut map = self
                .sockets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if map.contains_key(&ws_id) || map.len() >= MAX_ACTIVE_WEBSOCKETS {
                commands.cancel();
                emit_ws_failure(
                    &reply_tx,
                    ws_id,
                    "WebSocket registration raced with duplicate id or capacity limit",
                );
                return;
            }
            map.insert(ws_id, TrackedWebSocket { page_id, commands });
        }

        let sockets = Arc::clone(&self.sockets);
        let handle = self.handle.clone();
        self.handle.spawn(async move {
            let (event_tx, event_rx) = async_channel::bounded(WS_EVENT_CHANNEL_CAPACITY);
            let driver = handle.spawn(websocket::drive(created, event_tx));
            forward_ws_events(ws_id, event_rx, &reply_tx, &sockets).await;
            let _ = driver.await;
            remove_socket(&sockets, ws_id);
        });
    }

    /// Sends one text (`!binary`) or binary (`binary`) message over `ws_id`.
    pub fn send(
        &self,
        ws_id: u64,
        binary: bool,
        data: Vec<u8>,
        reply_tx: &mpsc::UnboundedSender<HostToEngine>,
    ) {
        let send_result = {
            let map = self
                .sockets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(tracked) = map.get(&ws_id) else {
                trace!(ws_id, "ignoring WsSend for unknown or closed WebSocket");
                return;
            };
            if binary {
                tracked.commands.try_send_binary(data)
            } else {
                match String::from_utf8(data) {
                    Ok(text) => tracked.commands.try_send_text_str(text),
                    Err(_) => Err("WebSocket text frame payload is not valid UTF-8"),
                }
            }
        };

        if let Err(reason) = send_result {
            warn!(ws_id, reason, "WebSocket send rejected");
            let _ = reply_tx.send(HostToEngine::WsError {
                ws_id,
                message: reason.to_owned(),
            });
        }
    }

    /// Initiates an RFC 6455 close handshake on `ws_id`.
    pub fn close(
        &self,
        ws_id: u64,
        code: u16,
        reason: String,
        reply_tx: &mpsc::UnboundedSender<HostToEngine>,
    ) {
        let close_result = {
            let map = self
                .sockets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(tracked) = map.get(&ws_id) else {
                trace!(ws_id, "ignoring WsClose for unknown or closed WebSocket");
                return;
            };
            tracked.commands.try_close(code, reason)
        };

        if let Err(reason) = close_result {
            warn!(ws_id, code, reason, "WebSocket close rejected");
            let _ = reply_tx.send(HostToEngine::WsError {
                ws_id,
                message: reason.to_owned(),
            });
        }
    }

    /// Cancels and removes all `WebSocket` connections owned by `page_id`.
    pub fn revoke_page(&self, page_id: u64) {
        let mut map = self
            .sockets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let doomed: Vec<u64> = map
            .iter()
            .filter_map(|(&id, ws)| (ws.page_id == page_id).then_some(id))
            .collect();
        for id in &doomed {
            if let Some(ws) = map.remove(id) {
                ws.commands.cancel();
            }
        }
        if !doomed.is_empty() {
            debug!(
                page_id,
                count = doomed.len(),
                "revoked page WebSocket connections"
            );
        }
    }

    /// Cancels and removes every active `WebSocket` connection across all pages.
    pub fn cancel_all(&self) {
        let drained = {
            let mut map = self
                .sockets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *map)
        };
        let count = drained.len();
        for (_, ws) in drained {
            ws.commands.cancel();
        }
        if count > 0 {
            debug!(count, "cancelled all active WebSocket connections");
        }
    }
}

async fn forward_ws_events(
    ws_id: u64,
    event_rx: async_channel::Receiver<WebSocketEvent>,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
    sockets: &Arc<Mutex<BTreeMap<u64, TrackedWebSocket>>>,
) {
    while let Ok(event) = event_rx.recv().await {
        match event {
            WebSocketEvent::Open(handshake) => {
                let protocol = extract_header_bounded(
                    handshake.headers(),
                    SEC_WEBSOCKET_PROTOCOL,
                    MAX_WS_HEADER_BYTES,
                );
                let extensions = extract_header_bounded(
                    handshake.headers(),
                    SEC_WEBSOCKET_EXTENSIONS,
                    MAX_WS_HEADER_BYTES,
                );
                if reply_tx
                    .send(HostToEngine::WsOpened {
                        ws_id,
                        protocol,
                        extensions,
                    })
                    .is_err()
                {
                    cancel_socket(sockets, ws_id);
                    return;
                }
            }
            WebSocketEvent::Text(data) => {
                if !forward_ws_payload(ws_id, false, data, reply_tx, sockets) {
                    return;
                }
            }
            WebSocketEvent::Binary(data) => {
                if !forward_ws_payload(ws_id, true, data, reply_tx, sockets) {
                    return;
                }
            }
            WebSocketEvent::Closed { code, reason } => {
                let bounded_reason = truncate_utf8(&reason, MAX_WS_REASON_BYTES);
                let _ = reply_tx.send(HostToEngine::WsClosed {
                    ws_id,
                    clean: code != 1006,
                    code,
                    reason: bounded_reason,
                });
                return;
            }
            WebSocketEvent::Failed(message) => {
                emit_ws_failure(reply_tx, ws_id, &message);
                return;
            }
        }
    }
}

fn forward_ws_payload(
    ws_id: u64,
    binary: bool,
    data: Vec<u8>,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
    sockets: &Arc<Mutex<BTreeMap<u64, TrackedWebSocket>>>,
) -> bool {
    if data.len() > MAX_WS_DATA_BYTES {
        let _ = reply_tx.send(HostToEngine::WsError {
            ws_id,
            message: format!(
                "inbound WebSocket message length {} exceeds maximum {MAX_WS_DATA_BYTES} bytes",
                data.len()
            ),
        });
        let _ = reply_tx.send(HostToEngine::WsClosed {
            ws_id,
            clean: false,
            code: 1009,
            reason: "message too large".to_owned(),
        });
        cancel_socket(sockets, ws_id);
        return false;
    }
    if reply_tx
        .send(HostToEngine::WsMessage {
            ws_id,
            binary,
            data,
        })
        .is_err()
    {
        cancel_socket(sockets, ws_id);
        return false;
    }
    true
}

fn emit_ws_failure(reply_tx: &mpsc::UnboundedSender<HostToEngine>, ws_id: u64, message: &str) {
    let bounded = truncate_utf8(message, MAX_ERROR_BYTES);
    let _ = reply_tx.send(HostToEngine::WsError {
        ws_id,
        message: bounded,
    });
    let _ = reply_tx.send(HostToEngine::WsClosed {
        ws_id,
        clean: false,
        code: 1006,
        reason: String::new(),
    });
}

fn extract_header_bounded(headers: &HeaderMap, name: &str, max_bytes: usize) -> String {
    headers
        .get(name)
        .and_then(|val| val.to_str().ok())
        .map_or_else(String::new, |s| truncate_utf8(s, max_bytes))
}

fn truncate_utf8(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input[..end].to_owned()
}

fn cancel_socket(sockets: &Arc<Mutex<BTreeMap<u64, TrackedWebSocket>>>, ws_id: u64) {
    if let Some(ws) = sockets
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&ws_id)
    {
        ws.commands.cancel();
    }
}

fn remove_socket(sockets: &Arc<Mutex<BTreeMap<u64, TrackedWebSocket>>>, ws_id: u64) {
    sockets
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&ws_id);
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    /// Minimal RFC 6455 SHA-1 + Base64 helper for the loopback test server.
    fn compute_ws_accept(client_key: &str) -> String {
        let mut input = client_key.as_bytes().to_vec();
        input.extend_from_slice(b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
        let digest = sha1_bytes(&input);
        base64_encode(&digest)
    }

    fn sha1_bytes(data: &[u8]) -> [u8; 20] {
        let mut state: [u32; 5] = [
            0x6745_2301,
            0xEFCD_AB89,
            0x98BA_DCFE,
            0x1032_5476,
            0xC3D2_E1F0,
        ];
        let bit_len = (data.len() as u64) * 8;
        let mut msg = data.to_vec();
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());

        for chunk in msg.as_chunks::<64>().0 {
            let mut schedule = [0_u32; 80];
            for (idx, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
                schedule[idx] = u32::from_be_bytes(*word);
            }
            for round in 16..80 {
                schedule[round] = (schedule[round - 3]
                    ^ schedule[round - 8]
                    ^ schedule[round - 14]
                    ^ schedule[round - 16])
                    .rotate_left(1);
            }
            let [mut h0, mut h1, mut h2, mut h3, mut h4] = state;
            for (round, &word) in schedule.iter().enumerate() {
                let (mix, constant) = match round {
                    0..=19 => ((h1 & h2) | ((!h1) & h3), 0x5A82_7999_u32),
                    20..=39 => (h1 ^ h2 ^ h3, 0x6ED9_EBA1_u32),
                    40..=59 => ((h1 & h2) | (h1 & h3) | (h2 & h3), 0x8F1B_BCDC_u32),
                    _ => (h1 ^ h2 ^ h3, 0xCA62_C1D6_u32),
                };
                let temp = h0
                    .rotate_left(5)
                    .wrapping_add(mix)
                    .wrapping_add(h4)
                    .wrapping_add(constant)
                    .wrapping_add(word);
                h4 = h3;
                h3 = h2;
                h2 = h1.rotate_left(30);
                h1 = h0;
                h0 = temp;
            }
            state[0] = state[0].wrapping_add(h0);
            state[1] = state[1].wrapping_add(h1);
            state[2] = state[2].wrapping_add(h2);
            state[3] = state[3].wrapping_add(h3);
            state[4] = state[4].wrapping_add(h4);
        }
        let mut out = [0_u8; 20];
        for (idx, word) in state.iter().enumerate() {
            out[idx * 4..(idx + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn base64_encode(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = u32::from(chunk[0]);
            let b1 = chunk.get(1).copied().map_or(0, u32::from);
            let b2 = chunk.get(2).copied().map_or(0, u32::from);
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(n & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    async fn spawn_loopback_ws_echo_server() -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback ws listener");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let mut req_buf = vec![0_u8; 4096];
            let Ok(n) = stream.read(&mut req_buf).await else {
                return;
            };
            let req = String::from_utf8_lossy(&req_buf[..n]);
            let key = req
                .lines()
                .find_map(|line| {
                    let (name, val) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("sec-websocket-key")
                        .then(|| val.trim().to_owned())
                })
                .expect("Sec-WebSocket-Key header");
            let accept = compute_ws_accept(&key);
            let response = format!(
                "HTTP/1.1 101 Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {accept}\r\n\
                 Sec-WebSocket-Protocol: echo\r\n\r\n"
            );
            if stream.write_all(response.as_bytes()).await.is_err() {
                return;
            }

            // Read masked client frames (< 126 bytes) and echo them back unmasked.
            loop {
                let mut hdr = [0_u8; 2];
                if stream.read_exact(&mut hdr).await.is_err() {
                    break;
                }
                let opcode = hdr[0] & 0x0F;
                let len = (hdr[1] & 0x7F) as usize;
                let mut mask = [0_u8; 4];
                if stream.read_exact(&mut mask).await.is_err() {
                    break;
                }
                let mut payload = vec![0_u8; len];
                if stream.read_exact(&mut payload).await.is_err() {
                    break;
                }
                for (i, byte) in payload.iter_mut().enumerate() {
                    *byte ^= mask[i % 4];
                }

                let mut reply = vec![0x80 | opcode, u8::try_from(payload.len()).unwrap_or(0)];
                reply.extend_from_slice(&payload);
                let _ = stream.write_all(&reply).await;
                if opcode == 0x8 {
                    break;
                }
            }
        });
        format!("ws://{addr}/echo")
    }

    #[tokio::test]
    async fn ws_broker_echoes_text_binary_and_clean_close() {
        let url = spawn_loopback_ws_echo_server().await;
        let broker = WebSocketBroker::new(Handle::current());
        let (tx, mut rx) = mpsc::unbounded_channel();

        broker.connect(1, 1, &url, &["echo".to_owned()], tx.clone());
        let opened = rx.recv().await.expect("WsOpened");
        assert_eq!(
            opened,
            HostToEngine::WsOpened {
                ws_id: 1,
                protocol: "echo".to_owned(),
                extensions: String::new(),
            }
        );

        broker.send(1, false, b"hello monel".to_vec(), &tx);
        let text_reply = rx.recv().await.expect("text echo");
        assert_eq!(
            text_reply,
            HostToEngine::WsMessage {
                ws_id: 1,
                binary: false,
                data: b"hello monel".to_vec(),
            }
        );

        broker.send(1, true, vec![1, 2, 3, 4], &tx);
        let bin_reply = rx.recv().await.expect("binary echo");
        assert_eq!(
            bin_reply,
            HostToEngine::WsMessage {
                ws_id: 1,
                binary: true,
                data: vec![1, 2, 3, 4],
            }
        );

        // Invalid UTF-8 on text frame fails cleanly without panicking.
        broker.send(1, false, vec![0xFF, 0xFE], &tx);
        let err_reply = rx.recv().await.expect("invalid utf8 error");
        assert!(matches!(err_reply, HostToEngine::WsError { ws_id: 1, .. }));

        broker.close(1, 1000, "bye".to_owned(), &tx);
        let closed = rx.recv().await.expect("WsClosed");
        assert_eq!(
            closed,
            HostToEngine::WsClosed {
                ws_id: 1,
                clean: true,
                code: 1000,
                reason: "bye".to_owned(),
            }
        );
    }

    #[tokio::test]
    async fn ws_broker_revokes_page_and_cancels_all_sockets() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let broker = WebSocketBroker::new(Handle::current());
        let (tx, _rx) = mpsc::unbounded_channel();

        let hang_url = format!("ws://{addr}/hang");
        broker.connect(10, 1, &hang_url, &[], tx.clone());
        broker.connect(20, 2, &hang_url, &[], tx);
        assert_eq!(broker.active_count(), 2);

        broker.revoke_page(1);
        assert_eq!(broker.active_count(), 1);

        broker.cancel_all();
        assert_eq!(broker.active_count(), 0);
    }
}
