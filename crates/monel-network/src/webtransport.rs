//! Production WebTransport client over HTTP/3 Extended CONNECT
//! (`:protocol = webtransport`, RFC 9297 / draft-ietf-webtrans-http3).
//!
//! Powered by `zenwave::webtransport` over pure-Rust `quinn` and `rustls 0.23`
//! with bounded datagram channels and deterministic cancellation/teardown.

use std::{
    fmt::{self, Debug, Formatter},
    io,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use bytes::Bytes;
use futures_util::{AsyncRead, AsyncWrite};
use thiserror::Error;
use tokio::{
    runtime::Handle,
    sync::{Mutex, mpsc},
    task::JoinHandle,
};
use tokio_util::sync::CancellationToken;
use zenwave::webtransport::{
    RecvStream as ZenwaveRecvStream, SendStream as ZenwaveSendStream,
    WebTransportError as ZenwaveWebTransportError,
    WebTransportSession as ZenwaveWebTransportSession,
};

pub use zenwave::webtransport::{CloseInfo, CongestionControl, WebTransportConfig};

use crate::http3::ensure_rustls_provider;

/// Default bounded capacity for inbound and outbound WebTransport datagram queues.
pub const DEFAULT_DATAGRAM_CHANNEL_CAPACITY: usize = 64;

/// Bounded channel limits for a [`WebTransportSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebTransportLimits {
    /// Maximum buffered outbound datagrams waiting for QUIC transmission.
    pub outbound_datagrams: usize,
    /// Maximum buffered inbound datagrams waiting for application consumption.
    pub inbound_datagrams: usize,
}

impl Default for WebTransportLimits {
    fn default() -> Self {
        Self {
            outbound_datagrams: DEFAULT_DATAGRAM_CHANNEL_CAPACITY,
            inbound_datagrams: DEFAULT_DATAGRAM_CHANNEL_CAPACITY,
        }
    }
}

/// Errors produced while establishing or driving a WebTransport session.
#[derive(Debug, Error)]
pub enum WebTransportError {
    /// Underlying `zenwave` WebTransport handshake, stream, or protocol error.
    #[error(transparent)]
    Transport(#[from] ZenwaveWebTransportError),
    /// The session or handshake was cancelled before completion.
    #[error("WebTransport operation cancelled")]
    Cancelled,
    /// The bounded outbound datagram queue is full.
    #[error("WebTransport outbound datagram queue is full")]
    DatagramQueueFull,
    /// The bounded datagram driver channel closed.
    #[error("WebTransport session datagram channel closed")]
    ChannelClosed,
    /// A stream payload exceeded the caller's bounded read limit.
    #[error("WebTransport stream exceeded maximum bounded read size of {limit} bytes")]
    ReadLimitExceeded {
        /// Maximum allowed bytes.
        limit: usize,
    },
}

/// Sending half of a WebTransport bidirectional or unidirectional stream.
pub struct WebTransportSendStream {
    inner: ZenwaveSendStream,
}

impl Debug for WebTransportSendStream {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WebTransportSendStream")
            .field("inner", &self.inner)
            .finish()
    }
}

impl WebTransportSendStream {
    /// Writes one chunk of bytes to the QUIC stream.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] if the peer stopped the stream or the
    /// session closed.
    pub async fn write_chunk(&mut self, chunk: Bytes) -> Result<(), WebTransportError> {
        self.inner.write_chunk(chunk).await?;
        Ok(())
    }

    /// Cleanly finishes the send half (`FIN`).
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] if the stream was already closed or reset.
    pub async fn finish(&mut self) -> Result<(), WebTransportError> {
        self.inner.finish().await?;
        Ok(())
    }

    /// Abruptly resets the send half with a WebTransport application error code.
    pub fn reset(&mut self, code: u32) {
        self.inner.reset(code);
    }
}

impl AsyncWrite for WebTransportSendStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_close(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_close(cx)
    }
}

/// Receiving half of a WebTransport bidirectional or unidirectional stream.
pub struct WebTransportRecvStream {
    inner: ZenwaveRecvStream,
}

impl Debug for WebTransportRecvStream {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WebTransportRecvStream")
            .field("inner", &self.inner)
            .finish()
    }
}

impl WebTransportRecvStream {
    /// Reads up to `max_len` bytes, returning `Ok(None)` on clean `FIN`.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] if the peer reset the stream or the
    /// connection closed.
    pub async fn read_chunk(&mut self, max_len: usize) -> Result<Option<Bytes>, WebTransportError> {
        Ok(self.inner.read_chunk(max_len).await?)
    }

    /// Reads the entire stream up to `max_bytes`, failing fast if the peer
    /// exceeds the memory bound.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError::ReadLimitExceeded`] or a transport error.
    pub async fn read_to_end_bounded(
        &mut self,
        max_bytes: usize,
    ) -> Result<Vec<u8>, WebTransportError> {
        let mut output = Vec::new();
        while let Some(chunk) = self.read_chunk(16 * 1024).await? {
            if output.len().saturating_add(chunk.len()) > max_bytes {
                return Err(WebTransportError::ReadLimitExceeded { limit: max_bytes });
            }
            output.extend_from_slice(&chunk);
        }
        Ok(output)
    }

    /// Sends `STOP_SENDING` with a WebTransport application error code.
    pub fn stop(&mut self, code: u32) {
        self.inner.stop(code);
    }
}

impl AsyncRead for WebTransportRecvStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

struct DatagramTasks {
    outbound: JoinHandle<()>,
    inbound: JoinHandle<()>,
}

impl Drop for DatagramTasks {
    fn drop(&mut self) {
        self.outbound.abort();
        self.inbound.abort();
    }
}

/// Active WebTransport session over HTTP/3 Extended CONNECT.
///
/// Supports bidirectional streams, unidirectional streams, and unreliable QUIC
/// datagrams through bounded channels with deterministic cancellation and
/// `CLOSE_WEBTRANSPORT_SESSION` teardown.
pub struct WebTransportSession {
    inner: Arc<ZenwaveWebTransportSession>,
    cancellation: CancellationToken,
    outbound_datagrams: mpsc::Sender<Bytes>,
    inbound_datagrams: Mutex<mpsc::Receiver<Result<Bytes, WebTransportError>>>,
    _tasks: DatagramTasks,
}

impl Debug for WebTransportSession {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WebTransportSession")
            .field("protocol", &self.inner.protocol())
            .field("cancelled", &self.cancellation.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl WebTransportSession {
    /// Connects a WebTransport session using the system `zenwave::Transport`
    /// and default configuration.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] when the URI, QUIC/TLS handshake, or
    /// Extended CONNECT negotiation fails.
    pub async fn connect(uri: &str) -> Result<Self, WebTransportError> {
        ensure_rustls_provider();
        let transport = zenwave::Transport::system();
        Self::connect_with_transport(
            uri,
            &transport,
            WebTransportConfig::default(),
            WebTransportLimits::default(),
            CancellationToken::new(),
        )
        .await
    }

    /// Connects a WebTransport session using an explicit `zenwave::Transport`,
    /// configuration, bounded datagram limits, and cancellation token.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] on cancellation, invalid URI, TLS/QUIC
    /// failure, or Extended CONNECT rejection.
    pub async fn connect_with_transport(
        uri: &str,
        transport: &zenwave::Transport,
        config: WebTransportConfig,
        limits: WebTransportLimits,
        cancellation: CancellationToken,
    ) -> Result<Self, WebTransportError> {
        ensure_rustls_provider();
        if cancellation.is_cancelled() {
            return Err(WebTransportError::Cancelled);
        }

        let session = tokio::select! {
            biased;
            () = cancellation.cancelled() => return Err(WebTransportError::Cancelled),
            result = zenwave::webtransport::connect_with(uri, transport, config) => result?,
        };

        Ok(Self::from_zenwave_session(
            session,
            limits,
            cancellation,
            &Handle::current(),
        ))
    }

    fn from_zenwave_session(
        session: ZenwaveWebTransportSession,
        limits: WebTransportLimits,
        cancellation: CancellationToken,
        runtime: &Handle,
    ) -> Self {
        let inner = Arc::new(session);
        let outbound_capacity = limits.outbound_datagrams.max(1);
        let inbound_capacity = limits.inbound_datagrams.max(1);
        let (outbound_tx, mut outbound_rx) = mpsc::channel::<Bytes>(outbound_capacity);
        let (inbound_tx, inbound_rx) =
            mpsc::channel::<Result<Bytes, WebTransportError>>(inbound_capacity);

        let outbound_session = Arc::clone(&inner);
        let outbound_cancel = cancellation.clone();
        let outbound = runtime.spawn(async move {
            loop {
                let next = tokio::select! {
                    biased;
                    () = outbound_cancel.cancelled() => break,
                    item = outbound_rx.recv() => item,
                };
                let Some(payload) = next else {
                    break;
                };
                if let Err(error) = outbound_session.send_datagram(payload).await {
                    tracing::debug!(%error, "WebTransport outbound datagram send failed");
                    break;
                }
            }
        });

        let inbound_session = Arc::clone(&inner);
        let inbound_cancel = cancellation.clone();
        let inbound = runtime.spawn(async move {
            loop {
                let received = tokio::select! {
                    biased;
                    () = inbound_cancel.cancelled() => break,
                    result = inbound_session.recv_datagram() => result,
                };
                match received {
                    Ok(datagram) => {
                        if inbound_tx.send(Ok(datagram)).await.is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        let _ignored = inbound_tx.send(Err(WebTransportError::from(error))).await;
                        break;
                    }
                }
            }
        });

        Self {
            inner,
            cancellation,
            outbound_datagrams: outbound_tx,
            inbound_datagrams: Mutex::new(inbound_rx),
            _tasks: DatagramTasks { outbound, inbound },
        }
    }

    /// Returns the negotiated `wt-protocol` subprotocol, if any.
    pub fn protocol(&self) -> Option<&str> {
        self.inner.protocol()
    }

    /// Returns the current maximum application payload size for one datagram.
    pub fn max_datagram_size(&self) -> Option<usize> {
        self.inner.max_datagram_size()
    }

    /// Opens a client-initiated bidirectional WebTransport stream.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] if cancelled or the session closed.
    pub async fn open_bi(
        &self,
    ) -> Result<(WebTransportSendStream, WebTransportRecvStream), WebTransportError> {
        let (send, recv) = tokio::select! {
            biased;
            () = self.cancellation.cancelled() => return Err(WebTransportError::Cancelled),
            result = self.inner.open_bi() => result?,
        };
        Ok((
            WebTransportSendStream { inner: send },
            WebTransportRecvStream { inner: recv },
        ))
    }

    /// Accepts the next server-initiated bidirectional WebTransport stream.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] if cancelled or the session closed.
    pub async fn accept_bi(
        &self,
    ) -> Result<(WebTransportSendStream, WebTransportRecvStream), WebTransportError> {
        let (send, recv) = tokio::select! {
            biased;
            () = self.cancellation.cancelled() => return Err(WebTransportError::Cancelled),
            result = self.inner.accept_bi() => result?,
        };
        Ok((
            WebTransportSendStream { inner: send },
            WebTransportRecvStream { inner: recv },
        ))
    }

    /// Opens a client-initiated unidirectional WebTransport send stream.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] if cancelled or the session closed.
    pub async fn open_uni(&self) -> Result<WebTransportSendStream, WebTransportError> {
        let send = tokio::select! {
            biased;
            () = self.cancellation.cancelled() => return Err(WebTransportError::Cancelled),
            result = self.inner.open_uni() => result?,
        };
        Ok(WebTransportSendStream { inner: send })
    }

    /// Accepts the next server-initiated unidirectional WebTransport receive stream.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] if cancelled or the session closed.
    pub async fn accept_uni(&self) -> Result<WebTransportRecvStream, WebTransportError> {
        let recv = tokio::select! {
            biased;
            () = self.cancellation.cancelled() => return Err(WebTransportError::Cancelled),
            result = self.inner.accept_uni() => result?,
        };
        Ok(WebTransportRecvStream { inner: recv })
    }

    /// Enqueues an unreliable WebTransport datagram onto the bounded outbound
    /// channel, validating size limits up front.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] if cancelled, oversized, or closed.
    pub async fn send_datagram(&self, payload: Bytes) -> Result<(), WebTransportError> {
        self.validate_datagram_size(payload.len())?;
        tokio::select! {
            biased;
            () = self.cancellation.cancelled() => Err(WebTransportError::Cancelled),
            result = self.outbound_datagrams.send(payload) => {
                result.map_err(|_| WebTransportError::ChannelClosed)
            }
        }
    }

    /// Attempts to enqueue an unreliable WebTransport datagram without waiting.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError::DatagramQueueFull`] if the bounded queue is
    /// saturated, or another [`WebTransportError`] if oversized or closed.
    pub fn try_send_datagram(&self, payload: Bytes) -> Result<(), WebTransportError> {
        if self.cancellation.is_cancelled() {
            return Err(WebTransportError::Cancelled);
        }
        self.validate_datagram_size(payload.len())?;
        self.outbound_datagrams
            .try_send(payload)
            .map_err(|error| match error {
                mpsc::error::TrySendError::Full(_) => WebTransportError::DatagramQueueFull,
                mpsc::error::TrySendError::Closed(_) => WebTransportError::ChannelClosed,
            })
    }

    /// Receives the next unreliable WebTransport datagram from the bounded
    /// inbound channel.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] if cancelled or the session closed.
    pub async fn recv_datagram(&self) -> Result<Bytes, WebTransportError> {
        let mut guard = self.inbound_datagrams.lock().await;
        let item = tokio::select! {
            biased;
            () = self.cancellation.cancelled() => return Err(WebTransportError::Cancelled),
            item = guard.recv() => item,
        };
        match item {
            Some(result) => result,
            None => Err(WebTransportError::ChannelClosed),
        }
    }

    /// Gracefully closes the session with a `CLOSE_WEBTRANSPORT_SESSION`
    /// capsule and cancels local datagram workers.
    pub fn close(&self, code: u32, reason: impl Into<String>) {
        self.inner.close(code, reason.into());
        self.cancellation.cancel();
    }

    /// Cancels the session immediately and sends a clean close capsule.
    pub fn cancel(&self) {
        self.close(0, "cancelled");
    }

    /// Resolves with [`CloseInfo`] once the remote peer or local close finishes.
    pub async fn closed(&self) -> CloseInfo {
        self.inner.closed().await
    }

    fn validate_datagram_size(&self, len: usize) -> Result<(), WebTransportError> {
        let Some(max) = self.inner.max_datagram_size() else {
            return Err(WebTransportError::Transport(
                ZenwaveWebTransportError::Unsupported,
            ));
        };
        if len > max {
            return Err(WebTransportError::Transport(
                ZenwaveWebTransportError::DatagramTooLarge { len, max },
            ));
        }
        Ok(())
    }
}

impl Drop for WebTransportSession {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

#[cfg(test)]
mod tests {
    use std::{
        net::{IpAddr, Ipv4Addr, SocketAddr},
        sync::Arc,
        time::Duration,
    };

    use bytes::{Buf, Bytes, BytesMut};
    use rcgen::{
        BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair,
    };
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
    use tokio::sync::oneshot;
    use tokio_util::sync::CancellationToken;
    use zenwave::wt::{
        Capsule, CloseInfo, SETTINGS_ENABLE_CONNECT_PROTOCOL, SETTINGS_ENABLE_WEBTRANSPORT,
        SETTINGS_H3_DATAGRAM, SETTINGS_WEBTRANSPORT_MAX_SESSIONS,
        WEBTRANSPORT_BI_STREAM_FRAME_TYPE, WEBTRANSPORT_UNI_STREAM_TYPE, WireError, decode_capsule,
        decode_datagram, decode_varint, encode_datagram, encode_uni_stream_header, encode_varint,
    };

    use super::{WebTransportConfig, WebTransportError, WebTransportLimits, WebTransportSession};
    use crate::http3::ensure_rustls_provider;

    const FRAME_DATA: u64 = 0x00;
    const FRAME_HEADERS: u64 = 0x01;
    const FRAME_SETTINGS: u64 = 0x04;
    const UNI_STREAM_CONTROL: u64 = 0x00;
    const UNI_STREAM_QPACK_ENCODER: u64 = 0x02;
    const UNI_STREAM_QPACK_DECODER: u64 = 0x03;

    struct LoopbackWtPki {
        ca_pem: Vec<u8>,
        leaf_der: CertificateDer<'static>,
        key_der: PrivateKeyDer<'static>,
    }

    impl LoopbackWtPki {
        fn generate() -> Self {
            ensure_rustls_provider();
            let ca_key = KeyPair::generate().expect("CA key");
            let mut ca_params = CertificateParams::default();
            ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
            ca_params
                .distinguished_name
                .push(DnType::CommonName, "Monel WT Loopback CA");
            let ca_cert = ca_params.self_signed(&ca_key).expect("self-sign CA");
            let issuer = Issuer::new(ca_params, ca_key);

            let leaf_key = KeyPair::generate().expect("leaf key");
            let mut leaf_params =
                CertificateParams::new(vec!["localhost".to_owned(), "127.0.0.1".to_owned()])
                    .expect("leaf params");
            leaf_params
                .distinguished_name
                .push(DnType::CommonName, "localhost");
            leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
            let leaf_cert = leaf_params
                .signed_by(&leaf_key, &issuer)
                .expect("sign leaf cert");

            Self {
                ca_pem: ca_cert.pem().into_bytes(),
                leaf_der: leaf_cert.der().clone(),
                key_der: PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf_key.serialize_der())),
            }
        }

        fn transport(&self) -> zenwave::Transport {
            zenwave::Transport::builder()
                .proxy(zenwave::Proxy::none())
                .extra_root_certificates_pem(&self.ca_pem)
                .expect("add WT CA root")
                .build()
                .expect("build WT transport")
        }
    }

    struct LoopbackWtEchoServer {
        endpoint: quinn::Endpoint,
        port: u16,
        close_rx: Option<oneshot::Receiver<CloseInfo>>,
    }

    impl LoopbackWtEchoServer {
        fn start(pki: &LoopbackWtPki) -> Self {
            let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
            let mut tls = rustls::ServerConfig::builder_with_provider(provider)
                .with_protocol_versions(&[&rustls::version::TLS13])
                .expect("TLS 1.3")
                .with_no_client_auth()
                .with_single_cert(vec![pki.leaf_der.clone()], pki.key_der.clone_key())
                .expect("WT server cert");
            tls.alpn_protocols = vec![b"h3".to_vec()];
            let quic_tls =
                quinn::crypto::rustls::QuicServerConfig::try_from(tls).expect("QUIC server config");
            let mut transport_cfg = quinn::TransportConfig::default();
            transport_cfg.datagram_receive_buffer_size(Some(64 * 1024));
            let mut server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_tls));
            server_cfg.transport_config(Arc::new(transport_cfg));

            let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
            let endpoint =
                quinn::Endpoint::server(server_cfg, bind_addr).expect("bind WT server endpoint");
            let port = endpoint.local_addr().expect("WT server local addr").port();
            let (close_tx, close_rx) = oneshot::channel();

            let accept_ep = endpoint.clone();
            let _task = tokio::spawn(async move {
                let mut close_tx = Some(close_tx);
                while let Some(incoming) = accept_ep.accept().await {
                    let close_sender = close_tx.take();
                    let _conn_task = tokio::spawn(async move {
                        if let Ok(conn) = incoming.await {
                            serve_wt_echo_connection(conn, close_sender).await;
                        }
                    });
                }
            });

            Self {
                endpoint,
                port,
                close_rx: Some(close_rx),
            }
        }
    }

    impl Drop for LoopbackWtEchoServer {
        fn drop(&mut self) {
            self.endpoint.close(0_u32.into(), b"test shutdown");
        }
    }

    async fn read_varint(recv: &mut quinn::RecvStream, buf: &mut BytesMut) -> Option<u64> {
        loop {
            match decode_varint(buf) {
                Ok((val, consumed)) => {
                    buf.advance(consumed);
                    return Some(val);
                }
                Err(WireError::UnexpectedEof) => {
                    let mut byte = [0_u8; 1];
                    match recv.read(&mut byte).await {
                        Ok(Some(1)) => buf.extend_from_slice(&byte),
                        _ => return None,
                    }
                }
                Err(_) => return None,
            }
        }
    }

    async fn read_exact(
        recv: &mut quinn::RecvStream,
        buf: &mut BytesMut,
        len: usize,
    ) -> Option<Bytes> {
        while buf.len() < len {
            let need = len - buf.len();
            let mut chunk = vec![0_u8; need.min(4096)];
            match recv.read(&mut chunk).await {
                Ok(Some(read)) if read > 0 => buf.extend_from_slice(&chunk[..read]),
                _ => return None,
            }
        }
        Some(buf.split_to(len).freeze())
    }

    async fn send_wt_server_settings(
        conn: &quinn::Connection,
    ) -> Option<(quinn::SendStream, quinn::SendStream, quinn::SendStream)> {
        let mut ctrl = conn.open_uni().await.ok()?;
        let mut out = BytesMut::new();
        encode_varint(UNI_STREAM_CONTROL, &mut out).ok()?;
        let mut payload = BytesMut::new();
        for &(id, value) in &[
            (SETTINGS_ENABLE_CONNECT_PROTOCOL, 1_u64),
            (SETTINGS_H3_DATAGRAM, 1_u64),
            (SETTINGS_ENABLE_WEBTRANSPORT, 1_u64),
            (SETTINGS_WEBTRANSPORT_MAX_SESSIONS, 4_u64),
        ] {
            encode_varint(id, &mut payload).ok()?;
            encode_varint(value, &mut payload).ok()?;
        }
        encode_varint(FRAME_SETTINGS, &mut out).ok()?;
        encode_varint(u64::try_from(payload.len()).ok()?, &mut out).ok()?;
        out.extend_from_slice(&payload);
        ctrl.write_all(&out).await.ok()?;

        let mut enc = conn.open_uni().await.ok()?;
        enc.write_all(&[u8::try_from(UNI_STREAM_QPACK_ENCODER).ok()?])
            .await
            .ok()?;
        let mut dec = conn.open_uni().await.ok()?;
        dec.write_all(&[u8::try_from(UNI_STREAM_QPACK_DECODER).ok()?])
            .await
            .ok()?;
        Some((ctrl, enc, dec))
    }

    /// Encodes a stateless QPACK response header block with `:status = 200`
    /// (RFC 9204 static table index `0x19` -> `0xc0 | 0x19 = 0xd9`).
    fn encode_qpack_200_response() -> [u8; 3] {
        [0x00, 0x00, 0xc0 | 0x19]
    }

    fn spawn_wt_echo_loops(conn: &quinn::Connection, session_id: u64) {
        let bi_conn = conn.clone();
        let _bi_loop = tokio::spawn(async move {
            while let Ok((mut send, mut recv)) = bi_conn.accept_bi().await {
                let _handler = tokio::spawn(async move {
                    let mut buf = BytesMut::new();
                    let Some(WEBTRANSPORT_BI_STREAM_FRAME_TYPE) =
                        read_varint(&mut recv, &mut buf).await
                    else {
                        return;
                    };
                    let Some(sid) = read_varint(&mut recv, &mut buf).await else {
                        return;
                    };
                    if sid != session_id {
                        return;
                    }
                    if !buf.is_empty() {
                        let _ = send.write_all(&buf.split()).await;
                    }
                    while let Ok(Some(chunk)) = recv.read_chunk(16 * 1024, true).await {
                        if send.write_all(&chunk.bytes).await.is_err() {
                            return;
                        }
                    }
                    let _ = send.finish();
                });
            }
        });

        let uni_conn = conn.clone();
        let _uni_loop = tokio::spawn(async move {
            while let Ok(mut recv) = uni_conn.accept_uni().await {
                let reply_conn = uni_conn.clone();
                let _handler = tokio::spawn(async move {
                    let mut buf = BytesMut::new();
                    let Some(stream_type) = read_varint(&mut recv, &mut buf).await else {
                        return;
                    };
                    if stream_type != WEBTRANSPORT_UNI_STREAM_TYPE {
                        return;
                    }
                    let Some(sid) = read_varint(&mut recv, &mut buf).await else {
                        return;
                    };
                    if sid != session_id {
                        return;
                    }
                    let mut payload = buf.to_vec();
                    while let Ok(Some(chunk)) = recv.read_chunk(16 * 1024, true).await {
                        payload.extend_from_slice(&chunk.bytes);
                    }
                    let Ok(mut send) = reply_conn.open_uni().await else {
                        return;
                    };
                    let mut header = BytesMut::new();
                    encode_uni_stream_header(session_id, &mut header).expect("uni header");
                    if send.write_all(&header).await.is_err() {
                        return;
                    }
                    if send.write_all(&payload).await.is_err() {
                        return;
                    }
                    let _ = send.finish();
                });
            }
        });

        let dgram_conn = conn.clone();
        let _dgram_loop = tokio::spawn(async move {
            while let Ok(raw) = dgram_conn.read_datagram().await {
                if let Ok((sid, payload)) = decode_datagram(raw)
                    && sid == session_id
                    && let Ok(reply) = encode_datagram(session_id, &payload)
                {
                    let _ = dgram_conn.send_datagram(reply);
                }
            }
        });
    }

    async fn serve_wt_echo_connection(
        conn: quinn::Connection,
        close_sender: Option<oneshot::Sender<CloseInfo>>,
    ) {
        let Some(_keep_uni) = send_wt_server_settings(&conn).await else {
            return;
        };

        let Ok((mut connect_send, mut connect_recv)) = conn.accept_bi().await else {
            return;
        };
        let session_id: u64 = connect_recv.id().into();
        let mut cbuf = BytesMut::new();
        let Some(FRAME_HEADERS) = read_varint(&mut connect_recv, &mut cbuf).await else {
            return;
        };
        let Some(hlen) = read_varint(&mut connect_recv, &mut cbuf).await else {
            return;
        };
        let Ok(hlen) = usize::try_from(hlen) else {
            return;
        };
        let Some(_req_headers) = read_exact(&mut connect_recv, &mut cbuf, hlen).await else {
            return;
        };

        let qpack_200 = encode_qpack_200_response();
        let mut resp_frame = BytesMut::new();
        encode_varint(FRAME_HEADERS, &mut resp_frame).expect("frame type");
        encode_varint(
            u64::try_from(qpack_200.len()).expect("len"),
            &mut resp_frame,
        )
        .expect("frame len");
        resp_frame.extend_from_slice(&qpack_200);
        if connect_send.write_all(&resp_frame).await.is_err() {
            return;
        }

        spawn_wt_echo_loops(&conn, session_id);

        let mut cap_buf = BytesMut::new();
        while let Some(frame_type) = read_varint(&mut connect_recv, &mut cbuf).await {
            let Some(frame_len) = read_varint(&mut connect_recv, &mut cbuf).await else {
                break;
            };
            let Ok(frame_len) = usize::try_from(frame_len) else {
                break;
            };
            let Some(payload) = read_exact(&mut connect_recv, &mut cbuf, frame_len).await else {
                break;
            };
            if frame_type == FRAME_DATA {
                cap_buf.extend_from_slice(&payload);
                if let Ok((Capsule::CloseSession(info), _)) = decode_capsule(&cap_buf) {
                    if let Some(tx) = close_sender {
                        let _ = tx.send(info);
                    }
                    let _ = connect_send.finish();
                    return;
                }
            }
        }
    }

    #[tokio::test]
    async fn webtransport_bidirectional_unidirectional_datagram_echo_and_close() {
        let pki = LoopbackWtPki::generate();
        let mut server = LoopbackWtEchoServer::start(&pki);
        let uri = format!("https://localhost:{}/wt", server.port);
        let transport = pki.transport();

        let session = WebTransportSession::connect_with_transport(
            &uri,
            &transport,
            WebTransportConfig::default(),
            WebTransportLimits::default(),
            CancellationToken::new(),
        )
        .await
        .expect("connect WebTransport session");

        // 1. Bidirectional stream echo.
        let (mut bi_send, mut bi_recv) = session.open_bi().await.expect("open_bi");
        bi_send
            .write_chunk(Bytes::from_static(b"bidi-hello-"))
            .await
            .expect("bi write 1");
        bi_send
            .write_chunk(Bytes::from_static(b"world"))
            .await
            .expect("bi write 2");
        bi_send.finish().await.expect("bi finish");
        let bi_echo = bi_recv
            .read_to_end_bounded(1024)
            .await
            .expect("bi read echo");
        assert_eq!(bi_echo, b"bidi-hello-world");

        // 2. Unidirectional stream echo (client uni -> server uni).
        let mut uni_send = session.open_uni().await.expect("open_uni");
        uni_send
            .write_chunk(Bytes::from_static(b"uni-stream-payload"))
            .await
            .expect("uni write");
        uni_send.finish().await.expect("uni finish");
        let mut uni_recv = tokio::time::timeout(Duration::from_secs(3), session.accept_uni())
            .await
            .expect("accept_uni timeout")
            .expect("accept_uni");
        let uni_echo = uni_recv
            .read_to_end_bounded(1024)
            .await
            .expect("uni read echo");
        assert_eq!(uni_echo, b"uni-stream-payload");

        // 3. Unreliable QUIC datagram echo through bounded channels.
        let dgram_payload = Bytes::from_static(b"wt-datagram-ping");
        session
            .send_datagram(dgram_payload.clone())
            .await
            .expect("send_datagram");
        let dgram_echo = tokio::time::timeout(Duration::from_secs(3), session.recv_datagram())
            .await
            .expect("recv_datagram timeout")
            .expect("recv_datagram");
        assert_eq!(dgram_echo, dgram_payload);

        // 4. Clean close with CLOSE_WEBTRANSPORT_SESSION capsule and cancellation behavior.
        session.close(42, "graceful-bye");
        let server_observed = tokio::time::timeout(
            Duration::from_secs(3),
            server.close_rx.take().expect("close receiver"),
        )
        .await
        .expect("server close capsule timeout")
        .expect("server received close capsule");
        assert_eq!(server_observed.code, 42);
        assert_eq!(server_observed.reason.as_str(), "graceful-bye");

        assert!(matches!(
            session.open_bi().await,
            Err(WebTransportError::Cancelled)
        ));
    }

    #[tokio::test]
    async fn webtransport_pre_cancelled_connect_fails_fast() {
        let pki = LoopbackWtPki::generate();
        let transport = pki.transport();
        let token = CancellationToken::new();
        token.cancel();

        let result = WebTransportSession::connect_with_transport(
            "https://localhost:443/wt",
            &transport,
            WebTransportConfig::default(),
            WebTransportLimits::default(),
            token,
        )
        .await;
        assert!(matches!(result, Err(WebTransportError::Cancelled)));
    }
}
