//! Rustls-backed WebSocket protocol transport for the Hyper network session.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use hyper::{HeaderMap, StatusCode};
use rustls::{ClientConfig, RootCertStore};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_tungstenite::{
    Connector, connect_async_tls_with_config,
    tungstenite::{
        self,
        client::IntoClientRequest,
        protocol::{CloseFrame, frame::coding::CloseCode},
    },
};
use tokio_util::sync::CancellationToken;

/// Maximum number of application commands buffered ahead of the socket.
const COMMAND_CAPACITY: usize = 16;

/// Errors produced while constructing or driving a WebSocket.
#[derive(Debug, Error)]
pub enum WebSocketError {
    /// The URL or request headers could not form a WebSocket handshake.
    #[error("invalid WebSocket handshake request: {0}")]
    Request(#[from] tungstenite::Error),
    /// The platform trust store did not contain any usable certificates.
    #[error("native trust store contains no usable certificates: {errors:?}")]
    NativeTrust {
        /// Certificate-loading diagnostics reported by the operating system.
        errors: Vec<rustls_native_certs::Error>,
    },
}

/// Handshake metadata observed before the socket becomes open.
#[derive(Debug)]
pub struct WebSocketHandshake {
    status: StatusCode,
    headers: HeaderMap,
}

impl WebSocketHandshake {
    /// Returns the observed HTTP handshake status.
    pub const fn status(&self) -> StatusCode {
        self.status
    }

    /// Returns all observed handshake response headers.
    pub const fn headers(&self) -> &HeaderMap {
        &self.headers
    }
}

/// One event emitted by the sole WebSocket driver.
#[derive(Debug)]
pub enum WebSocketEvent {
    /// The opening handshake succeeded.
    Open(WebSocketHandshake),
    /// One complete UTF-8 message arrived.
    Text(Vec<u8>),
    /// One complete binary message arrived.
    Binary(Vec<u8>),
    /// A close frame or clean end of stream arrived.
    Closed {
        /// RFC 6455 close code, or 1005 when the peer supplied none.
        code: u16,
        /// UTF-8 close reason.
        reason: String,
    },
    /// The protocol or transport failed terminally.
    Failed(String),
}

impl WebSocketEvent {
    /// Returns whether this event makes all future callbacks illegal.
    pub const fn is_terminal(&self) -> bool {
        matches!(self, Self::Closed { .. } | Self::Failed(_))
    }
}

/// The sole command producer for an active WebSocket.
#[derive(Debug)]
pub struct WebSocketCommands {
    sender: mpsc::Sender<WebSocketCommand>,
    cancellation: CancellationToken,
}

impl WebSocketCommands {
    /// Queues one UTF-8 text message without blocking the caller.
    ///
    /// # Panics
    ///
    /// Panics if the bounded command queue is full. `WebKit` must honor its
    /// own buffered-amount flow control before issuing another send.
    pub fn send_text(&self, text: Vec<u8>) -> bool {
        self.try_send(WebSocketCommand::Text(text))
    }

    /// Queues one binary message without blocking the caller.
    ///
    /// # Panics
    ///
    /// Panics if the bounded command queue is full.
    pub fn send_binary(&self, data: Vec<u8>) -> bool {
        self.try_send(WebSocketCommand::Binary(data))
    }

    /// Queues one close frame. A zero code means no close payload.
    ///
    /// # Panics
    ///
    /// Panics if `WebKit` supplies a close code forbidden on the wire or the
    /// bounded command queue is full.
    pub fn close(&self, code: u16, reason: String) -> bool {
        if code != 0 {
            let code = CloseCode::from(code);
            assert!(
                code.is_allowed(),
                "WebKit supplied a forbidden WebSocket close code"
            );
        }
        self.try_send(WebSocketCommand::Close { code, reason })
    }

    /// Queues one UTF-8 text message without panicking on backpressure or closure.
    ///
    /// # Errors
    ///
    /// Returns a static diagnostic if the socket is closed or its command queue is full.
    pub fn try_send_text_str(&self, text: String) -> Result<(), &'static str> {
        self.try_send_checked(WebSocketCommand::Text(text.into_bytes()))
    }

    /// Queues one binary message without panicking on backpressure or closure.
    ///
    /// # Errors
    ///
    /// Returns a static diagnostic if the socket is closed or its command queue is full.
    pub fn try_send_binary(&self, data: Vec<u8>) -> Result<(), &'static str> {
        self.try_send_checked(WebSocketCommand::Binary(data))
    }

    /// Queues one RFC 6455 close frame without panicking on forbidden codes or backpressure.
    ///
    /// # Errors
    ///
    /// Returns a static diagnostic if `code` is forbidden on the wire, the socket is
    /// already closed, or the command queue is full.
    pub fn try_close(&self, code: u16, reason: String) -> Result<(), &'static str> {
        if code == 0 && !reason.is_empty() {
            return Err("WebSocket close reason requires a non-zero close code");
        }
        if code != 0 && !CloseCode::from(code).is_allowed() {
            return Err("forbidden WebSocket close status code");
        }
        self.try_send_checked(WebSocketCommand::Close { code, reason })
    }

    /// Cancels transport immediately and consumes no queued fallback path.
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    fn try_send(&self, command: WebSocketCommand) -> bool {
        match self.sender.try_send(command) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Closed(_)) => false,
            Err(mpsc::error::TrySendError::Full(_)) => {
                panic!("WebSocket command queue exceeded its bounded capacity")
            }
        }
    }

    fn try_send_checked(&self, command: WebSocketCommand) -> Result<(), &'static str> {
        match self.sender.try_send(command) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => Err("WebSocket connection is closed"),
            Err(mpsc::error::TrySendError::Full(_)) => {
                Err("WebSocket outbound command queue is full")
            }
        }
    }
}

#[derive(Debug)]
enum WebSocketCommand {
    Text(Vec<u8>),
    Binary(Vec<u8>),
    Close { code: u16, reason: String },
}

/// A WebSocket connection before its asynchronous handshake begins.
pub struct CreatedWebSocket {
    request: tungstenite::http::Request<()>,
    connector: Connector,
    commands: mpsc::Receiver<WebSocketCommand>,
    cancellation: CancellationToken,
}

/// Builds a rustls-only WebSocket using native platform roots plus any PEM CA
/// certificates configured via `SSL_CERT_FILE`.
///
/// # Errors
///
/// Returns an error when the request is malformed or the platform exposes no
/// usable trust roots.
///
/// # Panics
///
/// Panics when the selected `rustls` cryptography provider cannot construct
/// its documented default protocol-version set.
pub fn create(
    url: &str,
    headers: &HeaderMap,
) -> Result<(CreatedWebSocket, WebSocketCommands), WebSocketError> {
    create_with_capacity(url, headers, COMMAND_CAPACITY)
}

/// Builds a rustls-only WebSocket with an explicit outbound command-queue
/// capacity, trusting native platform roots plus any PEM CA bundle in
/// `SSL_CERT_FILE`.
///
/// # Errors
///
/// Returns an error when the request is malformed or no usable trust roots can
/// be loaded.
///
/// # Panics
///
/// Panics when the selected `rustls` cryptography provider cannot construct
/// its documented default protocol-version set.
pub fn create_with_capacity(
    url: &str,
    headers: &HeaderMap,
    command_capacity: usize,
) -> Result<(CreatedWebSocket, WebSocketCommands), WebSocketError> {
    let mut request = url.into_client_request()?;
    for (name, value) in headers {
        request.headers_mut().append(name, value.clone());
    }

    let roots = load_websocket_root_store()?;
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let tls = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("aws-lc-rs does not support rustls default protocol versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = Connector::Rustls(Arc::new(tls));
    let (sender, commands) = mpsc::channel(command_capacity.max(1));
    let cancellation = CancellationToken::new();
    Ok((
        CreatedWebSocket {
            request,
            connector,
            commands,
            cancellation: cancellation.clone(),
        },
        WebSocketCommands {
            sender,
            cancellation,
        },
    ))
}

fn load_websocket_root_store() -> Result<RootCertStore, WebSocketError> {
    let certificates = rustls_native_certs::load_native_certs();
    let mut roots = RootCertStore::empty();
    let (_, ignored) = roots.add_parsable_certificates(certificates.certs);

    if let Some(ssl_cert_file) = std::env::var_os("SSL_CERT_FILE")
        && !ssl_cert_file.is_empty()
    {
        match std::fs::read(&ssl_cert_file) {
            Ok(pem_bytes) => match crate::http3::parse_pem_certificates(&pem_bytes) {
                Ok(extra_certs) => {
                    let (added, skipped) = roots.add_parsable_certificates(extra_certs);
                    tracing::debug!(
                        added,
                        skipped,
                        path = ?ssl_cert_file,
                        "loaded SSL_CERT_FILE roots for WebSocket transport"
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        path = ?ssl_cert_file,
                        error = %err,
                        "failed to parse PEM certificates from SSL_CERT_FILE for WebSocket"
                    );
                }
            },
            Err(err) => {
                tracing::warn!(
                    path = ?ssl_cert_file,
                    error = %err,
                    "failed to read SSL_CERT_FILE for WebSocket"
                );
            }
        }
    }

    if roots.is_empty() {
        return Err(WebSocketError::NativeTrust {
            errors: certificates.errors,
        });
    }
    tracing::debug!(ignored, "loaded native roots for WebSocket transport");
    Ok(roots)
}

/// Drives the handshake and all bidirectional messages on one task.
///
/// # Panics
///
/// Panics if `tungstenite` violates its message-stream contract by exposing a
/// raw protocol frame after reassembly.
pub async fn drive(created: CreatedWebSocket, events: async_channel::Sender<WebSocketEvent>) {
    let CreatedWebSocket {
        request,
        connector,
        mut commands,
        cancellation,
    } = created;
    let connected = tokio::select! {
        biased;
        () = cancellation.cancelled() => return,
        result = connect_async_tls_with_config(request, None, true, Some(connector)) => result,
    };
    let (mut socket, response) = match connected {
        Ok(connected) => connected,
        Err(error) => {
            let _result = events.send(WebSocketEvent::Failed(error.to_string())).await;
            return;
        }
    };
    let (parts, _body) = response.into_parts();
    if events
        .send(WebSocketEvent::Open(WebSocketHandshake {
            status: parts.status,
            headers: parts.headers,
        }))
        .await
        .is_err()
    {
        return;
    }

    loop {
        tokio::select! {
            biased;
            () = cancellation.cancelled() => return,
            command = commands.recv() => {
                let Some(command) = command else {
                    return;
                };
                if let Err(error) = socket.send(command.into()).await {
                    let _result = events.send(WebSocketEvent::Failed(error.to_string())).await;
                    return;
                }
            }
            message = socket.next() => {
                let event = match message {
                    Some(Ok(tungstenite::Message::Text(text))) => WebSocketEvent::Text(text.as_bytes().to_vec()),
                    Some(Ok(tungstenite::Message::Binary(data))) => WebSocketEvent::Binary(data.to_vec()),
                    Some(Ok(tungstenite::Message::Close(frame))) => close_event(frame),
                    Some(Ok(tungstenite::Message::Ping(_) | tungstenite::Message::Pong(_))) => continue,
                    Some(Ok(tungstenite::Message::Frame(_))) => panic!("tungstenite exposed a raw frame from its message stream"),
                    Some(Err(error)) => WebSocketEvent::Failed(error.to_string()),
                    None => WebSocketEvent::Closed { code: 1006, reason: String::new() },
                };
                let terminal = event.is_terminal();
                if events.send(event).await.is_err() || terminal {
                    return;
                }
            }
        }
    }
}

fn close_event(frame: Option<CloseFrame>) -> WebSocketEvent {
    frame.map_or_else(
        || WebSocketEvent::Closed {
            code: 1005,
            reason: String::new(),
        },
        |frame| WebSocketEvent::Closed {
            code: frame.code.into(),
            reason: frame.reason.to_string(),
        },
    )
}

impl From<WebSocketCommand> for tungstenite::Message {
    fn from(command: WebSocketCommand) -> Self {
        match command {
            WebSocketCommand::Text(text) => Self::Text(
                String::from_utf8(text)
                    .expect("WebKit supplied non-UTF-8 bytes to sendString")
                    .into(),
            ),
            WebSocketCommand::Binary(data) => Self::Binary(Bytes::from(data)),
            WebSocketCommand::Close { code: 0, reason } => {
                assert!(
                    reason.is_empty(),
                    "a WebSocket close reason requires a close code"
                );
                Self::Close(None)
            }
            WebSocketCommand::Close { code, reason } => Self::Close(Some(CloseFrame {
                code: code.into(),
                reason: reason.into(),
            })),
        }
    }
}
