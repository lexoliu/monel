//! Zenwave (`native-backend` + `compio` driver), QUIC/HTTP/3, WebTransport,
//! WebRTC brokering, and rustls production transport for the `WebKit` `NetworkProcess`.

#![forbid(unsafe_code)]

pub mod encoding;
pub mod hsts;
pub mod http3;
#[forbid(unsafe_code)]
pub mod webrtc_broker;
pub mod websocket;
pub mod webtransport;

pub use webrtc_broker::{
    BundlePolicy, DataChannelConfig, DataChannelEvent, DataChannelId, DataChannelPayload,
    DataChannelSnapshot, DataChannelState, IceAddress, IceCandidateType, IceGatheringState,
    IcePolicy, IceProtocol, IceServerConfig, IceTcpType, IceTransportPolicy, MediaDirection,
    PageRevocationReport, ParsedIceCandidate, ParsedSdp, PeerConnectionConfig, PeerConnectionId,
    PeerConnectionSnapshot, PeerConnectionState, SdpMediaKind, SdpMediaSection, SdpType,
    SignalingState, WebRtcBroker, WebRtcError, WebRtcPeerEvent, validate_ice_candidate,
    validate_sdp,
};

use std::{
    convert::Infallible,
    error::Error as StdError,
    fmt::{self, Debug, Formatter},
    num::NonZeroU64,
    path::PathBuf,
    pin::Pin,
    sync::{Arc, OnceLock},
    task::{Context, Poll},
    time::Duration,
};

use async_stream::stream;
use bytes::Bytes;
use futures_util::StreamExt;
use http_body_util::{BodyExt, Empty, StreamBody, combinators::UnsyncBoxBody};
use hyper::{
    HeaderMap, Method, Request, StatusCode, Uri, Version,
    body::{Body, Frame, SizeHint},
    header::{CONTENT_LENGTH, HeaderValue},
};
use thiserror::Error;
use tokio::{
    fs::File,
    io::{AsyncReadExt, AsyncSeekExt},
    sync::mpsc,
};
use tokio_util::sync::CancellationToken;
use zenwave::{Body as ZenwaveBody, BodyFrame, Endpoint};

use crate::{
    encoding::{
        ContentEncodingError, DecodedFrameState, DecodedStep, apply_default_accept_encoding,
        prepare_response_decoder,
    },
    hsts::{HstsError, HstsRequestPolicy, HstsService},
    http3::{
        AltSvcCache, AltSvcOrigin, Http3Error, Http3ResponseStream, Http3Session,
        ensure_rustls_provider, load_native_root_store, parse_pem_certificates,
    },
    webtransport::{
        WebTransportConfig, WebTransportError, WebTransportLimits, WebTransportSession,
    },
};

/// Error type accepted by every streaming upload body.
pub type RequestBodyError = Box<dyn StdError + Send + Sync>;

/// Upload body accepted by the production network transport.
pub type RequestBody = UnsyncBoxBody<Bytes, RequestBodyError>;

/// Boxes a streaming upload body for Hyper without buffering it.
pub fn request_body<BodyType>(body: BodyType) -> RequestBody
where
    BodyType: Body<Data = Bytes> + Send + 'static,
    BodyType::Error: StdError + Send + Sync + 'static,
{
    body.map_err(|error| -> RequestBodyError { Box::new(error) })
        .boxed_unsync()
}

fn empty_request_body() -> RequestBody {
    Empty::<Bytes>::new()
        .map_err(|never: Infallible| -> RequestBodyError { match never {} })
        .boxed_unsync()
}

const UPLOAD_READ_CHUNK_SIZE: usize = 64 * 1024;
const UPLOAD_READ_CHUNK_SIZE_U64: u64 = 64 * 1024;

/// One ordered segment in a streaming HTTP upload.
#[derive(Debug)]
pub enum NetworkUploadElement {
    /// Bytes already owned by `WebCore`.
    Data(Bytes),
    /// A byte range read asynchronously from a file.
    File(NetworkUploadFile),
    /// A bounded stream whose producer is `WebCore`.
    Pending(mpsc::Receiver<Bytes>),
}

/// Exact asynchronous file range used by an HTTP upload.
#[derive(Debug)]
pub struct NetworkUploadFile {
    path: PathBuf,
    offset: u64,
    length: Option<u64>,
}

impl NetworkUploadFile {
    /// Creates a file segment. `None` streams from `offset` through EOF.
    pub fn new(path: PathBuf, offset: u64, length: Option<u64>) -> Self {
        Self {
            path,
            offset,
            length,
        }
    }
}

/// An upload that states the length `WebCore` already knows.
///
/// Hyper frames a body of unknown length with chunked transfer-encoding.
/// HTTP/1.0 does not define chunked, so an upload that cannot state its length
/// cannot be sent to a server that answers 1.0 at all: the request never
/// reaches the wire. Every upload element except a producer-driven stream knows
/// its length before the body starts, so report it and let Hyper send a
/// content length instead.
struct SizedUpload {
    inner: RequestBody,
    length: u64,
}

impl Body for SizedUpload {
    type Data = Bytes;
    type Error = RequestBodyError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(context)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::with_exact(self.length)
    }
}

/// The exact length of an upload, when every element declares one.
fn upload_length(elements: &[NetworkUploadElement]) -> Option<u64> {
    elements.iter().try_fold(0_u64, |total, element| {
        let length = match element {
            NetworkUploadElement::Data(data) => u64::try_from(data.len()).ok()?,
            NetworkUploadElement::File(file) => file.length?,
            NetworkUploadElement::Pending(_) => return None,
        };
        total.checked_add(length)
    })
}

/// Creates a request body that preserves form-data element order while
/// reading file ranges asynchronously with bounded memory.
///
/// # Panics
///
/// Panics only if the target cannot represent a 64 KiB read size as `usize`
/// or `u64`, which excludes every supported Monel target.
pub fn upload_request_body(elements: Vec<NetworkUploadElement>) -> RequestBody {
    let length = upload_length(&elements);
    let stream = stream! {
        for element in elements {
            match element {
                NetworkUploadElement::Data(data) => {
                    if !data.is_empty() {
                        yield Ok::<Frame<Bytes>, std::io::Error>(Frame::data(data));
                    }
                }
                NetworkUploadElement::File(file) => {
                    let mut source = match File::open(&file.path).await {
                        Ok(source) => source,
                        Err(error) => {
                            yield Err(error);
                            return;
                        }
                    };
                    if let Err(error) = source.seek(std::io::SeekFrom::Start(file.offset)).await {
                        yield Err(error);
                        return;
                    }
                    let mut remaining = file.length.unwrap_or(u64::MAX);
                    let mut buffer = vec![0; UPLOAD_READ_CHUNK_SIZE];
                    while remaining > 0 {
                        let capacity = usize::try_from(remaining.min(UPLOAD_READ_CHUNK_SIZE_U64))
                            .expect("bounded upload read size fits usize");
                        let read = match source.read(&mut buffer[..capacity]).await {
                            Ok(read) => read,
                            Err(error) => {
                                yield Err(error);
                                return;
                            }
                        };
                        if read == 0 {
                            if file.length.is_some() {
                                yield Err(std::io::Error::new(
                                    std::io::ErrorKind::UnexpectedEof,
                                    "upload file ended before its declared range",
                                ));
                                return;
                            }
                            break;
                        }
                        remaining -= u64::try_from(read).expect("upload read size fits u64");
                        yield Ok(Frame::data(Bytes::copy_from_slice(&buffer[..read])));
                    }
                }
                NetworkUploadElement::Pending(mut receiver) => {
                    while let Some(data) = receiver.recv().await {
                        if !data.is_empty() {
                            yield Ok(Frame::data(data));
                        }
                    }
                }
            }
        }
    };
    let body = request_body(StreamBody::new(stream));
    match length {
        Some(length) => SizedUpload {
            inner: body,
            length,
        }
        .boxed_unsync(),
        None => body,
    }
}

/// Errors produced while constructing or executing the production transport.
#[derive(Debug, Error)]
pub enum NetworkError {
    /// Native trust roots could not be loaded.
    #[error("failed to load native trust roots: {0}")]
    NativeTrust(#[from] std::io::Error),
    /// Zenwave native (`compio`) transport rejected or failed the request.
    #[error("Zenwave native request failed: {0}")]
    Transport(#[from] zenwave::Error),
    /// Response body streaming failed.
    #[error("response body failed: {0}")]
    Body(#[from] zenwave::BodyError),
    /// Hyper rejected the HTTP request structure.
    #[error("invalid HTTP request: {0}")]
    Http(#[from] hyper::http::Error),
    /// HSTS policy could not be loaded, stored, or applied.
    #[error("HSTS processing failed: {0}")]
    Hsts(#[from] HstsError),
    /// HTTP/3 or QUIC transport failed.
    #[error("HTTP/3 transport failed: {0}")]
    Http3(#[from] Http3Error),
    /// WebTransport session failed.
    #[error("WebTransport failed: {0}")]
    WebTransport(#[from] WebTransportError),
    /// Response `Content-Encoding` header or compressed stream was invalid.
    #[error("response content decoding failed: {0}")]
    ContentEncoding(#[from] ContentEncodingError),
}

/// Nonzero task identity supplied by `WebKit`'s `NetworkProcess`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NetworkTaskIdentifier(NonZeroU64);

impl NetworkTaskIdentifier {
    /// Creates an identity allocated by the owning `NetworkProcess`.
    pub const fn new(identifier: NonZeroU64) -> Self {
        Self(identifier)
    }

    /// Returns the integer serialized through `WebKit` IPC.
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }
}

mod task_state {
    pub trait Sealed {}
}

/// Legal compile-time state of one Hyper data task.
pub trait DataTaskState: task_state::Sealed {}

/// Request has been constructed but not sent.
pub struct Created {
    session: NetworkSessionHyper,
    request: Request<RequestBody>,
    hsts_policy: HstsRequestPolicy,
}

/// Response headers have arrived and the body is streaming.
pub struct Receiving {
    response: Box<ReceivingResponse>,
}

enum ReceivingBody {
    Native(ZenwaveBody),
    Http3(Http3ResponseStream),
}

struct ReceivingResponse {
    metadata: NetworkResponseMetadata,
    body: ReceivingBody,
    decoding: DecodedFrameState,
}

/// Response body and trailers completed normally.
#[derive(Debug)]
pub struct Completed;

/// Cancellation won the task's terminal-state race.
#[derive(Debug)]
pub struct Cancelled;

/// A transport failure ended the task.
#[derive(Debug)]
pub struct Failed;

/// HSTS consumed the HTTP request and produced an HTTPS redirect target.
#[derive(Debug)]
pub struct HstsUpgraded;

impl task_state::Sealed for Created {}
impl task_state::Sealed for Receiving {}
impl task_state::Sealed for Completed {}
impl task_state::Sealed for Cancelled {}
impl task_state::Sealed for Failed {}
impl task_state::Sealed for HstsUpgraded {}
impl DataTaskState for Created {}
impl DataTaskState for Receiving {}
impl DataTaskState for Completed {}
impl DataTaskState for Cancelled {}
impl DataTaskState for Failed {}
impl DataTaskState for HstsUpgraded {}

/// A Hyper request whose legal operations are selected by `State`.
pub struct NetworkDataTaskHyper<State: DataTaskState> {
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
    state: State,
}

impl<State: DataTaskState> Debug for NetworkDataTaskHyper<State> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NetworkDataTaskHyper")
            .field("identifier", &self.identifier)
            .field("state", &std::any::type_name::<State>())
            .finish_non_exhaustive()
    }
}

impl<State: DataTaskState> NetworkDataTaskHyper<State> {
    /// Returns the stable `WebKit` task identifier.
    pub const fn identifier(&self) -> NetworkTaskIdentifier {
        self.identifier
    }
}

/// A consuming cancellation decision. It cannot be cloned or resolved twice.
#[derive(Debug)]
pub struct NetworkTaskCancellation {
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
}

/// A connection-pool warmup that sends no HTTP request.
pub struct NetworkPreconnectTask {
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
    session: NetworkSessionHyper,
    uri: Uri,
}

/// Terminal result of a connection-pool warmup.
#[derive(Debug)]
pub enum NetworkPreconnectResult {
    /// DNS, transport, TLS, and protocol negotiation completed and the
    /// connection is available in the session pool.
    Completed,
    /// Cancellation became terminal before the connection was ready.
    Cancelled,
}

impl NetworkTaskCancellation {
    pub(crate) const fn new(
        identifier: NetworkTaskIdentifier,
        cancellation: CancellationToken,
    ) -> Self {
        Self {
            identifier,
            cancellation,
        }
    }

    /// Returns the task that this decision controls.
    pub const fn identifier(&self) -> NetworkTaskIdentifier {
        self.identifier
    }

    /// Consumes the only cancellation decision and wakes any active transport
    /// operation.
    pub fn cancel(self) {
        tracing::debug!(task = %self.identifier.get(), "cancelling request");
        self.cancellation.cancel();
    }
}

/// Immutable response metadata captured at the observed header event.
#[derive(Debug)]
pub struct NetworkResponseMetadata {
    status: StatusCode,
    version: Version,
    headers: HeaderMap,
    expected_content_length: Option<u64>,
}

impl NetworkResponseMetadata {
    pub(crate) const fn new(
        status: StatusCode,
        version: Version,
        headers: HeaderMap,
        expected_content_length: Option<u64>,
    ) -> Self {
        Self {
            status,
            version,
            headers,
            expected_content_length,
        }
    }

    /// Returns the observed HTTP response status.
    pub const fn status(&self) -> StatusCode {
        self.status
    }

    /// Returns the negotiated HTTP version.
    pub const fn version(&self) -> Version {
        self.version
    }

    /// Returns all response headers without normalization loss.
    pub const fn headers(&self) -> &HeaderMap {
        &self.headers
    }

    pub(crate) const fn headers_mut(&mut self) -> &mut HeaderMap {
        &mut self.headers
    }

    pub(crate) const fn clear_expected_content_length(&mut self) {
        self.expected_content_length = None;
    }

    /// Returns Hyper's validated exact response-body length when the framing
    /// makes it known before streaming begins.
    pub const fn expected_content_length(&self) -> Option<u64> {
        self.expected_content_length
    }
}

/// A streaming Hyper response frame.
#[derive(Debug)]
pub enum NetworkResponseFrame {
    /// Ordered response body bytes.
    Data(Bytes),
    /// Final HTTP trailers.
    Trailers(HeaderMap),
}

/// Result of starting a created request.
#[derive(Debug)]
pub enum NetworkTaskStart {
    /// Headers arrived and streaming can begin.
    Receiving(NetworkDataTaskHyper<Receiving>),
    /// Cancellation became terminal before headers arrived.
    Cancelled(NetworkDataTaskHyper<Cancelled>),
    /// HSTS consumed the request before transport and supplied an HTTPS target.
    HstsUpgrade {
        /// Upgraded target that `WebKit` must expose as a synthetic redirect.
        target: Uri,
        /// Proof that the original HTTP task reached its terminal state.
        task: NetworkDataTaskHyper<HstsUpgraded>,
    },
}

/// Result of consuming one response-frame transition.
#[derive(Debug)]
pub enum NetworkTaskProgress {
    /// One frame arrived and the returned task remains the sole receiving
    /// authority.
    Frame(NetworkResponseFrame, NetworkDataTaskHyper<Receiving>),
    /// End of stream became terminal.
    Completed(NetworkDataTaskHyper<Completed>),
    /// Cancellation became terminal.
    Cancelled(NetworkDataTaskHyper<Cancelled>),
}

/// Terminal transport failure paired with the task's failed state.
#[derive(Debug, Error)]
#[error("{error}")]
pub struct NetworkTaskFailure {
    error: NetworkError,
    task: NetworkDataTaskHyper<Failed>,
}

impl NetworkTaskFailure {
    /// Returns the transport error.
    pub const fn error(&self) -> &NetworkError {
        &self.error
    }

    /// Consumes the failure and returns proof that the task is terminal.
    pub fn into_failed_task(self) -> NetworkDataTaskHyper<Failed> {
        self.task
    }
}

fn cancelled_start(
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
) -> NetworkTaskStart {
    NetworkTaskStart::Cancelled(NetworkDataTaskHyper {
        identifier,
        cancellation,
        state: Cancelled,
    })
}

fn failed_start(
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
    error: NetworkError,
) -> NetworkTaskFailure {
    NetworkTaskFailure {
        error,
        task: NetworkDataTaskHyper {
            identifier,
            cancellation,
            state: Failed,
        },
    }
}

/// The single production HTTP/1.1, HTTP/2, HTTP/3, WebTransport, and TLS
/// session used by `NetworkProcess`, driven by `zenwave::backend::NativeBackend`
/// on `compio` (`io_uring` on Linux, `kqueue` on macOS, IOCP on Windows).
#[derive(Clone)]
pub struct NetworkSessionHyper {
    runtime: tokio::runtime::Handle,
    hsts: HstsService,
    zenwave_transport: zenwave::Transport,
    zenwave_backend: zenwave::backend::NativeBackend,
    alt_svc: AltSvcCache,
    http3: Arc<OnceLock<Http3Session>>,
    use_quinn_alt_svc_intercept: bool,
}

fn to_zenwave_request(request: Request<RequestBody>) -> zenwave::Request {
    let (mut parts, mut body) = request.into_parts();
    let exact_len = body.size_hint().exact();
    if let Some(len) = exact_len
        && len > 0
        && !parts.headers.contains_key(CONTENT_LENGTH)
        && let Ok(value) = HeaderValue::from_str(&len.to_string())
    {
        parts.headers.insert(CONTENT_LENGTH, value);
    }
    let zenwave_body = if exact_len == Some(0) {
        ZenwaveBody::empty()
    } else {
        let (tx, rx) = async_channel::bounded::<Result<BodyFrame, std::io::Error>>(4);
        tokio::spawn(async move {
            while let Some(item) = body.frame().await {
                let frame = match item {
                    Ok(frame) => match frame.into_data() {
                        Ok(data) => Ok(BodyFrame::Data(data)),
                        Err(frame) => match frame.into_trailers() {
                            Ok(trailers) => Ok(BodyFrame::Trailers(trailers)),
                            Err(_) => Err(std::io::Error::other("unsupported HTTP request frame")),
                        },
                    },
                    Err(error) => Err(std::io::Error::other(error.to_string())),
                };
                if tx.send(frame).await.is_err() {
                    break;
                }
            }
        });
        ZenwaveBody::from_frames(rx)
    };
    zenwave::Request::from_parts(parts, zenwave_body)
}

impl NetworkSessionHyper {
    /// Constructs a session using `zenwave` (`native-backend` + `compio`),
    /// rustls, native trust roots, HTTP/1.1, HTTP/2, HTTP/3 (QUIC), and
    /// WebTransport. No alternative HTTP or TLS backend is installed.
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::NativeTrust`] or [`NetworkError::Http3`] when
    /// system trust roots or QUIC cannot be initialized.
    pub fn new() -> Result<Self, NetworkError> {
        Self::with_hsts_storage(&tokio::runtime::Handle::current(), None)
    }

    /// Constructs a session with an optional persistent HSTS directory owned
    /// by the supplied Tokio runtime.
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::NativeTrust`] or [`NetworkError::Http3`] when
    /// system trust roots or QUIC cannot be initialized.
    pub fn with_hsts_storage(
        runtime: &tokio::runtime::Handle,
        storage_directory: Option<PathBuf>,
    ) -> Result<Self, NetworkError> {
        ensure_rustls_provider();
        let zenwave_transport = zenwave::Transport::builder()
            .build()
            .map_err(|error| NetworkError::Http3(Http3Error::Zenwave(error.to_string())))?;
        let zenwave_backend = zenwave::backend::NativeBackend::new(zenwave_transport.clone());
        Ok(Self {
            runtime: runtime.clone(),
            hsts: HstsService::new(runtime, storage_directory),
            zenwave_transport,
            zenwave_backend,
            alt_svc: AltSvcCache::new(),
            http3: Arc::new(OnceLock::new()),
            use_quinn_alt_svc_intercept: false,
        })
    }

    /// Constructs a session trusting additional PEM-encoded CA certificates on
    /// both HTTP/1.1/HTTP/2 and HTTP/3/WebTransport paths.
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError`] when trust roots, PEM certificates, or QUIC
    /// transport setup fails.
    pub fn with_extra_roots_pem(
        runtime: &tokio::runtime::Handle,
        storage_directory: Option<PathBuf>,
        pem: &[u8],
        quic_connect_timeout: Duration,
    ) -> Result<Self, NetworkError> {
        ensure_rustls_provider();
        let mut roots = load_native_root_store()?;
        let extra = parse_pem_certificates(pem)?;
        let (added, _) = roots.add_parsable_certificates(extra);
        if added == 0 {
            return Err(NetworkError::Http3(Http3Error::InvalidCertificate(
                "PEM input contained no valid X.509 certificates".to_owned(),
            )));
        }
        let http3 = Http3Session::from_shared_roots_with_extra_pem(
            runtime,
            Arc::new(roots),
            pem,
            quic_connect_timeout,
        )?;
        let zenwave_transport = http3.zenwave_transport().clone();
        let zenwave_backend = http3.zenwave_backend().clone();
        let alt_svc = http3.alt_svc().clone();
        let cell = Arc::new(OnceLock::new());
        let _ = cell.set(http3);
        Ok(Self {
            runtime: runtime.clone(),
            hsts: HstsService::new(runtime, storage_directory),
            zenwave_transport,
            zenwave_backend,
            alt_svc,
            http3: cell,
            use_quinn_alt_svc_intercept: true,
        })
    }

    /// Returns the session's shared HTTP/3 (QUIC) transport and connection pool.
    ///
    /// Lazily initializes the auxiliary `quinn` session on first explicit use so
    /// standard `zenwave` sessions never pay a synchronous system-Keychain dump
    /// on startup.
    ///
    /// # Panics
    ///
    /// Panics if native trust roots or QUIC sockets cannot be initialized on
    /// explicit first access.
    pub fn http3(&self) -> &Http3Session {
        self.http3.get_or_init(|| {
            ensure_rustls_provider();
            let roots = Arc::new(
                load_native_root_store()
                    .expect("failed to load native trust roots for explicit HTTP/3 session"),
            );
            Http3Session::from_shared_roots(&self.runtime, roots, Duration::from_millis(1500))
                .expect("failed to initialize explicit HTTP/3 session")
        })
    }

    /// Returns the session's bounded LRU `Alt-Svc` cache.
    pub const fn alt_svc(&self) -> &AltSvcCache {
        &self.alt_svc
    }

    /// Establishes a WebTransport session sharing this session's trust store
    /// and proxy policy.
    ///
    /// # Errors
    ///
    /// Returns [`WebTransportError`] on cancellation, invalid URI, TLS/QUIC
    /// failure, or Extended CONNECT rejection.
    pub async fn webtransport(
        &self,
        uri: &str,
        config: WebTransportConfig,
        cancellation: CancellationToken,
    ) -> Result<WebTransportSession, WebTransportError> {
        WebTransportSession::connect_with_transport(
            uri,
            &self.zenwave_transport,
            config,
            WebTransportLimits::default(),
            cancellation,
        )
        .await
    }

    /// Creates one typed request task and its single consuming cancellation
    /// decision.
    pub fn data_task(
        &self,
        identifier: NetworkTaskIdentifier,
        request: Request<RequestBody>,
        hsts_policy: HstsRequestPolicy,
    ) -> (NetworkDataTaskHyper<Created>, NetworkTaskCancellation) {
        let cancellation = CancellationToken::new();
        (
            NetworkDataTaskHyper {
                identifier,
                cancellation: cancellation.clone(),
                state: Created {
                    session: self.clone(),
                    request,
                    hsts_policy,
                },
            },
            NetworkTaskCancellation {
                identifier,
                cancellation,
            },
        )
    }

    /// Creates a typed preconnect operation and its single consuming
    /// cancellation decision.
    pub fn preconnect_task(
        &self,
        identifier: NetworkTaskIdentifier,
        uri: Uri,
    ) -> (NetworkPreconnectTask, NetworkTaskCancellation) {
        let cancellation = CancellationToken::new();
        (
            NetworkPreconnectTask {
                identifier,
                cancellation: cancellation.clone(),
                session: self.clone(),
                uri,
            },
            NetworkTaskCancellation {
                identifier,
                cancellation,
            },
        )
    }

    /// Creates a typed GET task without buffering a request body.
    ///
    /// # Errors
    ///
    /// Returns a request-construction error for an invalid URI.
    pub fn get_data_task(
        &self,
        identifier: NetworkTaskIdentifier,
        uri: Uri,
        hsts_policy: HstsRequestPolicy,
    ) -> Result<(NetworkDataTaskHyper<Created>, NetworkTaskCancellation), NetworkError> {
        self.request_data_task(
            identifier,
            Method::GET,
            uri,
            HeaderMap::new(),
            empty_request_body(),
            hsts_policy,
        )
    }

    /// Creates a typed task for an arbitrary HTTP method and header map
    /// without buffering a request body.
    ///
    /// # Errors
    ///
    /// Returns a request-construction error for an invalid request target or
    /// header combination.
    pub fn request_data_task(
        &self,
        identifier: NetworkTaskIdentifier,
        method: Method,
        uri: Uri,
        headers: HeaderMap,
        body: RequestBody,
        hsts_policy: HstsRequestPolicy,
    ) -> Result<(NetworkDataTaskHyper<Created>, NetworkTaskCancellation), NetworkError> {
        let mut request = Request::builder().method(method).uri(uri).body(body)?;
        *request.headers_mut() = headers;
        Ok(self.data_task(identifier, request, hsts_policy))
    }

    /// Executes a streaming request through `zenwave::backend::NativeBackend`
    /// (`compio` driver) and returns immediately after response headers arrive.
    ///
    /// # Errors
    ///
    /// Returns a typed Zenwave transport failure.
    pub async fn request(
        &self,
        request: Request<RequestBody>,
    ) -> Result<zenwave::Response, NetworkError> {
        tracing::debug!(
            method = %request.method(),
            scheme = ?request.uri().scheme_str(),
            authority = ?request.uri().authority(),
            "starting request over zenwave native compio backend"
        );
        let mut native_request = to_zenwave_request(request);
        let mut backend = self.zenwave_backend.clone();
        Ok(backend.respond(&mut native_request).await?)
    }

    /// Convenience streaming GET used by diagnostics and transport tests.
    ///
    /// # Errors
    ///
    /// Returns a typed request-construction or transport error.
    pub async fn get(&self, uri: Uri) -> Result<zenwave::Response, NetworkError> {
        let request = Request::get(uri).body(empty_request_body())?;
        self.request(request).await
    }
}

impl NetworkPreconnectTask {
    /// Warms DNS and any cached HTTP/3 (QUIC) endpoint for the target origin
    /// without transmitting an HTTP request.
    ///
    /// # Errors
    ///
    /// Returns a transport error when the URI is invalid or DNS resolution
    /// fails.
    pub async fn start(self) -> Result<NetworkPreconnectResult, NetworkError> {
        tracing::debug!(
            task = %self.identifier.get(),
            scheme = ?self.uri.scheme_str(),
            authority = ?self.uri.authority(),
            "preconnecting"
        );
        let scheme = self.uri.scheme_str().unwrap_or("");
        let default_port = match scheme {
            "http" => 80,
            "https" => 443,
            _ => {
                return Err(NetworkError::NativeTrust(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("unsupported preconnect scheme `{scheme}`"),
                )));
            }
        };
        let host = self
            .uri
            .host()
            .ok_or_else(|| {
                NetworkError::NativeTrust(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "preconnect URI is missing a host",
                ))
            })?
            .to_owned();
        let port = self.uri.port_u16().unwrap_or(default_port);

        if self.session.use_quinn_alt_svc_intercept
            && let Some(origin) = AltSvcOrigin::from_uri(&self.uri)
            && let Some(endpoint) = self.session.alt_svc.lookup(&origin)
        {
            self.session.http3().warm_origin(origin, endpoint.port);
        }

        tokio::select! {
            biased;
            () = self.cancellation.cancelled() => Ok(NetworkPreconnectResult::Cancelled),
            resolved = tokio::net::lookup_host((host.as_str(), port)) => {
                let _ = resolved?;
                Ok(NetworkPreconnectResult::Completed)
            }
        }
    }
}

impl NetworkDataTaskHyper<Created> {
    /// Sends the request and makes either receiving, cancellation, or failure
    /// terminal first.
    ///
    /// # Errors
    ///
    /// Returns the Hyper failure paired with a failed-state task.
    pub async fn start(self) -> Result<NetworkTaskStart, NetworkTaskFailure> {
        let Self {
            identifier,
            cancellation,
            state,
        } = self;
        let Created {
            session,
            request,
            hsts_policy,
        } = state;
        let request_uri = request.uri().clone();
        let upgraded = tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                return Ok(cancelled_start(identifier, cancellation));
            }
            result = session.hsts.upgraded_uri(&request_uri, hsts_policy) => result,
        };
        let upgraded = upgraded.map_err(|error| {
            failed_start(identifier, cancellation.clone(), NetworkError::Hsts(error))
        })?;
        if let Some(target) = upgraded {
            return Ok(NetworkTaskStart::HstsUpgrade {
                target,
                task: NetworkDataTaskHyper {
                    identifier,
                    cancellation,
                    state: HstsUpgraded,
                },
            });
        }
        let mut request = request;
        apply_default_accept_encoding(request.headers_mut());
        let request_method = request.method().clone();
        if let Some((origin, udp_port)) = select_http3_target(&session, &request_uri, &request) {
            match try_start_http3(
                &session,
                identifier,
                &cancellation,
                &request_uri,
                &request_method,
                hsts_policy,
                &origin,
                udp_port,
                request,
            )
            .await
            {
                Http3Attempt::Finished(result) => return result,
                Http3Attempt::Fallback(fallback_request) => request = fallback_request,
            }
        }

        let response = tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                return Ok(cancelled_start(identifier, cancellation));
            }
            response = session.request(request) => response,
        };
        match response {
            Ok(response) => {
                finalize_hyper_response(
                    &session,
                    identifier,
                    cancellation,
                    &request_uri,
                    &request_method,
                    hsts_policy,
                    response,
                )
                .await
            }
            Err(error) => Err(failed_start(identifier, cancellation, error)),
        }
    }
}

async fn finalize_hyper_response(
    session: &NetworkSessionHyper,
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
    request_uri: &Uri,
    request_method: &Method,
    hsts_policy: HstsRequestPolicy,
    response: zenwave::Response,
) -> Result<NetworkTaskStart, NetworkTaskFailure> {
    let (mut parts, body) = response.into_parts();
    let hsts_result = tokio::select! {
        biased;
        () = cancellation.cancelled() => {
            return Ok(cancelled_start(identifier, cancellation));
        }
        result = session.hsts.observe_secure_response(request_uri, &parts.headers, hsts_policy) => result,
    };
    hsts_result.map_err(|error| {
        failed_start(identifier, cancellation.clone(), NetworkError::Hsts(error))
    })?;
    if let Some(origin) = AltSvcOrigin::from_uri(request_uri) {
        session.alt_svc.observe_headers(&origin, &parts.headers);
        if session.use_quinn_alt_svc_intercept
            && let Some(endpoint) = session.alt_svc.lookup(&origin)
        {
            session.http3().warm_origin(origin, endpoint.port);
        }
    }
    let decoder = prepare_response_decoder(request_method, parts.status, &mut parts.headers)
        .map_err(|error| {
            failed_start(
                identifier,
                cancellation.clone(),
                NetworkError::ContentEncoding(error),
            )
        })?;
    let expected_content_length = if decoder.is_some() {
        None
    } else {
        body.len()
            .and_then(|length| u64::try_from(length).ok())
            .or_else(|| {
                parts
                    .headers
                    .get(CONTENT_LENGTH)
                    .and_then(|value| value.to_str().ok())
                    .and_then(|value| value.trim().parse::<u64>().ok())
            })
    };
    Ok(NetworkTaskStart::Receiving(NetworkDataTaskHyper {
        identifier,
        cancellation,
        state: Receiving {
            response: Box::new(ReceivingResponse {
                metadata: NetworkResponseMetadata {
                    status: parts.status,
                    version: parts.version,
                    headers: parts.headers,
                    expected_content_length,
                },
                body: ReceivingBody::Native(body),
                decoding: DecodedFrameState::new(decoder),
            }),
        },
    }))
}

enum Http3Attempt {
    Finished(Result<NetworkTaskStart, NetworkTaskFailure>),
    Fallback(Request<RequestBody>),
}

fn select_http3_target(
    session: &NetworkSessionHyper,
    request_uri: &Uri,
    request: &Request<RequestBody>,
) -> Option<(AltSvcOrigin, u16)> {
    let origin = AltSvcOrigin::from_uri(request_uri)?;
    let udp_port = if request.version() == Version::HTTP_3 {
        session
            .alt_svc
            .lookup(&origin)
            .map_or_else(|| origin.port(), |endpoint| endpoint.port)
    } else if session.use_quinn_alt_svc_intercept {
        session.alt_svc.lookup(&origin)?.port
    } else {
        // Production sessions rely directly on `zenwave::backend::NativeBackend`
        // (`native-http3` + `compio`) which races QUIC/TCP without blocking on
        // a duplicate `quinn` `Alt-Svc` dial.
        return None;
    };
    Some((origin, udp_port))
}

#[allow(clippy::too_many_arguments)]
async fn try_start_http3(
    session: &NetworkSessionHyper,
    identifier: NetworkTaskIdentifier,
    cancellation: &CancellationToken,
    request_uri: &Uri,
    request_method: &Method,
    hsts_policy: HstsRequestPolicy,
    origin: &AltSvcOrigin,
    udp_port: u16,
    mut request: Request<RequestBody>,
) -> Http3Attempt {
    let http3 = session.http3();
    let connect_result = if request.version() == Version::HTTP_3 {
        http3
            .connect_origin(origin.host(), udp_port, cancellation)
            .await
    } else {
        http3
            .try_connect_alt_svc(origin, udp_port, cancellation)
            .await
    };
    let sender = match connect_result {
        Ok(Some(sender)) => sender,
        Ok(None) => {
            return Http3Attempt::Finished(Ok(cancelled_start(identifier, cancellation.clone())));
        }
        Err(error) => {
            tracing::debug!(
                task = %identifier.get(),
                host = %origin.host(),
                udp_port,
                %error,
                "QUIC handshake not ready before headers; falling back to HTTP/2 or HTTP/1.1"
            );
            if !matches!(error, Http3Error::ConnectTimeout(_)) {
                session.alt_svc.record_failure(origin);
            }
            if request.version() == Version::HTTP_3 {
                *request.version_mut() = Version::HTTP_11;
            }
            return Http3Attempt::Fallback(request);
        }
    };

    let replayable_empty_head = request.body().is_end_stream().then(|| {
        (
            request.method().clone(),
            request.uri().clone(),
            request.headers().clone(),
        )
    });

    match http3
        .send_on_connection(sender, request, cancellation)
        .await
    {
        Ok(Some((metadata, stream))) => Http3Attempt::Finished(
            finalize_http3_response(
                session,
                identifier,
                cancellation.clone(),
                request_uri,
                request_method,
                hsts_policy,
                metadata,
                stream,
            )
            .await,
        ),
        Ok(None) => Http3Attempt::Finished(Ok(cancelled_start(identifier, cancellation.clone()))),
        Err(error) => {
            http3.evict_origin(origin.host(), udp_port).await;
            session.alt_svc.record_failure(origin);
            if let Some(fallback) = build_empty_fallback_request(replayable_empty_head) {
                tracing::debug!(
                    task = %identifier.get(),
                    host = %origin.host(),
                    udp_port,
                    %error,
                    "HTTP/3 stream failed before headers; falling back to HTTP/2 or HTTP/1.1"
                );
                return Http3Attempt::Fallback(fallback);
            }
            Http3Attempt::Finished(Err(failed_start(
                identifier,
                cancellation.clone(),
                NetworkError::Http3(error),
            )))
        }
    }
}

fn build_empty_fallback_request(
    head: Option<(Method, Uri, HeaderMap)>,
) -> Option<Request<RequestBody>> {
    let (method, uri, headers) = head?;
    let mut fallback = Request::builder()
        .method(method)
        .uri(uri)
        .version(Version::HTTP_11)
        .body(empty_request_body())
        .ok()?;
    *fallback.headers_mut() = headers;
    Some(fallback)
}

#[allow(clippy::too_many_arguments)]
async fn finalize_http3_response(
    session: &NetworkSessionHyper,
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
    request_uri: &Uri,
    request_method: &Method,
    hsts_policy: HstsRequestPolicy,
    mut metadata: NetworkResponseMetadata,
    stream: Http3ResponseStream,
) -> Result<NetworkTaskStart, NetworkTaskFailure> {
    let hsts_result = tokio::select! {
        biased;
        () = cancellation.cancelled() => {
            return Ok(cancelled_start(identifier, cancellation));
        }
        result = session.hsts.observe_secure_response(
            request_uri,
            metadata.headers(),
            hsts_policy,
        ) => result,
    };
    hsts_result.map_err(|error| {
        failed_start(identifier, cancellation.clone(), NetworkError::Hsts(error))
    })?;
    let decoder =
        prepare_response_decoder(request_method, metadata.status(), metadata.headers_mut())
            .map_err(|error| {
                failed_start(
                    identifier,
                    cancellation.clone(),
                    NetworkError::ContentEncoding(error),
                )
            })?;
    if decoder.is_some() {
        metadata.clear_expected_content_length();
    }
    Ok(NetworkTaskStart::Receiving(NetworkDataTaskHyper {
        identifier,
        cancellation,
        state: Receiving {
            response: Box::new(ReceivingResponse {
                metadata,
                body: ReceivingBody::Http3(stream),
                decoding: DecodedFrameState::new(decoder),
            }),
        },
    }))
}

impl NetworkDataTaskHyper<Receiving> {
    /// Returns response metadata observed before this receiving state began.
    pub const fn metadata(&self) -> &NetworkResponseMetadata {
        &self.state.response.metadata
    }

    /// Consumes the receiving authority and waits for exactly one next state.
    ///
    /// # Errors
    ///
    /// Returns a response-body failure paired with a failed-state task.
    pub async fn next(self) -> Result<NetworkTaskProgress, NetworkTaskFailure> {
        let Self {
            identifier,
            cancellation,
            state,
        } = self;
        let Receiving { mut response } = state;
        loop {
            if let Some(step) = response.decoding.take_post_eof() {
                return Ok(network_progress_from_step(
                    identifier,
                    cancellation,
                    response,
                    step,
                ));
            }
            let step = match next_raw_frame(&mut response.body, &cancellation).await {
                RawFrameOutcome::Cancelled => {
                    return Ok(NetworkTaskProgress::Cancelled(NetworkDataTaskHyper {
                        identifier,
                        cancellation,
                        state: Cancelled,
                    }));
                }
                RawFrameOutcome::Error(error) => {
                    return Err(failed_start(identifier, cancellation, error));
                }
                RawFrameOutcome::Frame(frame) => response.decoding.on_frame(frame),
                RawFrameOutcome::Eof => response.decoding.on_eof(),
            };
            match step {
                Ok(DecodedStep::NeedMore) => {}
                Ok(step) => {
                    return Ok(network_progress_from_step(
                        identifier,
                        cancellation,
                        response,
                        step,
                    ));
                }
                Err(error) => {
                    return Err(failed_start(
                        identifier,
                        cancellation,
                        NetworkError::ContentEncoding(error),
                    ));
                }
            }
        }
    }
}

fn network_progress_from_step(
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
    response: Box<ReceivingResponse>,
    step: DecodedStep,
) -> NetworkTaskProgress {
    match step {
        DecodedStep::Emit(frame) => NetworkTaskProgress::Frame(
            frame,
            NetworkDataTaskHyper {
                identifier,
                cancellation,
                state: Receiving { response },
            },
        ),
        DecodedStep::Completed | DecodedStep::NeedMore => {
            NetworkTaskProgress::Completed(NetworkDataTaskHyper {
                identifier,
                cancellation,
                state: Completed,
            })
        }
    }
}

enum RawFrameOutcome {
    Frame(NetworkResponseFrame),
    Eof,
    Cancelled,
    Error(NetworkError),
}

async fn next_raw_frame(
    body: &mut ReceivingBody,
    cancellation: &CancellationToken,
) -> RawFrameOutcome {
    match body {
        ReceivingBody::Native(stream) => loop {
            let frame = tokio::select! {
                biased;
                () = cancellation.cancelled() => return RawFrameOutcome::Cancelled,
                frame = stream.next() => frame,
            };
            match frame {
                Some(Ok(BodyFrame::Data(data))) => {
                    return RawFrameOutcome::Frame(NetworkResponseFrame::Data(data));
                }
                Some(Ok(BodyFrame::Trailers(trailers))) => {
                    return RawFrameOutcome::Frame(NetworkResponseFrame::Trailers(trailers));
                }
                Some(Ok(_)) => {}
                Some(Err(error)) => return RawFrameOutcome::Error(NetworkError::Body(error)),
                None => return RawFrameOutcome::Eof,
            }
        },
        ReceivingBody::Http3(stream) => {
            let frame = tokio::select! {
                biased;
                () = cancellation.cancelled() => {
                    stream.cancel();
                    return RawFrameOutcome::Cancelled;
                }
                frame = stream.next_frame() => frame,
            };
            match frame {
                Ok(Some(frame)) => RawFrameOutcome::Frame(frame),
                Ok(None) => RawFrameOutcome::Eof,
                Err(error) => RawFrameOutcome::Error(NetworkError::Http3(error)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{convert::Infallible, num::NonZeroU64};

    use bytes::Bytes;
    use futures_util::stream;
    use http_body_util::{BodyExt, Full, StreamBody};
    use hyper::{Request, Response, body::Frame, server::conn::http1, service::service_fn};
    use hyper_util::rt::TokioIo;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::time::{Duration, timeout};

    use super::{
        HstsRequestPolicy, NetworkPreconnectResult, NetworkResponseFrame, NetworkSessionHyper,
        NetworkTaskIdentifier, NetworkTaskProgress, NetworkTaskStart, NetworkUploadElement,
        NetworkUploadFile, empty_request_body, request_body, upload_request_body,
    };

    #[tokio::test]
    async fn cancellation_is_terminal_before_transport_starts() {
        let session = NetworkSessionHyper::new().expect("native trust roots");
        let identifier =
            NetworkTaskIdentifier::new(NonZeroU64::new(41).expect("nonzero task identifier"));
        let request = Request::get("https://developer.mozilla.org/")
            .body(empty_request_body())
            .expect("request");
        let (task, cancellation) =
            session.data_task(identifier, request, HstsRequestPolicy::new(true, true));
        cancellation.cancel();
        let result = task.start().await.expect("cancelled task");
        let NetworkTaskStart::Cancelled(task) = result else {
            panic!("cancelled task started transport");
        };
        assert_eq!(task.identifier(), identifier);
    }

    #[tokio::test]
    async fn an_upload_reaches_a_server_that_answers_http_1_0() {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("loopback listener");
        let address = listener.local_addr().expect("loopback address");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("loopback connection");
            let mut received = Vec::new();
            let mut buffer = [0_u8; 1024];
            while !received.ends_with(b"payload") {
                let read = stream.read(&mut buffer).await.expect("request bytes");
                if read == 0 {
                    break;
                }
                received.extend_from_slice(&buffer[..read]);
            }
            stream
                .write_all(b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .expect("response bytes");
            stream.shutdown().await.expect("response close");
            received
        });

        let session = NetworkSessionHyper::new().expect("native trust roots");
        let identifier =
            NetworkTaskIdentifier::new(NonZeroU64::new(78).expect("nonzero task identifier"));
        let request = Request::post(format!("http://{address}/report"))
            .body(upload_request_body(vec![NetworkUploadElement::Data(
                Bytes::from_static(b"payload"),
            )]))
            .expect("request");
        let (task, _cancellation) =
            session.data_task(identifier, request, HstsRequestPolicy::new(true, true));
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("request start") else {
            panic!("uncancelled request did not begin receiving");
        };
        assert_eq!(task.metadata().status(), 200);

        let received =
            String::from_utf8(server.await.expect("loopback server task")).expect("request text");
        assert!(
            received.ends_with("payload"),
            "server did not receive the upload body: {received}"
        );
    }

    #[tokio::test]
    async fn a_request_body_reaches_a_server_that_answers_http_1_0() {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("loopback listener");
        let address = listener.local_addr().expect("loopback address");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("loopback connection");
            let mut received = Vec::new();
            let mut buffer = [0_u8; 1024];
            while !received.ends_with(b"payload") {
                let read = stream.read(&mut buffer).await.expect("request bytes");
                if read == 0 {
                    break;
                }
                received.extend_from_slice(&buffer[..read]);
            }
            stream
                .write_all(b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .expect("response bytes");
            stream.shutdown().await.expect("response close");
            received
        });

        let session = NetworkSessionHyper::new().expect("native trust roots");
        let identifier =
            NetworkTaskIdentifier::new(NonZeroU64::new(77).expect("nonzero task identifier"));
        let request = Request::post(format!("http://{address}/report"))
            .body(request_body(Full::new(Bytes::from_static(b"payload"))))
            .expect("request");
        let (task, _cancellation) =
            session.data_task(identifier, request, HstsRequestPolicy::new(true, true));
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("request start") else {
            panic!("uncancelled request did not begin receiving");
        };
        assert_eq!(task.metadata().status(), 200);

        let received = server.await.expect("loopback server task");
        let received = String::from_utf8(received).expect("request text");
        assert!(
            received.starts_with("POST /report "),
            "server did not receive the POST: {received}"
        );
        assert!(
            received.ends_with("payload"),
            "server did not receive the body: {received}"
        );
    }

    #[tokio::test]
    async fn response_frames_stream_to_a_typed_terminal_state() {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("loopback listener");
        let address = listener.local_addr().expect("loopback address");
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.expect("loopback connection");
            let service = service_fn(|_| async {
                let frames = stream::iter([
                    Ok::<_, Infallible>(Frame::data(Bytes::from_static(b"alpha"))),
                    Ok(Frame::data(Bytes::from_static(b"beta"))),
                ]);
                Ok::<_, Infallible>(Response::new(StreamBody::new(frames)))
            });
            http1::Builder::new()
                .keep_alive(false)
                .serve_connection(TokioIo::new(stream), service)
                .await
                .expect("loopback HTTP connection");
        });

        let session = NetworkSessionHyper::new().expect("native trust roots");
        let identifier =
            NetworkTaskIdentifier::new(NonZeroU64::new(42).expect("nonzero task identifier"));
        let request = Request::get(format!("http://{address}/stream"))
            .body(empty_request_body())
            .expect("request");
        let (task, _cancellation) =
            session.data_task(identifier, request, HstsRequestPolicy::new(true, true));
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("request start") else {
            panic!("uncancelled request did not begin receiving");
        };
        assert_eq!(task.metadata().status(), 200);

        let NetworkTaskProgress::Frame(NetworkResponseFrame::Data(first), task) =
            task.next().await.expect("first frame")
        else {
            panic!("first body frame was not data");
        };
        assert_eq!(first, "alpha");
        let NetworkTaskProgress::Frame(NetworkResponseFrame::Data(second), task) =
            task.next().await.expect("second frame")
        else {
            panic!("second body frame was not data");
        };
        assert_eq!(second, "beta");
        let NetworkTaskProgress::Completed(task) = task.next().await.expect("terminal state")
        else {
            panic!("body did not reach completed state");
        };
        assert_eq!(task.identifier(), identifier);
        server.await.expect("loopback server task");
    }

    #[tokio::test]
    async fn preconnect_warms_origin_and_reuses_compio_pooled_connection_across_gets() {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("loopback listener");
        let address = listener.local_addr().expect("loopback address");
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.expect("first connection");
            let service = service_fn(|_| async {
                Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(b"reused"))))
            });
            let connection = tokio::spawn(async move {
                http1::Builder::new()
                    .keep_alive(true)
                    .serve_connection(TokioIo::new(stream), service)
                    .await
                    .expect("loopback HTTP connection");
            });

            assert!(
                timeout(Duration::from_millis(400), listener.accept())
                    .await
                    .is_err(),
                "second GET opened a new connection instead of reusing the compio pool"
            );
            connection.await.expect("HTTP connection task");
        });

        let session = NetworkSessionHyper::new().expect("native trust roots");
        let identifier =
            NetworkTaskIdentifier::new(NonZeroU64::new(43).expect("nonzero task identifier"));
        let uri: hyper::Uri = format!("http://{address}/reused")
            .parse()
            .expect("loopback URI");
        let (preconnect, _cancellation) = session.preconnect_task(identifier, uri.clone());
        assert!(matches!(
            preconnect.start().await.expect("preconnect"),
            NetworkPreconnectResult::Completed
        ));

        for _ in 0..2 {
            let response = session.get(uri.clone()).await.expect("GET over compio");
            let body = response
                .into_body()
                .into_bytes()
                .await
                .expect("response body");
            assert_eq!(body, "reused");
        }
        drop(session);
        server.await.expect("loopback server task");
    }

    #[tokio::test]
    async fn upload_body_preserves_data_and_file_range_order() {
        let directory = tempfile::tempdir().expect("temporary upload directory");
        let path = directory.path().join("upload-source.bin");
        tokio::fs::write(&path, b"0123456789")
            .await
            .expect("temporary upload file");
        let body = upload_request_body(vec![
            NetworkUploadElement::Data(Bytes::from_static(b"prefix-")),
            NetworkUploadElement::File(NetworkUploadFile::new(path, 3, Some(4))),
            NetworkUploadElement::Data(Bytes::from_static(b"-suffix")),
        ]);
        let bytes = body
            .collect()
            .await
            .expect("streaming upload body")
            .to_bytes();
        assert_eq!(bytes, "prefix-3456-suffix");
    }

    #[tokio::test]
    async fn pending_upload_stream_applies_bounded_backpressure() {
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        let consumer = tokio::spawn(async move {
            upload_request_body(vec![NetworkUploadElement::Pending(receiver)])
                .collect()
                .await
                .expect("pending upload body")
                .to_bytes()
        });

        sender
            .send(Bytes::from_static(b"stream-"))
            .await
            .expect("first upload chunk");
        sender
            .send(Bytes::from_static(b"body"))
            .await
            .expect("second upload chunk");
        drop(sender);

        assert_eq!(consumer.await.expect("upload consumer"), "stream-body");
    }

    async fn read_task_body(mut task: super::NetworkDataTaskHyper<super::Receiving>) -> Vec<u8> {
        let mut output = Vec::new();
        loop {
            match task.next().await.expect("frame") {
                NetworkTaskProgress::Frame(NetworkResponseFrame::Data(chunk), next) => {
                    output.extend_from_slice(&chunk);
                    task = next;
                }
                NetworkTaskProgress::Frame(NetworkResponseFrame::Trailers(_), next) => {
                    task = next;
                }
                NetworkTaskProgress::Completed(_) => return output,
                NetworkTaskProgress::Cancelled(_) => panic!("unexpected cancel"),
            }
        }
    }

    fn encode_test_payload(path: &str, plain: &[u8]) -> (&'static str, Vec<u8>) {
        use std::io::Write as _;

        use flate2::{
            Compression,
            write::{DeflateEncoder, GzEncoder, ZlibEncoder},
        };

        match path {
            "/gzip" | "/x-gzip" => {
                let mut enc = GzEncoder::new(Vec::new(), Compression::default());
                enc.write_all(plain).expect("gzip");
                let label = if path == "/x-gzip" { "x-gzip" } else { "gzip" };
                (label, enc.finish().expect("gzip finish"))
            }
            "/deflate-zlib" => {
                let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
                enc.write_all(plain).expect("zlib");
                ("deflate", enc.finish().expect("zlib finish"))
            }
            "/deflate-raw" => {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(plain).expect("raw deflate");
                ("deflate", enc.finish().expect("raw deflate finish"))
            }
            "/br" => {
                let mut out = Vec::new();
                {
                    let mut enc = brotli::CompressorWriter::new(&mut out, 4096, 4, 22);
                    enc.write_all(plain).expect("br");
                }
                ("br", out)
            }
            "/zstd" => (
                "zstd",
                ruzstd::encoding::compress_to_vec(
                    std::io::Cursor::new(plain),
                    ruzstd::encoding::CompressionLevel::Fastest,
                ),
            ),
            "/chained" => {
                let mut gz = GzEncoder::new(Vec::new(), Compression::default());
                gz.write_all(plain).expect("gz");
                let gz_bytes = gz.finish().expect("gz finish");
                let mut br_bytes = Vec::new();
                {
                    let mut enc = brotli::CompressorWriter::new(&mut br_bytes, 4096, 4, 22);
                    enc.write_all(&gz_bytes).expect("br");
                }
                ("gzip, br", br_bytes)
            }
            "/corrupt" => ("gzip", b"not-valid-gzip-bytes".to_vec()),
            _ => ("identity", plain.to_vec()),
        }
    }

    async fn spawn_encoded_test_server(plain: Vec<u8>) -> std::net::SocketAddr {
        use hyper::{StatusCode, header};

        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("loopback listener");
        let address = listener.local_addr().expect("loopback address");
        let _server = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let plain = plain.clone();
                let _conn = tokio::spawn(async move {
                    let service = service_fn(move |req: Request<hyper::body::Incoming>| {
                        let plain = plain.clone();
                        async move {
                            let accept = req
                                .headers()
                                .get(header::ACCEPT_ENCODING)
                                .and_then(|value| value.to_str().ok())
                                .unwrap_or("");
                            assert_eq!(accept, crate::encoding::DEFAULT_ACCEPT_ENCODING);
                            let (encoding, bytes) = encode_test_payload(req.uri().path(), &plain);
                            let chunks: Vec<Result<Frame<Bytes>, Infallible>> = bytes
                                .chunks(19)
                                .map(|slice| Ok(Frame::data(Bytes::copy_from_slice(slice))))
                                .collect();
                            let response = Response::builder()
                                .status(StatusCode::OK)
                                .header(header::CONTENT_ENCODING, encoding)
                                .header(header::CONTENT_LENGTH, bytes.len().to_string())
                                .body(StreamBody::new(stream::iter(chunks)))
                                .expect("encoded response");
                            Ok::<_, Infallible>(response)
                        }
                    });
                    let _ = http1::Builder::new()
                        .keep_alive(false)
                        .serve_connection(TokioIo::new(stream), service)
                        .await;
                });
            }
        });
        address
    }

    #[tokio::test]
    async fn content_encoding_streams_gzip_deflate_brotli_zstd_chained_and_rejects_corrupt() {
        use hyper::header;

        let plain =
            b"<!DOCTYPE html><html><title>Bilibili</title><body>Decoded HTML payload</body></html>"
                .repeat(16);
        let address = spawn_encoded_test_server(plain.clone()).await;

        let session = NetworkSessionHyper::new().expect("session");
        for (index, path) in [
            "/gzip",
            "/x-gzip",
            "/deflate-zlib",
            "/deflate-raw",
            "/br",
            "/zstd",
            "/chained",
        ]
        .into_iter()
        .enumerate()
        {
            let id = NetworkTaskIdentifier::new(
                NonZeroU64::new(500 + u64::try_from(index).expect("index")).expect("id"),
            );
            let request = Request::get(format!("http://{address}{path}"))
                .body(empty_request_body())
                .expect("request");
            let (task, _cancel) =
                session.data_task(id, request, HstsRequestPolicy::new(false, false));
            let NetworkTaskStart::Receiving(task) = task.start().await.expect("start") else {
                panic!("task for {path} did not enter receiving");
            };
            assert!(
                !task
                    .metadata()
                    .headers()
                    .contains_key(header::CONTENT_ENCODING),
                "{path} must strip Content-Encoding"
            );
            assert!(
                !task
                    .metadata()
                    .headers()
                    .contains_key(header::CONTENT_LENGTH),
                "{path} must strip Content-Length"
            );
            assert_eq!(task.metadata().expected_content_length(), None);
            assert_eq!(read_task_body(task).await, plain, "mismatch on {path}");
        }

        // Corrupt gzip payload must fail cleanly with NetworkError::ContentEncoding.
        let id = NetworkTaskIdentifier::new(NonZeroU64::new(599).expect("id"));
        let request = Request::get(format!("http://{address}/corrupt"))
            .body(empty_request_body())
            .expect("corrupt request");
        let (task, _cancel) = session.data_task(id, request, HstsRequestPolicy::new(false, false));
        let NetworkTaskStart::Receiving(mut task) = task.start().await.expect("start corrupt")
        else {
            panic!("corrupt task did not enter receiving");
        };
        let failure = loop {
            match task.next().await {
                Ok(NetworkTaskProgress::Frame(_, next)) => task = next,
                Ok(NetworkTaskProgress::Completed(_)) => panic!("corrupt gzip succeeded"),
                Ok(NetworkTaskProgress::Cancelled(_)) => panic!("corrupt gzip cancelled"),
                Err(failure) => break failure,
            }
        };
        assert!(matches!(
            failure.error(),
            crate::NetworkError::ContentEncoding(_)
        ));
    }

    async fn fetch_live_get(
        session: &NetworkSessionHyper,
        id: u64,
        url: &str,
        user_agent: Option<&str>,
    ) -> (hyper::Version, hyper::HeaderMap, Vec<u8>) {
        use hyper::header;

        let mut builder = Request::get(url);
        if let Some(ua) = user_agent {
            builder = builder.header(header::USER_AGENT, ua);
        }
        let req = builder.body(empty_request_body()).expect("live request");
        let (task, _cancel) = session.data_task(
            NetworkTaskIdentifier::new(NonZeroU64::new(id).expect("nonzero id")),
            req,
            HstsRequestPolicy::new(true, true),
        );
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("live request start")
        else {
            panic!("{url} did not start receiving");
        };
        let version = task.metadata().version();
        let headers = task.metadata().headers().clone();
        let bytes = read_task_body(task).await;
        (version, headers, bytes)
    }

    #[tokio::test]
    #[ignore = "requires live internet access"]
    async fn live_smoke_bilibili_youtube_and_mdn_concurrency() {
        use hyper::header;

        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .try_init();
        let session = NetworkSessionHyper::new().expect("live session");

        // 1. Bilibili: verify gzip HTML decodes to readable UTF-8 markup (not raw gzip bytes).
        let (_ver, headers, bili_bytes) =
            fetch_live_get(&session, 9001, "https://www.bilibili.com/", None).await;
        assert!(!headers.contains_key(header::CONTENT_ENCODING));
        let bili_html = String::from_utf8(bili_bytes).expect("bilibili HTML must be valid UTF-8");
        assert!(
            bili_html.contains('<'),
            "bilibili decoded body did not contain HTML markup: {:?}",
            &bili_html[..bili_html.len().min(120)]
        );

        // 2. YouTube: initial HTTPS + 10 concurrent follow-ups exercising Alt-Svc H3 coalescing.
        let (_ver, _hdrs, yt_body) =
            fetch_live_get(&session, 9002, "https://www.youtube.com/", None).await;
        assert_ne!(yt_body.len(), 0);

        let mut yt_join = tokio::task::JoinSet::new();
        for i in 0_u64..10 {
            let session = session.clone();
            yt_join.spawn(async move {
                let (_v, _h, body) = fetch_live_get(
                    &session,
                    9100 + i,
                    "https://www.youtube.com/favicon.ico",
                    None,
                )
                .await;
                assert_ne!(body.len(), 0);
            });
        }
        while let Some(res) = timeout(Duration::from_secs(10), yt_join.join_next())
            .await
            .expect("youtube concurrent burst timed out")
        {
            res.expect("youtube subresource task failed");
        }

        // 3. MDN Canvas API: HTML + 25 concurrent same-origin requests.
        let (_ver, _hdrs, mdn_bytes) = fetch_live_get(
            &session,
            9003,
            "https://developer.mozilla.org/en-US/docs/Web/API/Canvas_API",
            None,
        )
        .await;
        let mdn_html = String::from_utf8(mdn_bytes).expect("mdn UTF-8 HTML");
        assert!(mdn_html.contains("Canvas"));

        let mut mdn_join = tokio::task::JoinSet::new();
        for i in 0_u64..25 {
            let session = session.clone();
            mdn_join.spawn(async move {
                let _ = fetch_live_get(
                    &session,
                    9200 + i,
                    "https://developer.mozilla.org/favicon-48x48.png",
                    None,
                )
                .await;
            });
        }
        while let Some(res) = timeout(Duration::from_secs(10), mdn_join.join_next())
            .await
            .expect("mdn concurrent burst timed out")
        {
            res.expect("mdn subresource task failed");
        }
    }
}
