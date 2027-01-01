//! Async HTTP/1.1 + HTTP/2 + HTTP/3 fetch broker backed by `monel-network`
//! (`zenwave` `native-compio` transport, zero curl/native-tls/hyper-backend).
//!
//! Handles `EngineToHost::FetchRequest` and `EngineToHost::FetchCancel` sent by
//! the `DenyAll`-sandboxed `MonelWebCore` daemon and streams bounded
//! `HostToEngine::FetchResponseHead` -> `FetchResponseChunk` ->
//! `FetchResponseComplete` / `FetchResponseFailed` messages back over IPC.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use hyper::header::{
    AUTHORIZATION, CONTENT_LENGTH, CONTENT_TYPE, COOKIE, HeaderName, HeaderValue, LOCATION,
    PROXY_AUTHORIZATION, USER_AGENT,
};
use hyper::{HeaderMap, Method, StatusCode, Uri};
use monel_ipc::{
    HostToEngine, MAX_ERROR_BYTES, MAX_HEADER_NAME_BYTES, MAX_HEADER_VALUE_BYTES, MAX_HEADERS,
    MAX_MESSAGE_BYTES, MAX_URL_BYTES,
};
use monel_network::hsts::HstsRequestPolicy;
use monel_network::{
    NetworkError, NetworkResponseFrame, NetworkSessionHyper, NetworkTaskCancellation,
    NetworkTaskIdentifier, NetworkTaskProgress, NetworkTaskStart, NetworkUploadElement,
    upload_request_body,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};
use url::Url;

/// Maximum response body chunk payload sent in a single `FetchResponseChunk`.
///
/// Kept well below [`MAX_MESSAGE_BYTES`] (8 MiB) so `MessagePack` framing and
/// envelope overhead never approach the wire ceiling and streaming stays responsive.
pub const FETCH_CHUNK_MAX_BYTES: usize = 256 * 1024;

/// Default maximum number of HTTP/HSTS redirects followed per fetch request.
pub const DEFAULT_MAX_REDIRECTS: usize = 20;

const MAX_MIME_TYPE_BYTES: usize = 512;

/// Configuration for [`NetworkBroker`].
#[derive(Debug, Clone)]
pub struct NetworkBrokerConfig {
    /// Maximum body bytes per `FetchResponseChunk` (clamped to `1..=MAX_MESSAGE_BYTES / 2`).
    pub chunk_size: usize,
    /// Maximum redirects / HSTS upgrades followed for a single fetch.
    pub max_redirects: usize,
    /// Optional default `User-Agent` header applied when the request omits one.
    pub user_agent: Option<String>,
}

impl Default for NetworkBrokerConfig {
    fn default() -> Self {
        Self {
            chunk_size: FETCH_CHUNK_MAX_BYTES,
            max_redirects: DEFAULT_MAX_REDIRECTS,
            user_agent: None,
        }
    }
}

impl NetworkBrokerConfig {
    fn effective_chunk_size(&self) -> usize {
        self.chunk_size.clamp(1, MAX_MESSAGE_BYTES / 2)
    }
}

/// Owned fetch request parameters extracted from `EngineToHost::FetchRequest`.
#[derive(Debug, Clone)]
pub struct FetchRequestInput {
    /// Engine-assigned non-zero correlation ID.
    pub request_id: u64,
    /// Originating page ID.
    pub page_id: u64,
    /// HTTP method string (e.g. `"GET"`, `"POST"`).
    pub method: String,
    /// Target URL (`http://`, `https://`, or `data:`).
    pub url: String,
    /// Request headers as `(name, value)` pairs.
    pub headers: Vec<(String, String)>,
    /// Optional request body bytes.
    pub body: Vec<u8>,
}

#[derive(Debug)]
struct ActiveFetch {
    page_id: u64,
    cancel_token: CancellationToken,
    task_cancel: Arc<Mutex<Option<NetworkTaskCancellation>>>,
}

impl ActiveFetch {
    fn cancel(&self) {
        self.cancel_token.cancel();
        if let Ok(mut guard) = self.task_cancel.lock()
            && let Some(task_cancel) = guard.take()
        {
            task_cancel.cancel();
        }
    }
}

/// Async broker executing sandboxed `WebCore` fetch requests through `monel-network`.
#[derive(Clone)]
pub struct NetworkBroker {
    runtime: tokio::runtime::Handle,
    session: NetworkSessionHyper,
    config: NetworkBrokerConfig,
    next_task_id: Arc<AtomicU64>,
    in_flight: Arc<Mutex<BTreeMap<u64, ActiveFetch>>>,
}

impl std::fmt::Debug for NetworkBroker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetworkBroker")
            .field("config", &self.config)
            .field("in_flight_count", &self.in_flight_count())
            .finish_non_exhaustive()
    }
}

impl NetworkBroker {
    /// Creates a new [`NetworkBroker`] backed by a fresh Zenwave [`NetworkSessionHyper`].
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError`] if the underlying Zenwave session fails to initialize.
    pub fn new(
        runtime: &tokio::runtime::Handle,
        config: NetworkBrokerConfig,
    ) -> Result<Self, NetworkError> {
        let session = NetworkSessionHyper::with_hsts_storage(runtime, None)?;
        Ok(Self::with_session(runtime, session, config))
    }

    /// Creates a [`NetworkBroker`] wrapping an existing [`NetworkSessionHyper`].
    pub fn with_session(
        runtime: &tokio::runtime::Handle,
        session: NetworkSessionHyper,
        config: NetworkBrokerConfig,
    ) -> Self {
        Self {
            runtime: runtime.clone(),
            session,
            config,
            next_task_id: Arc::new(AtomicU64::new(1)),
            in_flight: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    /// Returns the number of currently active fetch tasks.
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.lock().map_or(0, |map| map.len())
    }

    /// Returns whether `request_id` is still active and has not been cancelled.
    pub fn is_active(&self, request_id: u64) -> bool {
        self.in_flight
            .lock()
            .is_ok_and(|map| map.contains_key(&request_id))
    }

    /// Starts executing `request` asynchronously and streams response messages to `reply_tx`.
    pub fn start_fetch(
        &self,
        request: FetchRequestInput,
        reply_tx: mpsc::UnboundedSender<HostToEngine>,
    ) {
        let request_id = request.request_id;
        let cancel_token = CancellationToken::new();
        let task_cancel = Arc::new(Mutex::new(None));

        if let Ok(mut map) = self.in_flight.lock() {
            map.insert(
                request_id,
                ActiveFetch {
                    page_id: request.page_id,
                    cancel_token: cancel_token.clone(),
                    task_cancel: Arc::clone(&task_cancel),
                },
            );
        }

        let session = self.session.clone();
        let config = self.config.clone();
        let next_task_id = Arc::clone(&self.next_task_id);
        let in_flight = Arc::clone(&self.in_flight);

        self.runtime.spawn(async move {
            execute_fetch(
                session,
                config,
                next_task_id,
                request,
                cancel_token,
                task_cancel,
                reply_tx,
            )
            .await;

            if let Ok(mut map) = in_flight.lock() {
                map.remove(&request_id);
            }
        });
    }

    /// Cancels an in-flight fetch by `request_id`. Returns `true` if a live task was found.
    pub fn cancel(&self, request_id: u64) -> bool {
        let entry = self
            .in_flight
            .lock()
            .ok()
            .and_then(|mut map| map.remove(&request_id));
        if let Some(active) = entry {
            active.cancel();
            debug!(request_id, "cancelled in-flight brokered fetch");
            true
        } else {
            false
        }
    }

    /// Cancels every in-flight fetch belonging to `page_id`.
    pub fn cancel_page(&self, page_id: u64) -> usize {
        let entries: Vec<ActiveFetch> = {
            let Ok(mut map) = self.in_flight.lock() else {
                return 0;
            };
            let ids: Vec<u64> = map
                .iter()
                .filter_map(|(&id, active)| (active.page_id == page_id).then_some(id))
                .collect();
            ids.into_iter().filter_map(|id| map.remove(&id)).collect()
        };
        let count = entries.len();
        for active in entries {
            active.cancel();
        }
        count
    }

    /// Cancels every in-flight fetch across all pages (e.g. on engine crash or shutdown).
    pub fn cancel_all(&self) -> usize {
        let entries: Vec<ActiveFetch> = {
            let Ok(mut map) = self.in_flight.lock() else {
                return 0;
            };
            std::mem::take(&mut *map).into_values().collect()
        };
        let count = entries.len();
        for active in entries {
            active.cancel();
        }
        count
    }
}

/// Decoded contents of an RFC 2397 `data:` URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedDataUrl {
    /// Full `Content-Type` header value (including parameters such as `;charset=...`).
    pub content_type: String,
    /// Media type without parameters (e.g. `"text/html"` or `"image/png"`).
    pub mime_type: String,
    /// Decoded payload bytes.
    pub body: Vec<u8>,
}

/// Parses and decodes an RFC 2397 `data:` URL.
///
/// # Errors
///
/// Returns a concise ASCII diagnostic if the URL is not a valid `data:` URL,
/// lacks a comma separator, or contains invalid base64 or percent encoding.
pub fn parse_data_url(raw: &str) -> Result<ParsedDataUrl, String> {
    let rest = raw
        .strip_prefix("data:")
        .or_else(|| {
            raw.get(..5)
                .filter(|prefix| prefix.eq_ignore_ascii_case("data:"))
                .map(|_| &raw[5..])
        })
        .ok_or_else(|| "URL does not start with data: scheme".to_owned())?;

    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "data: URL is missing ',' payload delimiter".to_owned())?;

    // Strip any URL fragment from the data payload per RFC 3986.
    let payload = payload
        .split_once('#')
        .map_or(payload, |(before, _)| before);

    let (media_part, is_base64) = parse_data_meta(meta);
    let content_type = if media_part.is_empty() {
        "text/plain;charset=US-ASCII".to_owned()
    } else if media_part.starts_with(';') {
        format!("text/plain{media_part}")
    } else {
        media_part.to_owned()
    };
    let mime_type = extract_mime_type(&content_type, "text/plain");

    let body = if is_base64 {
        let percent_decoded = percent_decode_bytes(payload.as_bytes())?;
        decode_base64_lenient(&percent_decoded)?
    } else {
        percent_decode_bytes(payload.as_bytes())?
    };

    Ok(ParsedDataUrl {
        content_type,
        mime_type,
        body,
    })
}

fn parse_data_meta(meta: &str) -> (&str, bool) {
    let trimmed = meta.trim();
    if let Some((prefix, last)) = trimmed.rsplit_once(';')
        && last.trim().eq_ignore_ascii_case("base64")
    {
        return (prefix.trim(), true);
    }
    if trimmed.eq_ignore_ascii_case("base64") {
        return ("", true);
    }
    (trimmed, false)
}

fn percent_decode_bytes(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if input[i] == b'%' {
            if i + 2 >= input.len() {
                return Err("truncated percent-encoding in data: URL".to_owned());
            }
            let hi = decode_hex_nibble(input[i + 1])
                .ok_or_else(|| "invalid hex digit in data: URL percent-encoding".to_owned())?;
            let lo = decode_hex_nibble(input[i + 2])
                .ok_or_else(|| "invalid hex digit in data: URL percent-encoding".to_owned())?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(input[i]);
            i += 1;
        }
    }
    Ok(out)
}

const fn decode_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn decode_base64_lenient(input: &[u8]) -> Result<Vec<u8>, String> {
    let filtered: Vec<u8> = input
        .iter()
        .copied()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if filtered.is_empty() {
        return Ok(Vec::new());
    }
    let unpadded = filtered
        .strip_suffix(b"==")
        .or_else(|| filtered.strip_suffix(b"="))
        .unwrap_or(&filtered);
    if unpadded.len() % 4 == 1 {
        return Err("invalid base64 length in data: URL".to_owned());
    }

    let mut out = Vec::with_capacity((unpadded.len() * 3) / 4);
    let (chunks, rem) = unpadded.as_chunks::<4>();
    for chunk in chunks {
        let v0 = decode_b64_char(chunk[0])?;
        let v1 = decode_b64_char(chunk[1])?;
        let v2 = decode_b64_char(chunk[2])?;
        let v3 = decode_b64_char(chunk[3])?;
        out.push((v0 << 2) | (v1 >> 4));
        out.push((v1 << 4) | (v2 >> 2));
        out.push((v2 << 6) | v3);
    }
    match rem.len() {
        0 => {}
        2 => {
            let v0 = decode_b64_char(rem[0])?;
            let v1 = decode_b64_char(rem[1])?;
            out.push((v0 << 2) | (v1 >> 4));
        }
        3 => {
            let v0 = decode_b64_char(rem[0])?;
            let v1 = decode_b64_char(rem[1])?;
            let v2 = decode_b64_char(rem[2])?;
            out.push((v0 << 2) | (v1 >> 4));
            out.push((v1 << 4) | (v2 >> 2));
        }
        _ => return Err("invalid base64 remainder in data: URL".to_owned()),
    }
    Ok(out)
}

fn decode_b64_char(byte: u8) -> Result<u8, String> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(format!("invalid base64 byte 0x{byte:02x} in data: URL")),
    }
}

async fn execute_fetch(
    session: NetworkSessionHyper,
    config: NetworkBrokerConfig,
    next_task_id: Arc<AtomicU64>,
    request: FetchRequestInput,
    cancel_token: CancellationToken,
    task_cancel: Arc<Mutex<Option<NetworkTaskCancellation>>>,
    reply_tx: mpsc::UnboundedSender<HostToEngine>,
) {
    let request_id = request.request_id;
    let parsed_url = match Url::parse(&request.url) {
        Ok(url) => url,
        Err(err) => {
            send_failed(
                &cancel_token,
                &reply_tx,
                request_id,
                &format!("invalid fetch URL: {err}"),
            );
            return;
        }
    };

    match parsed_url.scheme() {
        "data" => {
            execute_data_fetch(&request, &config, &cancel_token, &reply_tx);
        }
        "http" | "https" => {
            if !parsed_url.has_host() {
                send_failed(
                    &cancel_token,
                    &reply_tx,
                    request_id,
                    "HTTP(S) fetch URL is missing host",
                );
                return;
            }
            execute_http_fetch(
                session,
                &config,
                &next_task_id,
                request,
                parsed_url,
                &cancel_token,
                &task_cancel,
                &reply_tx,
            )
            .await;
        }
        unsupported => {
            send_failed(
                &cancel_token,
                &reply_tx,
                request_id,
                &format!("unsupported URL scheme '{unsupported}'"),
            );
        }
    }
}

fn execute_data_fetch(
    request: &FetchRequestInput,
    config: &NetworkBrokerConfig,
    cancel_token: &CancellationToken,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
) {
    let parsed = match parse_data_url(&request.url) {
        Ok(parsed) => parsed,
        Err(err) => {
            send_failed(cancel_token, reply_tx, request.request_id, &err);
            return;
        }
    };

    let head = HostToEngine::FetchResponseHead {
        request_id: request.request_id,
        status: 200,
        final_url: clamp_utf8(&request.url, MAX_URL_BYTES),
        headers: vec![(
            "content-type".to_owned(),
            clamp_utf8(&parsed.content_type, MAX_HEADER_VALUE_BYTES),
        )],
        mime_type: clamp_utf8(&parsed.mime_type, MAX_MIME_TYPE_BYTES),
    };
    if !send_if_active(cancel_token, reply_tx, head) {
        return;
    }

    if !send_bytes_chunked(
        request.request_id,
        parsed.body,
        config.effective_chunk_size(),
        cancel_token,
        reply_tx,
    ) {
        return;
    }

    let _ = send_if_active(
        cancel_token,
        reply_tx,
        HostToEngine::FetchResponseComplete {
            request_id: request.request_id,
        },
    );
}

#[allow(clippy::too_many_arguments)]
async fn execute_http_fetch(
    session: NetworkSessionHyper,
    config: &NetworkBrokerConfig,
    next_task_id: &AtomicU64,
    request: FetchRequestInput,
    initial_url: Url,
    cancel_token: &CancellationToken,
    task_cancel: &Arc<Mutex<Option<NetworkTaskCancellation>>>,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
) {
    let request_id = request.request_id;
    let method = match Method::from_bytes(request.method.as_bytes()) {
        Ok(method) => method,
        Err(err) => {
            send_failed(
                cancel_token,
                reply_tx,
                request_id,
                &format!("invalid HTTP method '{}': {err}", request.method),
            );
            return;
        }
    };
    let headers = match build_request_headers(&request.headers, config.user_agent.as_deref()) {
        Ok(headers) => headers,
        Err(err) => {
            send_failed(cancel_token, reply_tx, request_id, &err);
            return;
        }
    };

    let started = start_http_with_redirects(
        &session,
        config,
        next_task_id,
        method,
        headers,
        request.body,
        initial_url,
        cancel_token,
        task_cancel,
    )
    .await;

    let (receiving, final_url) = match started {
        StartHttpOutcome::Receiving(receiving, final_url) => (receiving, final_url),
        StartHttpOutcome::Cancelled => return,
        StartHttpOutcome::Failed(err) => {
            send_failed(cancel_token, reply_tx, request_id, &err);
            return;
        }
    };

    stream_http_response(
        request_id,
        receiving,
        &final_url,
        config.effective_chunk_size(),
        cancel_token,
        reply_tx,
    )
    .await;
}

enum StartHttpOutcome {
    Receiving(
        monel_network::NetworkDataTaskHyper<monel_network::Receiving>,
        Url,
    ),
    Cancelled,
    Failed(String),
}

#[allow(clippy::too_many_arguments)]
async fn start_http_with_redirects(
    session: &NetworkSessionHyper,
    config: &NetworkBrokerConfig,
    next_task_id: &AtomicU64,
    mut method: Method,
    mut headers: HeaderMap,
    mut body_bytes: Vec<u8>,
    mut current_url: Url,
    cancel_token: &CancellationToken,
    task_cancel: &Arc<Mutex<Option<NetworkTaskCancellation>>>,
) -> StartHttpOutcome {
    current_url.set_fragment(None);
    let mut redirects = 0_usize;

    loop {
        if cancel_token.is_cancelled() {
            return StartHttpOutcome::Cancelled;
        }
        let uri = match current_url.as_str().parse::<Uri>() {
            Ok(uri) => uri,
            Err(err) => {
                return StartHttpOutcome::Failed(format!("invalid HTTP request URI: {err}"));
            }
        };
        let req_body = if body_bytes.is_empty() {
            upload_request_body(Vec::new())
        } else {
            upload_request_body(vec![NetworkUploadElement::Data(Bytes::from(
                body_bytes.clone(),
            ))])
        };
        let (task, cancellation) = match session.request_data_task(
            allocate_task_id(next_task_id),
            method.clone(),
            uri,
            headers.clone(),
            req_body,
            HstsRequestPolicy::new(true, true),
        ) {
            Ok(pair) => pair,
            Err(err) => {
                return StartHttpOutcome::Failed(format!("failed to create network task: {err}"));
            }
        };

        if let Ok(mut guard) = task_cancel.lock() {
            if cancel_token.is_cancelled() {
                cancellation.cancel();
                return StartHttpOutcome::Cancelled;
            }
            *guard = Some(cancellation);
        }

        let start_result = tokio::select! {
            biased;
            () = cancel_token.cancelled() => return StartHttpOutcome::Cancelled,
            result = task.start() => result,
        };

        match start_result {
            Ok(NetworkTaskStart::Cancelled(_)) => return StartHttpOutcome::Cancelled,
            Ok(NetworkTaskStart::HstsUpgrade { target, .. }) => {
                redirects += 1;
                if redirects > config.max_redirects {
                    return StartHttpOutcome::Failed(format!(
                        "exceeded maximum redirects ({})",
                        config.max_redirects
                    ));
                }
                let Ok(mut upgraded) = Url::parse(&target.to_string()) else {
                    return StartHttpOutcome::Failed(format!(
                        "invalid HSTS upgrade target '{target}'"
                    ));
                };
                upgraded.set_fragment(None);
                current_url = upgraded;
            }
            Ok(NetworkTaskStart::Receiving(receiving)) => {
                let status = receiving.metadata().status();
                let location = is_redirect_status(status)
                    .then(|| {
                        receiving
                            .metadata()
                            .headers()
                            .get(LOCATION)
                            .and_then(|val| val.to_str().ok())
                    })
                    .flatten();
                let Some(location) = location else {
                    return StartHttpOutcome::Receiving(receiving, current_url);
                };
                redirects += 1;
                if redirects > config.max_redirects {
                    return StartHttpOutcome::Failed(format!(
                        "exceeded maximum redirects ({})",
                        config.max_redirects
                    ));
                }
                match apply_redirect(
                    status,
                    location,
                    &current_url,
                    &mut method,
                    &mut headers,
                    &mut body_bytes,
                ) {
                    Ok(next_url) => current_url = next_url,
                    Err(err) => return StartHttpOutcome::Failed(err),
                }
            }
            Err(failure) => return StartHttpOutcome::Failed(failure.error().to_string()),
        }
    }
}

fn apply_redirect(
    status: StatusCode,
    location: &str,
    current_url: &Url,
    method: &mut Method,
    headers: &mut HeaderMap,
    body_bytes: &mut Vec<u8>,
) -> Result<Url, String> {
    let mut next_url = current_url
        .join(location)
        .map_err(|err| format!("invalid redirect Location '{location}': {err}"))?;
    next_url.set_fragment(None);
    if !matches!(next_url.scheme(), "http" | "https") {
        return Err(format!(
            "redirected to unsupported URL scheme '{}'",
            next_url.scheme()
        ));
    }
    if !same_origin(current_url, &next_url) {
        headers.remove(AUTHORIZATION);
        headers.remove(PROXY_AUTHORIZATION);
        headers.remove(COOKIE);
    }
    if status == StatusCode::SEE_OTHER
        || ((status == StatusCode::MOVED_PERMANENTLY || status == StatusCode::FOUND)
            && *method == Method::POST)
    {
        *method = Method::GET;
        body_bytes.clear();
        headers.remove(CONTENT_LENGTH);
        headers.remove(CONTENT_TYPE);
    }
    Ok(next_url)
}

async fn stream_http_response(
    request_id: u64,
    receiving: monel_network::NetworkDataTaskHyper<monel_network::Receiving>,
    final_url: &Url,
    chunk_size: usize,
    cancel_token: &CancellationToken,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
) {
    let metadata = receiving.metadata();
    let status = metadata.status().as_u16().clamp(100, 599);
    let response_headers = collect_response_headers(metadata.headers());
    let default_mime = if status == 304 {
        ""
    } else {
        "application/octet-stream"
    };
    let mime_type = metadata
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|val| val.to_str().ok())
        .map_or_else(
            || default_mime.to_owned(),
            |ct| extract_mime_type(ct, default_mime),
        );

    if crate::avif_transcode::should_attempt_avif_transcode(status, &mime_type, final_url) {
        stream_avif_transcoded_response(
            request_id,
            status,
            response_headers,
            mime_type,
            receiving,
            final_url,
            chunk_size,
            cancel_token,
            reply_tx,
        )
        .await;
        return;
    }

    let head = HostToEngine::FetchResponseHead {
        request_id,
        status,
        final_url: clamp_utf8(final_url.as_str(), MAX_URL_BYTES),
        headers: response_headers,
        mime_type: clamp_utf8(&mime_type, MAX_MIME_TYPE_BYTES),
    };
    if !send_if_active(cancel_token, reply_tx, head) {
        return;
    }

    stream_http_body_remaining(request_id, receiving, chunk_size, cancel_token, reply_tx).await;
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn stream_avif_transcoded_response(
    request_id: u64,
    status: u16,
    mut response_headers: Vec<(String, String)>,
    mime_type: String,
    mut current: monel_network::NetworkDataTaskHyper<monel_network::Receiving>,
    final_url: &Url,
    chunk_size: usize,
    cancel_token: &CancellationToken,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
) {
    let mut buffered = Vec::new();

    loop {
        let next_result = tokio::select! {
            biased;
            () = cancel_token.cancelled() => return,
            result = current.next() => result,
        };
        match next_result {
            Ok(NetworkTaskProgress::Frame(NetworkResponseFrame::Data(data), next_task)) => {
                if buffered.len().saturating_add(data.len())
                    > crate::avif_transcode::MAX_AVIF_TRANSCODE_BYTES
                {
                    // Flush original head + buffered data + current chunk, then stream rest.
                    let head = HostToEngine::FetchResponseHead {
                        request_id,
                        status,
                        final_url: clamp_utf8(final_url.as_str(), MAX_URL_BYTES),
                        headers: response_headers,
                        mime_type: clamp_utf8(&mime_type, MAX_MIME_TYPE_BYTES),
                    };
                    if !send_if_active(cancel_token, reply_tx, head) {
                        return;
                    }
                    if !send_bytes_chunked(request_id, buffered, chunk_size, cancel_token, reply_tx)
                        || !send_bytes_chunked(request_id, data, chunk_size, cancel_token, reply_tx)
                    {
                        return;
                    }
                    stream_http_body_remaining(
                        request_id,
                        next_task,
                        chunk_size,
                        cancel_token,
                        reply_tx,
                    )
                    .await;
                    return;
                }
                buffered.extend_from_slice(&data);
                current = next_task;
            }
            Ok(NetworkTaskProgress::Frame(NetworkResponseFrame::Trailers(_), next_task)) => {
                current = next_task;
            }
            Ok(NetworkTaskProgress::Completed(_)) => break,
            Ok(NetworkTaskProgress::Cancelled(_)) => return,
            Err(failure) => {
                send_failed(
                    cancel_token,
                    reply_tx,
                    request_id,
                    &failure.error().to_string(),
                );
                return;
            }
        }
    }

    if cancel_token.is_cancelled() {
        return;
    }

    let transcode_input = buffered;
    let transcode_outcome = tokio::task::spawn_blocking(move || {
        match crate::avif_transcode::transcode_avif_to_png(&transcode_input) {
            Ok(png) => Ok(png),
            Err(err) => Err((err, transcode_input)),
        }
    })
    .await;

    let (final_mime, final_bytes) = match transcode_outcome {
        Ok(Ok(png_bytes)) => {
            response_headers.retain(|(name, _)| {
                !name.eq_ignore_ascii_case("content-type")
                    && !name.eq_ignore_ascii_case("content-length")
            });
            response_headers.push(("content-type".to_owned(), "image/png".to_owned()));
            response_headers.push(("content-length".to_owned(), png_bytes.len().to_string()));
            ("image/png".to_owned(), png_bytes)
        }
        Ok(Err((err, orig))) => {
            debug!(
                request_id,
                url = %final_url,
                error = %err,
                "AVIF transcode skipped; forwarding original image bytes"
            );
            (mime_type, orig)
        }
        Err(join_err) => {
            send_failed(
                cancel_token,
                reply_tx,
                request_id,
                &format!("AVIF transcode task failed: {join_err}"),
            );
            return;
        }
    };

    let head = HostToEngine::FetchResponseHead {
        request_id,
        status,
        final_url: clamp_utf8(final_url.as_str(), MAX_URL_BYTES),
        headers: response_headers,
        mime_type: clamp_utf8(&final_mime, MAX_MIME_TYPE_BYTES),
    };
    if !send_if_active(cancel_token, reply_tx, head) {
        return;
    }
    if !send_bytes_chunked(request_id, final_bytes, chunk_size, cancel_token, reply_tx) {
        return;
    }
    let _ = send_if_active(
        cancel_token,
        reply_tx,
        HostToEngine::FetchResponseComplete { request_id },
    );
}

fn send_bytes_chunked(
    request_id: u64,
    bytes: impl AsRef<[u8]> + Into<Vec<u8>>,
    chunk_size: usize,
    cancel_token: &CancellationToken,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
) -> bool {
    let send = |data| {
        send_if_active(
            cancel_token,
            reply_tx,
            HostToEngine::FetchResponseChunk { request_id, data },
        )
    };
    let body = bytes.as_ref();
    if body.is_empty() {
        return true;
    }
    // Bytes can return its allocation when uniquely owned. For larger bodies,
    // split before conversion so shared storage is copied only once per chunk.
    if body.len() <= chunk_size {
        return send(bytes.into());
    }
    body.chunks(chunk_size).all(|chunk| send(chunk.to_vec()))
}

async fn stream_http_body_remaining(
    request_id: u64,
    mut current: monel_network::NetworkDataTaskHyper<monel_network::Receiving>,
    chunk_size: usize,
    cancel_token: &CancellationToken,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
) {
    loop {
        let next_result = tokio::select! {
            biased;
            () = cancel_token.cancelled() => return,
            result = current.next() => result,
        };
        match next_result {
            Ok(NetworkTaskProgress::Frame(NetworkResponseFrame::Data(data), next_task)) => {
                if !send_bytes_chunked(request_id, data, chunk_size, cancel_token, reply_tx) {
                    return;
                }
                current = next_task;
            }
            Ok(NetworkTaskProgress::Frame(NetworkResponseFrame::Trailers(_), next_task)) => {
                current = next_task;
            }
            Ok(NetworkTaskProgress::Completed(_)) => {
                let _ = send_if_active(
                    cancel_token,
                    reply_tx,
                    HostToEngine::FetchResponseComplete { request_id },
                );
                return;
            }
            Ok(NetworkTaskProgress::Cancelled(_)) => return,
            Err(failure) => {
                send_failed(
                    cancel_token,
                    reply_tx,
                    request_id,
                    &failure.error().to_string(),
                );
                return;
            }
        }
    }
}

fn allocate_task_id(counter: &AtomicU64) -> NetworkTaskIdentifier {
    let raw = counter.fetch_add(1, Ordering::Relaxed);
    let nz = NonZeroU64::new(raw.max(1)).unwrap_or(NonZeroU64::MIN);
    NetworkTaskIdentifier::new(nz)
}

fn build_request_headers(
    raw_headers: &[(String, String)],
    default_user_agent: Option<&str>,
) -> Result<HeaderMap, String> {
    let mut map = HeaderMap::with_capacity(raw_headers.len() + 1);
    for (name, value) in raw_headers {
        let header_name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|err| format!("invalid request header name '{name}': {err}"))?;
        let header_value = HeaderValue::from_str(value)
            .map_err(|err| format!("invalid request header value for '{name}': {err}"))?;
        map.append(header_name, header_value);
    }
    if !map.contains_key(USER_AGENT)
        && let Some(ua) = default_user_agent
        && let Ok(val) = HeaderValue::from_str(ua)
    {
        map.insert(USER_AGENT, val);
    }
    Ok(map)
}

fn collect_response_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(headers.len().min(MAX_HEADERS));
    for (name, value) in headers {
        if out.len() >= MAX_HEADERS {
            warn!(
                max = MAX_HEADERS,
                "truncating oversized HTTP response header list"
            );
            break;
        }
        let name_str = clamp_utf8(name.as_str(), MAX_HEADER_NAME_BYTES);
        if name_str.is_empty() {
            continue;
        }
        let value_str = String::from_utf8_lossy(value.as_bytes());
        let clamped_val = clamp_utf8(&value_str, MAX_HEADER_VALUE_BYTES);
        out.push((name_str, clamped_val));
    }
    out
}

fn extract_mime_type(content_type: &str, default: &str) -> String {
    let raw = content_type.split(';').next().map_or("", str::trim);
    if raw.is_empty() {
        default.to_owned()
    } else {
        raw.to_ascii_lowercase()
    }
}

const fn is_redirect_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    )
}

fn same_origin(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str() == b.host_str()
        && a.port_or_known_default() == b.port_or_known_default()
}

fn clamp_utf8(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input[..end].to_owned()
}

fn send_if_active(
    cancel_token: &CancellationToken,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
    msg: HostToEngine,
) -> bool {
    if cancel_token.is_cancelled() {
        return false;
    }
    reply_tx.send(msg).is_ok()
}

fn send_failed(
    cancel_token: &CancellationToken,
    reply_tx: &mpsc::UnboundedSender<HostToEngine>,
    request_id: u64,
    error: &str,
) {
    let _ = send_if_active(
        cancel_token,
        reply_tx,
        HostToEngine::FetchResponseFailed {
            request_id,
            error: clamp_utf8(error, MAX_ERROR_BYTES),
        },
    );
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    #[test]
    fn transfers_owned_response_storage_and_splits_shared_slices_in_order() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let mut receive = || {
            let HostToEngine::FetchResponseChunk {
                request_id: 7,
                data,
            } = rx.try_recv().expect("response chunk")
            else {
                panic!("unexpected fetch reply");
            };
            data
        };
        let body = Bytes::from(vec![1, 2, 3, 4]);
        let allocation = body.as_ptr();
        assert!(send_bytes_chunked(7, body, 4, &cancel, &tx));
        let data = receive();
        assert_eq!(data.as_ptr(), allocation);
        assert_eq!(data, [1, 2, 3, 4]);

        let shared = Bytes::from(data);
        assert!(send_bytes_chunked(7, shared.slice(1..), 2, &cancel, &tx));
        assert_eq!(receive(), [2, 3]);
        assert_eq!(receive(), [4]);
        assert_eq!(shared.as_ref(), [1, 2, 3, 4]);
        assert!(send_bytes_chunked(7, Bytes::new(), 2, &cancel, &tx));
        cancel.cancel();
        assert!(!send_bytes_chunked(7, shared, 2, &cancel, &tx));
        assert!(!send_bytes_chunked(7, vec![1], 2, &cancel, &tx));
        assert!(rx.is_empty());
    }

    #[test]
    fn parses_plain_and_base64_data_urls() {
        let plain = parse_data_url("data:text/html;charset=utf-8,<h1>Hello%20World</h1>")
            .expect("plain data URL parses");
        assert_eq!(plain.mime_type, "text/html");
        assert_eq!(plain.content_type, "text/html;charset=utf-8");
        assert_eq!(plain.body, b"<h1>Hello World</h1>");

        let b64 = parse_data_url("data:text/plain;base64,SGVsbG8gTW9uZWwh")
            .expect("base64 data URL parses");
        assert_eq!(b64.mime_type, "text/plain");
        assert_eq!(b64.body, b"Hello Monel!");

        let default_mime = parse_data_url("data:,ok").expect("default mime parses");
        assert_eq!(default_mime.mime_type, "text/plain");
        assert_eq!(default_mime.body, b"ok");
    }

    #[tokio::test]
    async fn broker_fetches_http_streams_chunks_and_rejects_unsupported_schemes() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local test server");
        let addr = listener.local_addr().expect("local addr");

        let body_payload = "A".repeat(4096);
        let expected_body = body_payload.clone();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept client");
            let mut req_buf = [0_u8; 2048];
            let _ = socket.read(&mut req_buf).await.expect("read request");
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_payload.len(),
                body_payload
            );
            socket
                .write_all(response.as_bytes())
                .await
                .expect("write response");
        });

        let broker = NetworkBroker::new(
            &tokio::runtime::Handle::current(),
            NetworkBrokerConfig {
                chunk_size: 1024,
                ..NetworkBrokerConfig::default()
            },
        )
        .expect("create NetworkBroker");

        let (tx, mut rx) = mpsc::unbounded_channel();
        broker.start_fetch(
            FetchRequestInput {
                request_id: 1,
                page_id: 1,
                method: "GET".to_owned(),
                url: format!("http://{addr}/index.html"),
                headers: Vec::new(),
                body: Vec::new(),
            },
            tx.clone(),
        );

        let head = rx.recv().await.expect("receive FetchResponseHead");
        match head {
            HostToEngine::FetchResponseHead {
                request_id,
                status,
                mime_type,
                ..
            } => {
                assert_eq!(request_id, 1);
                assert_eq!(status, 200);
                assert_eq!(mime_type, "text/html");
            }
            other => panic!("expected FetchResponseHead, got {other:?}"),
        }

        let mut received = Vec::new();
        let mut chunk_count = 0_usize;
        loop {
            match rx.recv().await.expect("receive next fetch message") {
                HostToEngine::FetchResponseChunk { request_id, data } => {
                    assert_eq!(request_id, 1);
                    assert!(data.len() <= 1024);
                    chunk_count += 1;
                    received.extend_from_slice(&data);
                }
                HostToEngine::FetchResponseComplete { request_id } => {
                    assert_eq!(request_id, 1);
                    break;
                }
                other => panic!("unexpected fetch message: {other:?}"),
            }
        }
        assert!(
            chunk_count >= 4,
            "expected chunked streaming, got {chunk_count}"
        );
        assert_eq!(received, expected_body.as_bytes());
        server.await.expect("server completes");
    }

    #[tokio::test]
    async fn broker_handles_data_urls_and_rejects_unsupported_schemes() {
        let broker = NetworkBroker::new(
            &tokio::runtime::Handle::current(),
            NetworkBrokerConfig::default(),
        )
        .expect("create NetworkBroker");
        let (tx, mut rx) = mpsc::unbounded_channel();

        // Unsupported scheme must fail with typed FetchResponseFailed.
        broker.start_fetch(
            FetchRequestInput {
                request_id: 2,
                page_id: 1,
                method: "GET".to_owned(),
                url: "file:///etc/passwd".to_owned(),
                headers: Vec::new(),
                body: Vec::new(),
            },
            tx.clone(),
        );
        match rx.recv().await.expect("receive scheme error") {
            HostToEngine::FetchResponseFailed { request_id, error } => {
                assert_eq!(request_id, 2);
                assert!(
                    error.contains("unsupported URL scheme 'file'"),
                    "got: {error}"
                );
            }
            other => panic!("expected FetchResponseFailed, got {other:?}"),
        }

        // Data URL must succeed cleanly without hitting network.
        broker.start_fetch(
            FetchRequestInput {
                request_id: 3,
                page_id: 1,
                method: "GET".to_owned(),
                url: "data:text/html,<p>Hi</p>".to_owned(),
                headers: Vec::new(),
                body: Vec::new(),
            },
            tx,
        );
        assert!(matches!(
            rx.recv().await,
            Some(HostToEngine::FetchResponseHead {
                request_id: 3,
                status: 200,
                ..
            })
        ));
        assert!(matches!(
            rx.recv().await,
            Some(HostToEngine::FetchResponseChunk {
                request_id: 3,
                ref data
            }) if data == b"<p>Hi</p>"
        ));
        assert!(matches!(
            rx.recv().await,
            Some(HostToEngine::FetchResponseComplete { request_id: 3 })
        ));
    }
}
