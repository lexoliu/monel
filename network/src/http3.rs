//! Production HTTP/3 (QUIC) transport and RFC 7838 `Alt-Svc` discovery.
//!
//! Built on pure-Rust `quinn`, `h3`, `h3-quinn`, `zenwave`, and `rustls 0.23`
//! (`aws-lc-rs`) with native system trust roots.

use std::{
    collections::HashMap,
    fmt::{self, Debug, Formatter},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, Once,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use bytes::{Buf, Bytes};
use http_body_util::BodyExt;
use hyper::{HeaderMap, Request, Uri, Version, header};
use lru::LruCache;
use rustls::{ClientConfig, RootCertStore};
use thiserror::Error;
use tokio::{
    net::lookup_host,
    runtime::Handle,
    sync::{Mutex as AsyncMutex, watch},
    task::{JoinHandle, JoinSet},
};
use tokio_util::sync::CancellationToken;

use crate::{
    NetworkResponseFrame, NetworkResponseMetadata, NetworkTaskCancellation, NetworkTaskIdentifier,
    RequestBody,
    encoding::{
        ContentEncodingError, DecodedFrameState, DecodedStep, apply_default_accept_encoding,
        prepare_response_decoder,
    },
};

/// Default bounded capacity of the per-origin `Alt-Svc` LRU cache.
pub const DEFAULT_ALT_SVC_CAPACITY: usize = 1024;

/// Default negative cooldown applied to an origin after a QUIC handshake failure.
pub const DEFAULT_ALT_SVC_FAILURE_COOLDOWN: Duration = Duration::from_secs(300);

/// Default `Alt-Svc` freshness lifetime when `ma` is omitted (RFC 7838 Section 3).
const ALT_SVC_DEFAULT_MAX_AGE: Duration = Duration::from_hours(24);

/// Upper cap for `Alt-Svc` `ma` values (365 days) to avoid `Instant` overflow.
const ALT_SVC_MAX_AGE_CAP: Duration = Duration::from_hours(365 * 24);

/// Default QUIC handshake timeout before falling back to HTTP/2 or HTTP/1.1.
const DEFAULT_QUIC_CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);

/// Maximum Happy-Eyeballs wait budget for opportunistic `Alt-Svc` HTTP/3
/// upgrades before falling back immediately to an already-warm HTTP/2 pool.
const ALT_SVC_FAST_UPGRADE_WAIT: Duration = Duration::from_millis(250);

/// Consecutive QUIC timeouts across origins before temporarily suppressing
/// opportunistic `Alt-Svc` blocking waits on UDP-blocked networks.
const QUIC_CONSECUTIVE_TIMEOUT_SUPPRESS_THRESHOLD: usize = 2;

/// QUIC connection idle timeout (aligned with `zenwave::transport::quic`).
const QUIC_MAX_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// QUIC keep-alive interval while streams are active.
const QUIC_KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(10);

/// Per-stream QUIC receive window (16 MiB) for high-BDP transfers.
const QUIC_STREAM_RECEIVE_WINDOW: quinn::VarInt = quinn::VarInt::from_u32(16 * 1024 * 1024);

static CRYPTO_PROVIDER_INIT: Once = Once::new();

/// Ensures `rustls` uses `aws-lc-rs` as the process-wide default crypto provider.
pub(crate) fn ensure_rustls_provider() {
    CRYPTO_PROVIDER_INIT.call_once(|| {
        let _ignored = rustls::crypto::aws_lc_rs::default_provider().install_default();
    });
}

/// Canonical `(host, port)` key for `Alt-Svc` discovery and HTTP/3 pooling.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AltSvcOrigin {
    host: String,
    port: u16,
}

impl AltSvcOrigin {
    /// Constructs a normalized origin key (lowercased host without trailing dot).
    pub fn new(host: &str, port: u16) -> Self {
        Self {
            host: normalize_host(host),
            port,
        }
    }

    /// Extracts an `https` origin from a request URI.
    pub fn from_uri(uri: &Uri) -> Option<Self> {
        if uri.scheme_str() != Some("https") {
            return None;
        }
        let host = uri.host()?;
        let port = uri.port_u16().unwrap_or(443);
        Some(Self::new(host, port))
    }

    /// Returns the normalized host name or IP literal.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Returns the origin port.
    pub const fn port(&self) -> u16 {
        self.port
    }
}

fn normalize_host(host: &str) -> String {
    host.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.')
        .to_ascii_lowercase()
}

/// A parsed RFC 7838 `Alt-Svc` header value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AltSvcDirective {
    /// `Alt-Svc: clear` withdraws previously advertised alternatives.
    Clear,
    /// One or more `protocol-id="alt-authority"` alternatives.
    Alternatives(Vec<AltSvcAlternative>),
}

/// One parsed alternative service entry from an `Alt-Svc` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AltSvcAlternative {
    /// Percent-decoded ALPN protocol ID (e.g. `h3`, `h3-29`).
    pub protocol: String,
    /// Optional alternative host; `None` means the origin's own host.
    pub host: Option<String>,
    /// Alternative UDP/TCP port.
    pub port: u16,
    /// Advertised freshness lifetime (`ma`).
    pub max_age: Duration,
}

/// Errors returned while parsing a malformed RFC 7838 `Alt-Svc` header value.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AltSvcParseError {
    /// Header value is neither `clear` nor a valid `protocol="authority"` entry.
    #[error("malformed Alt-Svc alternative entry")]
    MalformedAlternative,
    /// Protocol identifier is empty or has invalid percent-encoding.
    #[error("invalid Alt-Svc protocol identifier")]
    InvalidProtocolId,
    /// Authority string is not a valid quoted `[host]:port`.
    #[error("invalid Alt-Svc authority")]
    InvalidAuthority,
    /// `ma` parameter is not a valid non-negative integer number of seconds.
    #[error("invalid Alt-Svc ma parameter")]
    InvalidMaxAge,
}

/// Parses an RFC 7838 `Alt-Svc` header value.
///
/// Supports `clear`, comma-separated lists of `protocol="host:port"; ma=...`,
/// quoted-string escaping, percent-encoded protocol IDs, IPv6 bracketed hosts,
/// and `h3` / `h3-29` advertisements.
///
/// # Errors
///
/// Returns an [`AltSvcParseError`] when the value violates RFC 7838 syntax.
pub fn parse_alt_svc(value: &str) -> Result<AltSvcDirective, AltSvcParseError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(AltSvcParseError::MalformedAlternative);
    }
    if trimmed.eq_ignore_ascii_case("clear") {
        return Ok(AltSvcDirective::Clear);
    }
    let mut alternatives = Vec::new();
    for entry in split_outside_quotes(trimmed, ',') {
        let entry = entry.trim();
        if entry.is_empty() {
            return Err(AltSvcParseError::MalformedAlternative);
        }
        alternatives.push(parse_alt_value(entry)?);
    }
    Ok(AltSvcDirective::Alternatives(alternatives))
}

fn parse_alt_value(entry: &str) -> Result<AltSvcAlternative, AltSvcParseError> {
    let (raw_protocol, rest) = entry
        .split_once('=')
        .ok_or(AltSvcParseError::MalformedAlternative)?;
    let protocol = percent_decode_protocol(raw_protocol.trim())?;
    let (authority, rest) = parse_quoted_string(rest.trim_start())?;
    let (host, port) = parse_alt_authority(&authority)?;

    let rest = rest.trim_start();
    if !rest.is_empty() && !rest.starts_with(';') {
        return Err(AltSvcParseError::MalformedAlternative);
    }

    let mut max_age = ALT_SVC_DEFAULT_MAX_AGE;
    for parameter in split_outside_quotes(rest, ';') {
        let parameter = parameter.trim();
        if parameter.is_empty() {
            continue;
        }
        let (key, raw_val) = parameter
            .split_once('=')
            .ok_or(AltSvcParseError::MalformedAlternative)?;
        if key.trim().eq_ignore_ascii_case("ma") {
            let seconds = raw_val
                .trim()
                .trim_matches('"')
                .parse::<u64>()
                .map_err(|_| AltSvcParseError::InvalidMaxAge)?;
            max_age = Duration::from_secs(seconds).min(ALT_SVC_MAX_AGE_CAP);
        }
    }

    Ok(AltSvcAlternative {
        protocol,
        host,
        port,
        max_age,
    })
}

fn split_outside_quotes(value: &str, delimiter: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut start = 0;
    for (index, ch) in value.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            _ if ch == delimiter && !in_quotes => {
                parts.push(&value[start..index]);
                start = index + ch.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&value[start..]);
    parts
}

fn parse_quoted_string(value: &str) -> Result<(String, &str), AltSvcParseError> {
    let rest = value
        .strip_prefix('"')
        .ok_or(AltSvcParseError::InvalidAuthority)?;
    let mut content = String::new();
    let mut escaped = false;
    for (index, ch) in rest.char_indices() {
        if escaped {
            content.push(ch);
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '"' => return Ok((content, &rest[index + 1..])),
            _ => content.push(ch),
        }
    }
    Err(AltSvcParseError::InvalidAuthority)
}

fn parse_alt_authority(authority: &str) -> Result<(Option<String>, u16), AltSvcParseError> {
    let (host_part, port_part) = if let Some(rest) = authority.strip_prefix('[') {
        let (ipv6, after_bracket) = rest
            .split_once(']')
            .ok_or(AltSvcParseError::InvalidAuthority)?;
        let port = after_bracket
            .strip_prefix(':')
            .ok_or(AltSvcParseError::InvalidAuthority)?;
        (ipv6, port)
    } else {
        authority
            .rsplit_once(':')
            .ok_or(AltSvcParseError::InvalidAuthority)?
    };
    let port = port_part
        .parse::<u16>()
        .ok()
        .filter(|port| *port != 0)
        .ok_or(AltSvcParseError::InvalidAuthority)?;
    let host = if host_part.is_empty() {
        None
    } else {
        Some(normalize_host(host_part))
    };
    Ok((host, port))
}

fn percent_decode_protocol(raw: &str) -> Result<String, AltSvcParseError> {
    if raw.is_empty() {
        return Err(AltSvcParseError::InvalidProtocolId);
    }
    let bytes = raw.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'%' {
            if index + 2 >= bytes.len() {
                return Err(AltSvcParseError::InvalidProtocolId);
            }
            let hi = decode_hex(bytes[index + 1]).ok_or(AltSvcParseError::InvalidProtocolId)?;
            let lo = decode_hex(bytes[index + 2]).ok_or(AltSvcParseError::InvalidProtocolId)?;
            decoded.push((hi << 4) | lo);
            index += 3;
        } else if is_http_token_byte(byte) {
            decoded.push(byte);
            index += 1;
        } else {
            return Err(AltSvcParseError::InvalidProtocolId);
        }
    }
    String::from_utf8(decoded).map_err(|_| AltSvcParseError::InvalidProtocolId)
}

const fn decode_hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

const fn is_http_token_byte(byte: u8) -> bool {
    matches!(
        byte,
        b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_'
            | b'`' | b'|' | b'~' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'
    )
}

/// A usable cached HTTP/3 endpoint for an origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AltSvcEndpoint {
    /// Advertised UDP port.
    pub port: u16,
    /// Expiration timestamp of the advertisement.
    pub expires_at: Instant,
}

#[derive(Debug, Clone)]
struct AltSvcEntry {
    endpoint: Option<AltSvcEndpoint>,
    cooldown_until: Option<Instant>,
}

/// Bounded per-origin LRU cache of RFC 7838 `Alt-Svc` advertisements and QUIC
/// negative cooldowns.
#[derive(Clone)]
pub struct AltSvcCache {
    entries: Arc<Mutex<LruCache<AltSvcOrigin, AltSvcEntry>>>,
    failure_cooldown: Duration,
}

impl Debug for AltSvcCache {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        let len = self.entries.lock().map_or(0, |guard| guard.len());
        formatter
            .debug_struct("AltSvcCache")
            .field("entries", &len)
            .field("failure_cooldown", &self.failure_cooldown)
            .finish()
    }
}

impl Default for AltSvcCache {
    fn default() -> Self {
        Self::new()
    }
}

impl AltSvcCache {
    /// Creates a cache with default capacity (`1024`) and failure cooldown (`60s`).
    ///
    /// # Panics
    ///
    /// Panics only if `DEFAULT_ALT_SVC_CAPACITY` is zero.
    pub fn new() -> Self {
        Self::with_capacity_and_cooldown(
            NonZeroUsize::new(DEFAULT_ALT_SVC_CAPACITY).expect("default capacity is nonzero"),
            DEFAULT_ALT_SVC_FAILURE_COOLDOWN,
        )
    }

    /// Creates a cache with explicit LRU capacity and QUIC negative cooldown.
    pub fn with_capacity_and_cooldown(capacity: NonZeroUsize, failure_cooldown: Duration) -> Self {
        Self {
            entries: Arc::new(Mutex::new(LruCache::new(capacity))),
            failure_cooldown,
        }
    }

    /// Records every `Alt-Svc` header observed on an HTTPS response for `origin`.
    pub fn observe_headers(&self, origin: &AltSvcOrigin, headers: &HeaderMap) {
        self.observe_headers_at(origin, headers, Instant::now());
    }

    /// Records `Alt-Svc` headers using an explicit clock timestamp.
    pub fn observe_headers_at(&self, origin: &AltSvcOrigin, headers: &HeaderMap, now: Instant) {
        let mut saw_clear = false;
        let mut selected_h3: Option<(u16, Duration)> = None;
        let mut selected_h3_draft: Option<(u16, Duration)> = None;
        let mut saw_zero_max_age_h3 = false;

        for value in headers.get_all(header::ALT_SVC) {
            let Ok(text) = value.to_str() else {
                tracing::debug!(host = %origin.host(), "ignoring non-ASCII Alt-Svc header");
                continue;
            };
            match parse_alt_svc(text) {
                Ok(AltSvcDirective::Clear) => {
                    saw_clear = true;
                }
                Ok(AltSvcDirective::Alternatives(alternatives)) => {
                    for alternative in alternatives {
                        if !is_same_origin_host(alternative.host.as_deref(), origin.host()) {
                            continue;
                        }
                        if alternative.protocol == "h3" {
                            if alternative.max_age.is_zero() {
                                saw_zero_max_age_h3 = true;
                            } else if selected_h3.is_none() {
                                selected_h3 = Some((alternative.port, alternative.max_age));
                            }
                        } else if alternative.protocol == "h3-29" {
                            if alternative.max_age.is_zero() {
                                saw_zero_max_age_h3 = true;
                            } else if selected_h3_draft.is_none() {
                                selected_h3_draft = Some((alternative.port, alternative.max_age));
                            }
                        }
                    }
                }
                Err(error) => {
                    tracing::debug!(
                        host = %origin.host(),
                        %error,
                        "ignoring malformed Alt-Svc header"
                    );
                }
            }
        }

        let chosen = selected_h3.or(selected_h3_draft);
        if !saw_clear && chosen.is_none() && !saw_zero_max_age_h3 {
            return;
        }

        let Ok(mut guard) = self.entries.lock() else {
            return;
        };
        if let Some((port, max_age)) = chosen {
            let expires_at = now.checked_add(max_age).unwrap_or(now);
            let existing_cooldown = guard
                .peek(origin)
                .and_then(|entry| entry.cooldown_until)
                .filter(|until| *until > now);
            guard.put(
                origin.clone(),
                AltSvcEntry {
                    endpoint: Some(AltSvcEndpoint { port, expires_at }),
                    cooldown_until: existing_cooldown,
                },
            );
        } else if saw_clear || saw_zero_max_age_h3 {
            let existing_cooldown = guard
                .peek(origin)
                .and_then(|entry| entry.cooldown_until)
                .filter(|until| *until > now);
            if let Some(cooldown_until) = existing_cooldown {
                guard.put(
                    origin.clone(),
                    AltSvcEntry {
                        endpoint: None,
                        cooldown_until: Some(cooldown_until),
                    },
                );
            } else {
                guard.pop(origin);
            }
        }
    }

    /// Looks up a fresh, non-cooled-down HTTP/3 endpoint for `origin`.
    pub fn lookup(&self, origin: &AltSvcOrigin) -> Option<AltSvcEndpoint> {
        self.lookup_at(origin, Instant::now())
    }

    /// Looks up a fresh HTTP/3 endpoint using an explicit clock timestamp.
    pub fn lookup_at(&self, origin: &AltSvcOrigin, now: Instant) -> Option<AltSvcEndpoint> {
        let mut guard = self.entries.lock().ok()?;
        let entry = guard.get_mut(origin)?;
        if entry.cooldown_until.is_some_and(|until| until > now) {
            return None;
        }
        entry.cooldown_until = None;
        match entry.endpoint {
            Some(endpoint) if endpoint.expires_at > now => Some(endpoint),
            _ => {
                guard.pop(origin);
                None
            }
        }
    }

    /// Records a QUIC failure for `origin`, suppressing HTTP/3 attempts during
    /// the negative cooldown period.
    pub fn record_failure(&self, origin: &AltSvcOrigin) {
        self.record_failure_at(origin, Instant::now());
    }

    /// Records a QUIC failure at an explicit timestamp.
    pub fn record_failure_at(&self, origin: &AltSvcOrigin, now: Instant) {
        let Ok(mut guard) = self.entries.lock() else {
            return;
        };
        let cooldown_until = now.checked_add(self.failure_cooldown).unwrap_or(now);
        let endpoint = guard.peek(origin).and_then(|entry| entry.endpoint);
        guard.put(
            origin.clone(),
            AltSvcEntry {
                endpoint,
                cooldown_until: Some(cooldown_until),
            },
        );
    }

    /// Removes any cached alternative and cooldown state for `origin`.
    pub fn clear(&self, origin: &AltSvcOrigin) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.pop(origin);
        }
    }

    /// Returns the number of tracked origins currently in the bounded LRU cache.
    pub fn len(&self) -> usize {
        self.entries.lock().map_or(0, |guard| guard.len())
    }

    /// Returns whether the cache contains zero entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn is_same_origin_host(alt_host: Option<&str>, origin_host: &str) -> bool {
    alt_host.is_none_or(|host| host.eq_ignore_ascii_case(origin_host))
}

/// Errors produced while establishing or driving an HTTP/3 request.
#[derive(Debug, Error)]
pub enum Http3Error {
    /// System trust roots could not be loaded.
    #[error("native trust store contains no usable certificates: {errors:?}")]
    NativeTrust {
        /// Platform root-loading diagnostics.
        errors: Vec<rustls_native_certs::Error>,
    },
    /// Additional CA certificate data was invalid.
    #[error("invalid extra CA certificate: {0}")]
    InvalidCertificate(String),
    /// QUIC TLS or transport configuration could not be constructed.
    #[error("invalid QUIC configuration: {0}")]
    QuicConfig(String),
    /// Local UDP socket for the QUIC endpoint could not be bound.
    #[error("failed to bind QUIC UDP endpoint: {0}")]
    BindEndpoint(#[source] std::io::Error),
    /// Request URI is missing `https` scheme or host authority.
    #[error("HTTP/3 requires an absolute https URI with a host")]
    InvalidUri,
    /// DNS resolution failed for the target origin.
    #[error("failed to resolve HTTP/3 origin: {0}")]
    Resolve(#[source] std::io::Error),
    /// QUIC connection initiation failed.
    #[error("QUIC connect failed: {0}")]
    QuicConnect(#[from] quinn::ConnectError),
    /// QUIC connection handshake or transport failed.
    #[error("QUIC connection failed: {0}")]
    QuicConnection(#[from] quinn::ConnectionError),
    /// QUIC connection establishment timed out.
    #[error("QUIC handshake timed out after {0:?}")]
    ConnectTimeout(Duration),
    /// HTTP/3 connection handshake or control stream failed.
    #[error("HTTP/3 connection failed: {0}")]
    H3Connection(#[from] h3::error::ConnectionError),
    /// HTTP/3 request or response stream failed.
    #[error("HTTP/3 stream failed: {0}")]
    H3Stream(#[from] h3::error::StreamError),
    /// Streaming request upload body yielded an error.
    #[error("HTTP/3 request upload body failed: {0}")]
    RequestBody(String),
    /// Underlying `zenwave` transport initialization failed.
    #[error("zenwave transport error: {0}")]
    Zenwave(String),
    /// A coalesced single-flight QUIC dial for this origin failed.
    #[error("coalesced QUIC handshake failed: {0}")]
    CoalescedDialFailed(String),
    /// Response `Content-Encoding` header or compressed payload was invalid.
    #[error("HTTP/3 content decoding failed: {0}")]
    ContentEncoding(#[from] ContentEncodingError),
}

#[derive(Clone)]
struct PooledH3Connection {
    sender: h3::client::SendRequest<h3_quinn::OpenStreams, Bytes>,
    closed: Arc<AtomicBool>,
}

impl PooledH3Connection {
    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }
}

#[derive(Clone)]
enum ConnectAttemptState {
    Pending,
    Ready(PooledH3Connection),
    Failed(String),
}

enum OriginPoolSlot {
    Connected(PooledH3Connection),
    Connecting(watch::Receiver<ConnectAttemptState>),
}

/// Shared HTTP/3 connection pool and `Alt-Svc` cache built on `quinn`, `h3`,
/// `h3-quinn`, `zenwave`, and `rustls 0.23` (`aws-lc-rs`).
#[derive(Clone)]
pub struct Http3Session {
    runtime: Handle,
    endpoint_v4: quinn::Endpoint,
    endpoint_v6: Option<quinn::Endpoint>,
    quic_client_config: quinn::ClientConfig,
    pool: Arc<AsyncMutex<HashMap<AltSvcOrigin, OriginPoolSlot>>>,
    alt_svc: AltSvcCache,
    zenwave_transport: zenwave::Transport,
    zenwave_backend: zenwave::backend::NativeBackend,
    connect_timeout: Duration,
    consecutive_timeouts: Arc<AtomicUsize>,
    udp_suppressed_until: Arc<Mutex<Option<Instant>>>,
}

impl Debug for Http3Session {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Http3Session")
            .field("alt_svc", &self.alt_svc)
            .field("connect_timeout", &self.connect_timeout)
            .finish_non_exhaustive()
    }
}

impl Http3Session {
    /// Constructs an HTTP/3 session using native system trust roots and
    /// `rustls 0.23` (`aws-lc-rs`), with ALPN fixed to `h3`.
    ///
    /// # Errors
    ///
    /// Returns [`Http3Error`] when native trust roots, QUIC configuration, or
    /// the UDP socket cannot be initialized.
    pub fn new(runtime: &Handle) -> Result<Self, Http3Error> {
        ensure_rustls_provider();
        let roots = Arc::new(load_native_root_store()?);
        Self::from_shared_roots(runtime, roots, DEFAULT_QUIC_CONNECT_TIMEOUT)
    }

    /// Constructs an HTTP/3 session sharing an already-loaded [`RootCertStore`]
    /// so system trust stores (such as the macOS Keychain) are only queried once
    /// per network session.
    ///
    /// # Errors
    ///
    /// Returns [`Http3Error`] when QUIC configuration or UDP socket binding fails.
    pub(crate) fn from_shared_roots(
        runtime: &Handle,
        roots: Arc<RootCertStore>,
        connect_timeout: Duration,
    ) -> Result<Self, Http3Error> {
        ensure_rustls_provider();
        let zenwave_transport = zenwave::Transport::builder()
            .build()
            .map_err(|error| Http3Error::Zenwave(error.to_string()))?;
        Self::from_roots_and_transport(
            runtime,
            roots,
            zenwave_transport,
            AltSvcCache::new(),
            connect_timeout,
        )
    }

    /// Constructs an HTTP/3 session trusting extra PEM-encoded root certificates
    /// in addition to native system roots (used for loopback integration tests
    /// and private CAs).
    ///
    /// # Errors
    ///
    /// Returns [`Http3Error`] when certificate parsing, QUIC configuration, or
    /// UDP socket binding fails.
    pub fn with_extra_roots_pem(
        runtime: &Handle,
        pem: &[u8],
        connect_timeout: Duration,
    ) -> Result<Self, Http3Error> {
        ensure_rustls_provider();
        let mut roots = load_native_root_store()?;
        let parsed = parse_pem_certificates(pem)?;
        let (added, _) = roots.add_parsable_certificates(parsed);
        if added == 0 {
            return Err(Http3Error::InvalidCertificate(
                "PEM input contained no valid X.509 certificates".to_owned(),
            ));
        }
        Self::from_shared_roots_with_extra_pem(runtime, Arc::new(roots), pem, connect_timeout)
    }

    pub(crate) fn from_shared_roots_with_extra_pem(
        runtime: &Handle,
        roots: Arc<RootCertStore>,
        pem: &[u8],
        connect_timeout: Duration,
    ) -> Result<Self, Http3Error> {
        ensure_rustls_provider();
        let zenwave_transport = zenwave::Transport::builder()
            .proxy(zenwave::Proxy::none())
            .extra_root_certificates_pem(pem)
            .map_err(|error| Http3Error::Zenwave(error.to_string()))?
            .build()
            .map_err(|error| Http3Error::Zenwave(error.to_string()))?;
        Self::from_roots_and_transport(
            runtime,
            roots,
            zenwave_transport,
            AltSvcCache::new(),
            connect_timeout,
        )
    }

    fn from_roots_and_transport(
        runtime: &Handle,
        roots: Arc<RootCertStore>,
        zenwave_transport: zenwave::Transport,
        alt_svc: AltSvcCache,
        connect_timeout: Duration,
    ) -> Result<Self, Http3Error> {
        let quic_client_config = build_quic_client_config(roots)?;
        let (endpoint_v4, endpoint_v6) = bind_quic_client_endpoints(runtime)?;
        let zenwave_backend = zenwave::backend::NativeBackend::new(zenwave_transport.clone());
        Ok(Self {
            runtime: runtime.clone(),
            endpoint_v4,
            endpoint_v6,
            quic_client_config,
            pool: Arc::new(AsyncMutex::new(HashMap::new())),
            alt_svc,
            zenwave_transport,
            zenwave_backend,
            connect_timeout,
            consecutive_timeouts: Arc::new(AtomicUsize::new(0)),
            udp_suppressed_until: Arc::new(Mutex::new(None)),
        })
    }

    /// Returns a handle to the bounded LRU `Alt-Svc` cache.
    pub const fn alt_svc(&self) -> &AltSvcCache {
        &self.alt_svc
    }

    /// Returns the shared `zenwave::Transport` carrying the same root trust store.
    pub const fn zenwave_transport(&self) -> &zenwave::Transport {
        &self.zenwave_transport
    }

    /// Returns the shared `zenwave::backend::NativeBackend` (driven by `compio`).
    pub const fn zenwave_backend(&self) -> &zenwave::backend::NativeBackend {
        &self.zenwave_backend
    }

    /// Creates one typed HTTP/3 data task and its single consuming cancellation handle.
    pub fn data_task(
        &self,
        identifier: NetworkTaskIdentifier,
        request: Request<RequestBody>,
        udp_port_override: Option<u16>,
    ) -> (Http3DataTask<Http3Created>, NetworkTaskCancellation) {
        let cancellation = CancellationToken::new();
        (
            Http3DataTask {
                identifier,
                cancellation: cancellation.clone(),
                state: Http3Created {
                    session: self.clone(),
                    request,
                    udp_port_override,
                },
            },
            NetworkTaskCancellation::new(identifier, cancellation),
        )
    }

    /// Establishes or reuses a pooled HTTP/3 connection to `(host, udp_port)`
    /// using single-flight dial coalescing.
    ///
    /// Concurrent requests to the same origin share one QUIC + TLS 1.3
    /// (`ALPN h3`) + HTTP/3 handshake instead of opening duplicate connections.
    /// Handshake completion happens before any request body is consumed,
    /// enabling clean fallback to HTTP/2 or HTTP/1.1 if UDP/QUIC fails.
    ///
    /// # Errors
    ///
    /// Returns [`Http3Error`] when DNS, QUIC handshake, timeout, or HTTP/3
    /// initialization fails.
    fn is_udp_suppressed(&self) -> bool {
        let Ok(mut guard) = self.udp_suppressed_until.lock() else {
            return false;
        };
        if let Some(until) = *guard {
            if Instant::now() < until {
                return true;
            }
            *guard = None;
            self.consecutive_timeouts.store(0, Ordering::Release);
        }
        false
    }

    fn record_quic_timeout(&self) {
        let count = self.consecutive_timeouts.fetch_add(1, Ordering::AcqRel) + 1;
        if count >= QUIC_CONSECUTIVE_TIMEOUT_SUPPRESS_THRESHOLD
            && let Ok(mut guard) = self.udp_suppressed_until.lock()
        {
            *guard = Some(Instant::now() + DEFAULT_ALT_SVC_FAILURE_COOLDOWN);
        }
    }

    fn record_quic_success(&self) {
        self.consecutive_timeouts.store(0, Ordering::Release);
        if let Ok(mut guard) = self.udp_suppressed_until.lock() {
            *guard = None;
        }
    }

    /// Starts a non-blocking single-flight QUIC warm-up for an `Alt-Svc` origin
    /// so subsequent requests can upgrade to HTTP/3 without waiting on a cold
    /// handshake.
    pub(crate) fn warm_origin(&self, alt_svc_origin: AltSvcOrigin, udp_port: u16) {
        if self.is_udp_suppressed() {
            return;
        }
        let session = self.clone();
        let _warm = self.runtime.spawn(async move {
            let key = AltSvcOrigin::new(alt_svc_origin.host(), udp_port);
            let mut guard = session.pool.lock().await;
            match guard.get(&key) {
                Some(OriginPoolSlot::Connected(existing)) if !existing.is_closed() => {}
                Some(OriginPoolSlot::Connecting(_)) => {}
                _ => {
                    let (tx, rx) = watch::channel(ConnectAttemptState::Pending);
                    guard.insert(key.clone(), OriginPoolSlot::Connecting(rx));
                    let host = alt_svc_origin.host().to_owned();
                    session.spawn_single_flight_dial(key, Some(alt_svc_origin), host, udp_port, tx);
                }
            }
        });
    }

    /// Opportunistically connects for an `Alt-Svc` upgrade with a short
    /// Happy-Eyeballs wait budget so blocked or blackholed UDP never stalls
    /// requests behind a multi-second QUIC timeout.
    pub(crate) async fn try_connect_alt_svc(
        &self,
        alt_svc_origin: &AltSvcOrigin,
        udp_port: u16,
        cancellation: &CancellationToken,
    ) -> Result<Option<h3::client::SendRequest<h3_quinn::OpenStreams, Bytes>>, Http3Error> {
        let key = AltSvcOrigin::new(alt_svc_origin.host(), udp_port);
        let mut waiter = {
            let mut guard = self.pool.lock().await;
            match guard.get(&key) {
                Some(OriginPoolSlot::Connected(existing)) if !existing.is_closed() => {
                    return Ok(Some(existing.sender.clone()));
                }
                Some(OriginPoolSlot::Connecting(rx)) => {
                    if self.is_udp_suppressed() {
                        return Err(Http3Error::ConnectTimeout(Duration::ZERO));
                    }
                    rx.clone()
                }
                _ => {
                    if self.is_udp_suppressed() {
                        return Err(Http3Error::ConnectTimeout(Duration::ZERO));
                    }
                    let (tx, rx) = watch::channel(ConnectAttemptState::Pending);
                    guard.insert(key.clone(), OriginPoolSlot::Connecting(rx.clone()));
                    self.spawn_single_flight_dial(
                        key,
                        Some(alt_svc_origin.clone()),
                        alt_svc_origin.host().to_owned(),
                        udp_port,
                        tx,
                    );
                    rx
                }
            }
        };

        let fast_budget = (self.connect_timeout > ALT_SVC_FAST_UPGRADE_WAIT)
            .then_some(tokio::time::Instant::now() + ALT_SVC_FAST_UPGRADE_WAIT);
        loop {
            match waiter.borrow().clone() {
                ConnectAttemptState::Ready(connection) => {
                    return Ok(Some(connection.sender));
                }
                ConnectAttemptState::Failed(message) => {
                    return Err(Http3Error::CoalescedDialFailed(message));
                }
                ConnectAttemptState::Pending => {}
            }
            if let Some(deadline) = fast_budget {
                tokio::select! {
                    biased;
                    () = cancellation.cancelled() => return Ok(None),
                    () = tokio::time::sleep_until(deadline) => {
                        return Err(Http3Error::ConnectTimeout(ALT_SVC_FAST_UPGRADE_WAIT));
                    }
                    changed = waiter.changed() => {
                        if changed.is_err() {
                            return Err(Http3Error::CoalescedDialFailed(
                                "single-flight QUIC dial task terminated unexpectedly".to_owned(),
                            ));
                        }
                    }
                }
            } else {
                tokio::select! {
                    biased;
                    () = cancellation.cancelled() => return Ok(None),
                    changed = waiter.changed() => {
                        if changed.is_err() {
                            return Err(Http3Error::CoalescedDialFailed(
                                "single-flight QUIC dial task terminated unexpectedly".to_owned(),
                            ));
                        }
                    }
                }
            }
        }
    }

    pub(crate) async fn connect_origin(
        &self,
        host: &str,
        udp_port: u16,
        cancellation: &CancellationToken,
    ) -> Result<Option<h3::client::SendRequest<h3_quinn::OpenStreams, Bytes>>, Http3Error> {
        let key = AltSvcOrigin::new(host, udp_port);
        let mut waiter = {
            let mut guard = self.pool.lock().await;
            match guard.get(&key) {
                Some(OriginPoolSlot::Connected(existing)) if !existing.is_closed() => {
                    return Ok(Some(existing.sender.clone()));
                }
                Some(OriginPoolSlot::Connecting(rx)) => rx.clone(),
                _ => {
                    let (tx, rx) = watch::channel(ConnectAttemptState::Pending);
                    guard.insert(key.clone(), OriginPoolSlot::Connecting(rx.clone()));
                    self.spawn_single_flight_dial(key, None, host.to_owned(), udp_port, tx);
                    rx
                }
            }
        };

        loop {
            match waiter.borrow().clone() {
                ConnectAttemptState::Ready(connection) => {
                    return Ok(Some(connection.sender));
                }
                ConnectAttemptState::Failed(message) => {
                    return Err(Http3Error::CoalescedDialFailed(message));
                }
                ConnectAttemptState::Pending => {}
            }
            tokio::select! {
                biased;
                () = cancellation.cancelled() => return Ok(None),
                changed = waiter.changed() => {
                    if changed.is_err() {
                        return Err(Http3Error::CoalescedDialFailed(
                            "single-flight QUIC dial task terminated unexpectedly".to_owned(),
                        ));
                    }
                }
            }
        }
    }

    fn spawn_single_flight_dial(
        &self,
        key: AltSvcOrigin,
        alt_svc_origin: Option<AltSvcOrigin>,
        host: String,
        udp_port: u16,
        tx: watch::Sender<ConnectAttemptState>,
    ) {
        let session = self.clone();
        let _dial_task = self.runtime.spawn(async move {
            struct DialAbortGuard {
                tx: Option<watch::Sender<ConnectAttemptState>>,
            }
            impl Drop for DialAbortGuard {
                fn drop(&mut self) {
                    if let Some(tx) = self.tx.take() {
                        let _ = tx.send_replace(ConnectAttemptState::Failed(
                            "QUIC dial task aborted before completion".to_owned(),
                        ));
                    }
                }
            }

            let mut guard = DialAbortGuard { tx: Some(tx) };
            let dial_result = tokio::time::timeout(
                session.connect_timeout,
                session.dial_origin(&host, udp_port),
            )
            .await;
            let outcome = match dial_result {
                Ok(Ok(connection)) => {
                    session.record_quic_success();
                    let mut pool = session.pool.lock().await;
                    pool.insert(key, OriginPoolSlot::Connected(connection.clone()));
                    ConnectAttemptState::Ready(connection)
                }
                Ok(Err(error)) => {
                    if let Some(origin) = alt_svc_origin.as_ref() {
                        session.alt_svc.record_failure(origin);
                    }
                    let mut pool = session.pool.lock().await;
                    if matches!(pool.get(&key), Some(OriginPoolSlot::Connecting(_))) {
                        pool.remove(&key);
                    }
                    ConnectAttemptState::Failed(error.to_string())
                }
                Err(_) => {
                    session.record_quic_timeout();
                    if let Some(origin) = alt_svc_origin.as_ref() {
                        session.alt_svc.record_failure(origin);
                    }
                    let mut pool = session.pool.lock().await;
                    if matches!(pool.get(&key), Some(OriginPoolSlot::Connecting(_))) {
                        pool.remove(&key);
                    }
                    ConnectAttemptState::Failed(format!(
                        "QUIC handshake timed out after {:?}",
                        session.connect_timeout
                    ))
                }
            };
            if let Some(tx) = guard.tx.take() {
                let _ = tx.send_replace(outcome);
            }
        });
    }

    /// Evicts a dead or failing pooled connection for `(host, udp_port)`.
    pub(crate) async fn evict_origin(&self, host: &str, udp_port: u16) {
        let key = AltSvcOrigin::new(host, udp_port);
        let mut guard = self.pool.lock().await;
        if matches!(guard.get(&key), Some(OriginPoolSlot::Connected(_))) {
            guard.remove(&key);
        }
    }

    async fn dial_origin(
        &self,
        host: &str,
        udp_port: u16,
    ) -> Result<PooledH3Connection, Http3Error> {
        let addrs: Vec<SocketAddr> = lookup_host((host, udp_port))
            .await
            .map_err(Http3Error::Resolve)?
            .collect();
        if addrs.is_empty() {
            return Err(Http3Error::Resolve(std::io::Error::new(
                std::io::ErrorKind::AddrNotAvailable,
                format!("DNS returned no addresses for {host}:{udp_port}"),
            )));
        }
        self.dial_addrs(host, addrs).await
    }

    async fn dial_addrs(
        &self,
        host: &str,
        addrs: Vec<SocketAddr>,
    ) -> Result<PooledH3Connection, Http3Error> {
        // Race all resolved IPv4/IPv6 addresses concurrently (Happy Eyeballs)
        // so an unreachable or blackholed address family (e.g. ::1 when a
        // server listens only on 127.0.0.1) never blocks the QUIC handshake
        // until the connect timeout expires.
        let mut attempts: JoinSet<Result<quinn::Connection, Http3Error>> = JoinSet::new();
        let mut last_error: Option<Http3Error> = None;

        for addr in addrs {
            let endpoint = if addr.is_ipv6() {
                match &self.endpoint_v6 {
                    Some(ep) => ep.clone(),
                    None => continue,
                }
            } else {
                self.endpoint_v4.clone()
            };
            let client_config = self.quic_client_config.clone();
            let server_name = host.to_owned();
            attempts.spawn(async move {
                let connecting = endpoint
                    .connect_with(client_config, addr, &server_name)
                    .map_err(Http3Error::QuicConnect)?;
                connecting.await.map_err(Http3Error::QuicConnection)
            });
        }

        let mut winning_connection: Option<quinn::Connection> = None;
        while let Some(joined) = attempts.join_next().await {
            match joined {
                Ok(Ok(connection)) => {
                    winning_connection = Some(connection);
                    attempts.abort_all();
                    break;
                }
                Ok(Err(error)) => {
                    last_error = Some(error);
                }
                Err(join_error) => {
                    last_error = Some(Http3Error::Resolve(std::io::Error::other(
                        join_error.to_string(),
                    )));
                }
            }
        }

        let Some(connection) = winning_connection else {
            return Err(last_error.unwrap_or_else(|| {
                Http3Error::Resolve(std::io::Error::new(
                    std::io::ErrorKind::NotConnected,
                    "no reachable QUIC address",
                ))
            }));
        };

        let (mut driver, sender) = h3::client::new(h3_quinn::Connection::new(connection)).await?;
        let closed = Arc::new(AtomicBool::new(false));
        let closed_flag = Arc::clone(&closed);
        let _driver = self.runtime.spawn(async move {
            let reason = futures_util::future::poll_fn(|cx| driver.poll_close(cx)).await;
            closed_flag.store(true, Ordering::Release);
            tracing::debug!(?reason, "HTTP/3 connection driver terminated");
        });
        Ok(PooledH3Connection { sender, closed })
    }

    /// Sends an HTTP/3 request over an already-established `SendRequest` handle,
    /// streaming the request body concurrently and returning headers + a
    /// streaming response body.
    ///
    /// # Errors
    ///
    /// Returns [`Http3Error`] on HTTP/3 stream or upload failure.
    pub(crate) async fn send_on_connection(
        &self,
        mut sender: h3::client::SendRequest<h3_quinn::OpenStreams, Bytes>,
        request: Request<RequestBody>,
        cancellation: &CancellationToken,
    ) -> Result<Option<(NetworkResponseMetadata, Http3ResponseStream)>, Http3Error> {
        let (mut parts, body) = request.into_parts();
        sanitize_http3_request_headers(&mut parts.headers, parts.uri.authority().is_some());
        let origin = AltSvcOrigin::from_uri(&parts.uri);
        let head = Request::from_parts(parts, ());

        let stream = tokio::select! {
            biased;
            () = cancellation.cancelled() => return Ok(None),
            result = sender.send_request(head) => result?,
        };
        let (mut send_stream, mut recv_stream) = stream.split();

        let upload_cancel = cancellation.clone();
        let upload_task = self
            .runtime
            .spawn(async move { pump_request_body(&mut send_stream, body, &upload_cancel).await });

        let response = tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                // Dropping `recv_stream` cancels the underlying QUIC receive
                // stream safely even when `h3-quinn`'s internal `read_chunk_fut`
                // currently owns the `quinn::RecvStream`.
                drop(recv_stream);
                upload_task.abort();
                return Ok(None);
            }
            result = recv_stream.recv_response() => {
                match result {
                    Ok(response) => response,
                    Err(error) => {
                        upload_task.abort();
                        return Err(Http3Error::H3Stream(error));
                    }
                }
            }
        };

        let (resp_parts, ()) = response.into_parts();
        if let Some(origin) = origin.as_ref() {
            self.alt_svc.observe_headers(origin, &resp_parts.headers);
        }
        let expected_content_length = resp_parts
            .headers
            .get(header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<u64>().ok());

        let metadata = NetworkResponseMetadata::new(
            resp_parts.status,
            Version::HTTP_3,
            resp_parts.headers,
            expected_content_length,
        );
        let response_stream = Http3ResponseStream {
            recv_stream: Some(recv_stream),
            phase: Http3ReadPhase::Data,
            upload_task: Some(upload_task),
        };
        Ok(Some((metadata, response_stream)))
    }
}

fn sanitize_http3_request_headers(headers: &mut HeaderMap, has_uri_authority: bool) {
    // RFC 9114 Section 4.2 forbids HTTP/1.1 connection-specific headers on HTTP/3.
    headers.remove(header::CONNECTION);
    headers.remove("keep-alive");
    headers.remove("proxy-connection");
    headers.remove(header::TRANSFER_ENCODING);
    headers.remove(header::UPGRADE);
    if has_uri_authority {
        // `:authority` already carries the request authority; keeping a `Host`
        // header that differs only by default `:443` fails `h3` validation.
        headers.remove(header::HOST);
    }
    let keep_te_trailers = headers
        .get(header::TE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("trailers"));
    if !keep_te_trailers {
        headers.remove(header::TE);
    }
}

async fn pump_request_body(
    send_stream: &mut h3::client::RequestStream<h3_quinn::SendStream<Bytes>, Bytes>,
    mut body: RequestBody,
    cancellation: &CancellationToken,
) -> Result<(), Http3Error> {
    let mut sent_trailers = false;
    loop {
        let next_frame = tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                send_stream.stop_stream(h3::error::Code::H3_REQUEST_CANCELLED);
                return Ok(());
            }
            frame = body.frame() => frame,
        };
        let Some(frame) = next_frame else {
            break;
        };
        let frame = frame.map_err(|error| Http3Error::RequestBody(error.to_string()))?;
        match frame.into_data() {
            Ok(data) if data.is_empty() => {}
            Ok(data) => {
                tokio::select! {
                    biased;
                    () = cancellation.cancelled() => {
                        send_stream.stop_stream(h3::error::Code::H3_REQUEST_CANCELLED);
                        return Ok(());
                    }
                    result = send_stream.send_data(data) => {
                        result.map_err(Http3Error::H3Stream)?;
                    }
                }
            }
            Err(frame) => {
                if let Ok(trailers) = frame.into_trailers() {
                    tokio::select! {
                        biased;
                        () = cancellation.cancelled() => {
                            send_stream.stop_stream(h3::error::Code::H3_REQUEST_CANCELLED);
                            return Ok(());
                        }
                        result = send_stream.send_trailers(trailers) => {
                            result.map_err(Http3Error::H3Stream)?;
                            sent_trailers = true;
                        }
                    }
                }
            }
        }
    }
    if !sent_trailers {
        tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                send_stream.stop_stream(h3::error::Code::H3_REQUEST_CANCELLED);
                return Ok(());
            }
            result = send_stream.finish() => {
                result.map_err(Http3Error::H3Stream)?;
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Http3ReadPhase {
    Data,
    Trailers,
    Done,
}

/// Streaming HTTP/3 response body delivering data chunks and final trailers.
pub(crate) struct Http3ResponseStream {
    recv_stream: Option<h3::client::RequestStream<h3_quinn::RecvStream, Bytes>>,
    phase: Http3ReadPhase,
    upload_task: Option<JoinHandle<Result<(), Http3Error>>>,
}

impl Http3ResponseStream {
    /// Cancels both response receiving and any active upload pump.
    pub(crate) fn cancel(&mut self) {
        // Dropping the stream sends QUIC STOP_SENDING cleanly without tripping
        // `h3-quinn`'s unwrap when a read future was dropped mid-poll.
        let _ = self.recv_stream.take();
        if let Some(task) = self.upload_task.take() {
            task.abort();
        }
        self.phase = Http3ReadPhase::Done;
    }

    /// Reads the next data or trailer frame, returning `Ok(None)` at EOF.
    ///
    /// # Errors
    ///
    /// Returns [`Http3Error`] if the QUIC/HTTP/3 stream fails.
    pub(crate) async fn next_frame(&mut self) -> Result<Option<NetworkResponseFrame>, Http3Error> {
        loop {
            let Some(recv_stream) = self.recv_stream.as_mut() else {
                self.phase = Http3ReadPhase::Done;
                return Ok(None);
            };
            match self.phase {
                Http3ReadPhase::Data => match recv_stream.recv_data().await? {
                    Some(mut chunk) => {
                        let remaining = chunk.remaining();
                        if remaining > 0 {
                            let bytes = chunk.copy_to_bytes(remaining);
                            return Ok(Some(NetworkResponseFrame::Data(bytes)));
                        }
                    }
                    None => {
                        self.phase = Http3ReadPhase::Trailers;
                    }
                },
                Http3ReadPhase::Trailers => {
                    self.phase = Http3ReadPhase::Done;
                    if let Some(trailers) = recv_stream.recv_trailers().await?
                        && !trailers.is_empty()
                    {
                        return Ok(Some(NetworkResponseFrame::Trailers(trailers)));
                    }
                    return Ok(None);
                }
                Http3ReadPhase::Done => return Ok(None),
            }
        }
    }
}

impl Drop for Http3ResponseStream {
    fn drop(&mut self) {
        if let Some(task) = self.upload_task.take() {
            task.abort();
        }
    }
}

mod http3_task_state {
    pub trait Sealed {}
}

/// Legal compile-time state of one standalone HTTP/3 data task.
pub trait Http3TaskState: http3_task_state::Sealed {}

/// HTTP/3 request constructed but not yet started.
pub struct Http3Created {
    session: Http3Session,
    request: Request<RequestBody>,
    udp_port_override: Option<u16>,
}

/// HTTP/3 response headers received and body streaming.
pub struct Http3Receiving {
    response: Box<Http3ReceivingResponse>,
}

struct Http3ReceivingResponse {
    metadata: NetworkResponseMetadata,
    stream: Http3ResponseStream,
    decoding: DecodedFrameState,
}

/// HTTP/3 response stream completed normally.
#[derive(Debug)]
pub struct Http3Completed;

/// Cancellation won the task's terminal-state race.
#[derive(Debug)]
pub struct Http3Cancelled;

/// A transport or protocol failure ended the task.
#[derive(Debug)]
pub struct Http3Failed;

impl http3_task_state::Sealed for Http3Created {}
impl http3_task_state::Sealed for Http3Receiving {}
impl http3_task_state::Sealed for Http3Completed {}
impl http3_task_state::Sealed for Http3Cancelled {}
impl http3_task_state::Sealed for Http3Failed {}
impl Http3TaskState for Http3Created {}
impl Http3TaskState for Http3Receiving {}
impl Http3TaskState for Http3Completed {}
impl Http3TaskState for Http3Cancelled {}
impl Http3TaskState for Http3Failed {}

/// A typed HTTP/3 request task preventing callbacks after terminal state.
pub struct Http3DataTask<State: Http3TaskState> {
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
    state: State,
}

impl<State: Http3TaskState> Debug for Http3DataTask<State> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Http3DataTask")
            .field("identifier", &self.identifier)
            .field("state", &std::any::type_name::<State>())
            .finish_non_exhaustive()
    }
}

impl<State: Http3TaskState> Http3DataTask<State> {
    /// Returns the stable `WebKit` task identifier.
    pub const fn identifier(&self) -> NetworkTaskIdentifier {
        self.identifier
    }
}

/// Result of starting a created HTTP/3 task.
#[derive(Debug)]
pub enum Http3TaskStart {
    /// Response headers arrived and streaming can begin.
    Receiving(Http3DataTask<Http3Receiving>),
    /// Cancellation became terminal before headers arrived.
    Cancelled(Http3DataTask<Http3Cancelled>),
}

/// Result of advancing a receiving HTTP/3 task by one frame.
#[derive(Debug)]
pub enum Http3TaskProgress {
    /// One data or trailer frame arrived.
    Frame(NetworkResponseFrame, Http3DataTask<Http3Receiving>),
    /// Response stream ended cleanly.
    Completed(Http3DataTask<Http3Completed>),
    /// Cancellation became terminal.
    Cancelled(Http3DataTask<Http3Cancelled>),
}

/// Terminal HTTP/3 transport failure paired with failed-state proof.
#[derive(Debug, Error)]
#[error("{error}")]
pub struct Http3TaskFailure {
    error: Http3Error,
    task: Http3DataTask<Http3Failed>,
}

impl Http3TaskFailure {
    /// Returns the underlying HTTP/3 error.
    pub const fn error(&self) -> &Http3Error {
        &self.error
    }

    /// Consumes the failure and returns proof that the task is terminal.
    pub fn into_failed_task(self) -> Http3DataTask<Http3Failed> {
        self.task
    }
}

fn h3_cancelled_start(
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
) -> Http3TaskStart {
    Http3TaskStart::Cancelled(Http3DataTask {
        identifier,
        cancellation,
        state: Http3Cancelled,
    })
}

fn h3_failed(
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
    error: Http3Error,
) -> Http3TaskFailure {
    Http3TaskFailure {
        error,
        task: Http3DataTask {
            identifier,
            cancellation,
            state: Http3Failed,
        },
    }
}

impl Http3DataTask<Http3Created> {
    /// Connects (or reuses a pooled connection) and starts the HTTP/3 request.
    ///
    /// # Errors
    ///
    /// Returns [`Http3TaskFailure`] if connection establishment or response
    /// header reception fails before cancellation.
    pub async fn start(self) -> Result<Http3TaskStart, Http3TaskFailure> {
        let Self {
            identifier,
            cancellation,
            state,
        } = self;
        let Http3Created {
            session,
            mut request,
            udp_port_override,
        } = state;

        if cancellation.is_cancelled() {
            return Ok(h3_cancelled_start(identifier, cancellation));
        }

        apply_default_accept_encoding(request.headers_mut());
        let request_method = request.method().clone();
        let Some(origin) = AltSvcOrigin::from_uri(request.uri()) else {
            return Err(h3_failed(identifier, cancellation, Http3Error::InvalidUri));
        };
        let target_port = udp_port_override.unwrap_or_else(|| origin.port());

        let sender = match session
            .connect_origin(origin.host(), target_port, &cancellation)
            .await
        {
            Ok(Some(sender)) => sender,
            Ok(None) => return Ok(h3_cancelled_start(identifier, cancellation)),
            Err(error) => {
                session.alt_svc.record_failure(&origin);
                return Err(h3_failed(identifier, cancellation, error));
            }
        };

        let (mut metadata, stream) = match session
            .send_on_connection(sender, request, &cancellation)
            .await
        {
            Ok(Some(parts)) => parts,
            Ok(None) => return Ok(h3_cancelled_start(identifier, cancellation)),
            Err(error) => return Err(h3_failed(identifier, cancellation, error)),
        };

        let decoder = match prepare_response_decoder(
            &request_method,
            metadata.status(),
            metadata.headers_mut(),
        ) {
            Ok(decoder) => decoder,
            Err(error) => {
                return Err(h3_failed(
                    identifier,
                    cancellation,
                    Http3Error::ContentEncoding(error),
                ));
            }
        };
        if decoder.is_some() {
            metadata.clear_expected_content_length();
        }
        Ok(Http3TaskStart::Receiving(Http3DataTask {
            identifier,
            cancellation,
            state: Http3Receiving {
                response: Box::new(Http3ReceivingResponse {
                    metadata,
                    stream,
                    decoding: DecodedFrameState::new(decoder),
                }),
            },
        }))
    }
}

impl Http3DataTask<Http3Receiving> {
    /// Returns immutable response metadata captured at header arrival.
    pub const fn metadata(&self) -> &NetworkResponseMetadata {
        &self.state.response.metadata
    }

    /// Consumes the receiving authority and awaits the next frame or terminal state.
    ///
    /// # Errors
    ///
    /// Returns [`Http3TaskFailure`] if reading the HTTP/3 response stream fails.
    pub async fn next(self) -> Result<Http3TaskProgress, Http3TaskFailure> {
        let Self {
            identifier,
            cancellation,
            mut state,
        } = self;

        loop {
            if let Some(step) = state.response.decoding.take_post_eof() {
                return Ok(h3_progress_from_step(identifier, cancellation, state, step));
            }

            let frame = tokio::select! {
                biased;
                () = cancellation.cancelled() => {
                    state.response.stream.cancel();
                    return Ok(Http3TaskProgress::Cancelled(Http3DataTask {
                        identifier,
                        cancellation,
                        state: Http3Cancelled,
                    }));
                }
                frame = state.response.stream.next_frame() => frame,
            };

            let step = match frame {
                Ok(Some(frame)) => state.response.decoding.on_frame(frame),
                Ok(None) => state.response.decoding.on_eof(),
                Err(error) => return Err(h3_failed(identifier, cancellation, error)),
            };
            match step {
                Ok(DecodedStep::NeedMore) => {}
                Ok(step) => {
                    return Ok(h3_progress_from_step(identifier, cancellation, state, step));
                }
                Err(error) => {
                    return Err(h3_failed(
                        identifier,
                        cancellation,
                        Http3Error::ContentEncoding(error),
                    ));
                }
            }
        }
    }
}

fn h3_progress_from_step(
    identifier: NetworkTaskIdentifier,
    cancellation: CancellationToken,
    state: Http3Receiving,
    step: DecodedStep,
) -> Http3TaskProgress {
    match step {
        DecodedStep::Emit(frame) => Http3TaskProgress::Frame(
            frame,
            Http3DataTask {
                identifier,
                cancellation,
                state,
            },
        ),
        DecodedStep::Completed | DecodedStep::NeedMore => {
            Http3TaskProgress::Completed(Http3DataTask {
                identifier,
                cancellation,
                state: Http3Completed,
            })
        }
    }
}

pub(crate) fn load_native_root_store() -> Result<RootCertStore, Http3Error> {
    let loaded = rustls_native_certs::load_native_certs();
    let mut roots = RootCertStore::empty();
    let (_, ignored) = roots.add_parsable_certificates(loaded.certs);
    if roots.is_empty() {
        return Err(Http3Error::NativeTrust {
            errors: loaded.errors,
        });
    }
    tracing::debug!(ignored, "loaded native trust roots for HTTP/3 transport");
    Ok(roots)
}

fn build_quic_client_config(roots: Arc<RootCertStore>) -> Result<quinn::ClientConfig, Http3Error> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut tls = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|error| Http3Error::QuicConfig(error.to_string()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    tls.alpn_protocols = vec![b"h3".to_vec()];
    let quic_tls = quinn::crypto::rustls::QuicClientConfig::try_from(tls)
        .map_err(|error| Http3Error::QuicConfig(error.to_string()))?;

    let mut transport = quinn::TransportConfig::default();
    let idle_timeout = quinn::IdleTimeout::try_from(QUIC_MAX_IDLE_TIMEOUT)
        .map_err(|error| Http3Error::QuicConfig(error.to_string()))?;
    transport
        .max_idle_timeout(Some(idle_timeout))
        .keep_alive_interval(Some(QUIC_KEEP_ALIVE_INTERVAL))
        .stream_receive_window(QUIC_STREAM_RECEIVE_WINDOW)
        .datagram_receive_buffer_size(Some(64 * 1024))
        // Disable UDP GSO segmentation offload so Linux virtual NICs that
        // reject UDP_SEGMENT with EIO do not drop QUIC packets mid-handshake.
        .enable_segmentation_offload(false);

    let mut config = quinn::ClientConfig::new(Arc::new(quic_tls));
    config.transport_config(Arc::new(transport));
    Ok(config)
}

fn bind_quic_client_endpoints(
    runtime: &Handle,
) -> Result<(quinn::Endpoint, Option<quinn::Endpoint>), Http3Error> {
    let _enter = runtime.enter();
    let bind_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0);
    let endpoint_v4 = quinn::Endpoint::client(bind_v4).map_err(Http3Error::BindEndpoint)?;
    let bind_v6 = SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0);
    let endpoint_v6 = quinn::Endpoint::client(bind_v6).ok();
    Ok((endpoint_v4, endpoint_v6))
}

pub(crate) fn parse_pem_certificates(
    pem: &[u8],
) -> Result<Vec<rustls::pki_types::CertificateDer<'static>>, Http3Error> {
    use rustls::pki_types::pem::PemObject;
    let mut certs = Vec::new();
    for item in rustls::pki_types::CertificateDer::pem_slice_iter(pem) {
        let cert = item.map_err(|error| Http3Error::InvalidCertificate(error.to_string()))?;
        certs.push(cert);
    }
    Ok(certs)
}

#[cfg(test)]
mod tests {
    use std::{
        convert::Infallible,
        net::{IpAddr, Ipv4Addr, SocketAddr},
        num::{NonZeroU64, NonZeroUsize},
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::{Duration, Instant},
    };

    use bytes::{Buf, Bytes};
    use http_body_util::Full;
    use hyper::{
        HeaderMap, Method, Request, Response, StatusCode, Version, header, service::service_fn,
    };
    use hyper_util::{
        rt::{TokioExecutor, TokioIo},
        server::conn::auto,
    };
    use rcgen::{
        BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair,
    };
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
    use tokio::net::TcpListener;
    use tokio_rustls::TlsAcceptor;

    use super::{
        AltSvcCache, AltSvcDirective, AltSvcOrigin, AltSvcParseError, Http3Session,
        Http3TaskProgress, Http3TaskStart, ensure_rustls_provider, parse_alt_svc,
    };
    use crate::{
        NetworkResponseFrame, NetworkSessionHyper, NetworkTaskIdentifier, NetworkTaskProgress,
        NetworkTaskStart, NetworkUploadElement, empty_request_body, hsts::HstsRequestPolicy,
        upload_request_body,
    };

    struct LoopbackPki {
        ca_pem: Vec<u8>,
        leaf_der: CertificateDer<'static>,
        key_der: PrivateKeyDer<'static>,
    }

    impl LoopbackPki {
        fn generate() -> Self {
            ensure_rustls_provider();
            let ca_key = KeyPair::generate().expect("generate test CA key");
            let mut ca_params = CertificateParams::default();
            ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
            ca_params
                .distinguished_name
                .push(DnType::CommonName, "Monel Loopback Test CA");
            let ca_cert = ca_params.self_signed(&ca_key).expect("self-sign test CA");
            let issuer = Issuer::new(ca_params, ca_key);

            let leaf_key = KeyPair::generate().expect("generate leaf key");
            let mut leaf_params =
                CertificateParams::new(vec!["localhost".to_owned(), "127.0.0.1".to_owned()])
                    .expect("leaf cert params");
            leaf_params
                .distinguished_name
                .push(DnType::CommonName, "localhost");
            leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
            let leaf_cert = leaf_params
                .signed_by(&leaf_key, &issuer)
                .expect("sign leaf certificate");

            Self {
                ca_pem: ca_cert.pem().into_bytes(),
                leaf_der: leaf_cert.der().clone(),
                key_der: PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf_key.serialize_der())),
            }
        }
    }

    struct LoopbackH3Server {
        endpoint: quinn::Endpoint,
        port: u16,
        accepted_connections: Arc<AtomicUsize>,
    }

    impl LoopbackH3Server {
        fn start(pki: &LoopbackPki) -> Self {
            let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
            let mut tls = rustls::ServerConfig::builder_with_provider(provider)
                .with_protocol_versions(&[&rustls::version::TLS13])
                .expect("TLS 1.3")
                .with_no_client_auth()
                .with_single_cert(vec![pki.leaf_der.clone()], pki.key_der.clone_key())
                .expect("server cert");
            tls.alpn_protocols = vec![b"h3".to_vec()];
            let quic_tls =
                quinn::crypto::rustls::QuicServerConfig::try_from(tls).expect("QUIC server TLS");
            let server_config = quinn::ServerConfig::with_crypto(Arc::new(quic_tls));
            let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
            let endpoint =
                quinn::Endpoint::server(server_config, bind_addr).expect("bind H3 server endpoint");
            let port = endpoint.local_addr().expect("H3 server local addr").port();
            let accepted_connections = Arc::new(AtomicUsize::new(0));

            let accept_ep = endpoint.clone();
            let counter = Arc::clone(&accepted_connections);
            let _task = tokio::spawn(async move {
                while let Some(incoming) = accept_ep.accept().await {
                    counter.fetch_add(1, Ordering::SeqCst);
                    let _conn_task = tokio::spawn(async move {
                        let Ok(connection) = incoming.await else {
                            return;
                        };
                        let Ok(mut h3_conn) = h3::server::Connection::<_, Bytes>::new(
                            h3_quinn::Connection::new(connection),
                        )
                        .await
                        else {
                            return;
                        };
                        while let Ok(Some(resolver)) = h3_conn.accept().await {
                            let _req_task = tokio::spawn(async move {
                                let Ok((request, mut stream)) = resolver.resolve_request().await
                                else {
                                    return;
                                };
                                serve_h3_request(&request, &mut stream).await;
                            });
                        }
                    });
                }
            });

            Self {
                endpoint,
                port,
                accepted_connections,
            }
        }
    }

    impl Drop for LoopbackH3Server {
        fn drop(&mut self) {
            self.endpoint.close(0_u32.into(), b"test shutdown");
        }
    }

    async fn serve_h3_request(
        request: &Request<()>,
        stream: &mut h3::server::RequestStream<h3_quinn::BidiStream<Bytes>, Bytes>,
    ) {
        match (request.method(), request.uri().path()) {
            (&Method::GET, "/hello") => {
                let response = Response::builder()
                    .status(StatusCode::OK)
                    .header("x-proto", "h3")
                    .body(())
                    .expect("H3 GET response");
                if stream.send_response(response).await.is_err() {
                    return;
                }
                let _ = stream.send_data(Bytes::from_static(b"hello-")).await;
                let _ = stream.send_data(Bytes::from_static(b"http3")).await;
                let _ = stream.finish().await;
            }
            (&Method::POST, "/upload-trailers") => {
                let mut uploaded = Vec::new();
                while let Ok(Some(mut chunk)) = stream.recv_data().await {
                    let len = chunk.remaining();
                    uploaded.extend_from_slice(&chunk.copy_to_bytes(len));
                }
                let response = Response::builder()
                    .status(StatusCode::OK)
                    .header("x-uploaded-bytes", uploaded.len().to_string())
                    .body(())
                    .expect("H3 POST response");
                if stream.send_response(response).await.is_err() {
                    return;
                }
                if !uploaded.is_empty() {
                    let _ = stream.send_data(Bytes::from(uploaded)).await;
                }
                let mut trailers = HeaderMap::new();
                trailers.insert("x-trailer-status", "verified".parse().expect("trailer"));
                let _ = stream.send_trailers(trailers).await;
                let _ = stream.finish().await;
            }
            (&Method::GET, "/slow-stream") => {
                let response = Response::builder()
                    .status(StatusCode::OK)
                    .body(())
                    .expect("H3 slow response");
                if stream.send_response(response).await.is_err() {
                    return;
                }
                let _ = stream.send_data(Bytes::from_static(b"first-chunk")).await;
                tokio::time::sleep(Duration::from_secs(5)).await;
                let _ = stream.send_data(Bytes::from_static(b"late-chunk")).await;
                let _ = stream.finish().await;
            }
            (&Method::GET, "/gzip-html") => {
                use std::io::Write as _;
                let mut encoder =
                    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
                encoder
                    .write_all(b"<html><body>compressed-over-h3</body></html>")
                    .expect("gzip write");
                let compressed = encoder.finish().expect("gzip finish");
                let response = Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
                    .header(header::CONTENT_ENCODING, "gzip")
                    .header(header::CONTENT_LENGTH, compressed.len().to_string())
                    .body(())
                    .expect("H3 gzip response");
                if stream.send_response(response).await.is_err() {
                    return;
                }
                let _ = stream.send_data(Bytes::from(compressed)).await;
                let _ = stream.finish().await;
            }
            _ => {
                let response = Response::builder()
                    .status(StatusCode::NOT_FOUND)
                    .body(())
                    .expect("H3 404 response");
                let _ = stream.send_response(response).await;
                let _ = stream.finish().await;
            }
        }
    }

    async fn spawn_https_h2_server(pki: &LoopbackPki, alt_svc_header: String) -> u16 {
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let mut tls = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .expect("TLS versions")
            .with_no_client_auth()
            .with_single_cert(vec![pki.leaf_der.clone()], pki.key_der.clone_key())
            .expect("HTTPS server cert");
        tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        let acceptor = TlsAcceptor::from(Arc::new(tls));

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("bind HTTPS listener");
        let port = listener.local_addr().expect("HTTPS local addr").port();
        let alt_svc_value = Arc::new(alt_svc_header);

        let _task = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let acceptor = acceptor.clone();
                let alt_svc = Arc::clone(&alt_svc_value);
                let _conn = tokio::spawn(async move {
                    let Ok(tls_stream) = acceptor.accept(stream).await else {
                        return;
                    };
                    let service = service_fn(move |_req| {
                        let alt_svc = Arc::clone(&alt_svc);
                        async move {
                            let response = Response::builder()
                                .status(StatusCode::OK)
                                .header(header::ALT_SVC, alt_svc.as_str())
                                .header("x-served-by", "h2-tcp")
                                .body(Full::new(Bytes::from_static(b"from-h2")))
                                .expect("H2 response");
                            Ok::<_, Infallible>(response)
                        }
                    });
                    let _ = auto::Builder::new(TokioExecutor::new())
                        .serve_connection(TokioIo::new(tls_stream), service)
                        .await;
                });
            }
        });
        port
    }

    #[test]
    fn alt_svc_parser_handles_h3_draft_clear_and_errors() {
        let parsed = parse_alt_svc(r#"h3=":443"; ma=86400, h3-29=":8443"; ma=3600; persist=1"#)
            .expect("parse Alt-Svc");
        let AltSvcDirective::Alternatives(entries) = parsed else {
            panic!("expected alternatives");
        };
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].protocol, "h3");
        assert_eq!(entries[0].host, None);
        assert_eq!(entries[0].port, 443);
        assert_eq!(entries[0].max_age, Duration::from_hours(24));
        assert_eq!(entries[1].protocol, "h3-29");
        assert_eq!(entries[1].port, 8443);
        assert_eq!(entries[1].max_age, Duration::from_secs(3600));

        assert_eq!(
            parse_alt_svc("clear").expect("clear"),
            AltSvcDirective::Clear
        );
        assert_eq!(
            parse_alt_svc("CLEAR").expect("case-insensitive clear"),
            AltSvcDirective::Clear
        );

        let ipv6 = parse_alt_svc(r#"h3="[::1]:4433"; ma=120"#).expect("IPv6 authority");
        let AltSvcDirective::Alternatives(entries) = ipv6 else {
            panic!("expected IPv6 alternative");
        };
        assert_eq!(entries[0].host.as_deref(), Some("::1"));
        assert_eq!(entries[0].port, 4433);

        assert_eq!(
            parse_alt_svc(r#"h3=":443"; ma=abc"#).expect_err("invalid ma"),
            AltSvcParseError::InvalidMaxAge
        );
        assert_eq!(
            parse_alt_svc("not-a-valid-header").expect_err("malformed"),
            AltSvcParseError::MalformedAlternative
        );
    }

    #[test]
    fn alt_svc_cache_enforces_lru_expiry_clear_and_negative_cooldown() {
        let now = Instant::now();
        let cache = AltSvcCache::with_capacity_and_cooldown(
            NonZeroUsize::new(2).expect("capacity"),
            Duration::from_secs(30),
        );
        let origin_a = AltSvcOrigin::new("alpha.example", 443);
        let origin_b = AltSvcOrigin::new("beta.example", 443);
        let origin_c = AltSvcOrigin::new("gamma.example", 443);

        let mut headers = HeaderMap::new();
        headers.insert(
            header::ALT_SVC,
            r#"h3=":8443"; ma=10"#.parse().expect("header"),
        );

        cache.observe_headers_at(&origin_a, &headers, now);
        cache.observe_headers_at(&origin_b, &headers, now);
        assert_eq!(cache.len(), 2);
        assert_eq!(
            cache.lookup_at(&origin_a, now).expect("origin a").port,
            8443
        );
        // Inserting origin C evicts LRU origin B because origin A was just accessed.
        cache.observe_headers_at(&origin_c, &headers, now);
        assert_eq!(cache.len(), 2);
        assert!(cache.lookup_at(&origin_b, now).is_none());
        assert!(cache.lookup_at(&origin_a, now).is_some());

        // Expiry evicts origin A once max-age passes.
        assert!(
            cache
                .lookup_at(&origin_a, now + Duration::from_secs(11))
                .is_none()
        );

        // Negative cooldown suppresses lookup even if Alt-Svc is re-observed during cooldown.
        cache.record_failure_at(&origin_c, now);
        assert!(
            cache
                .lookup_at(&origin_c, now + Duration::from_secs(5))
                .is_none()
        );
        let mut long_headers = HeaderMap::new();
        long_headers.insert(
            header::ALT_SVC,
            r#"h3=":9443"; ma=120"#.parse().expect("header"),
        );
        cache.observe_headers_at(&origin_c, &long_headers, now + Duration::from_secs(5));
        assert!(
            cache
                .lookup_at(&origin_c, now + Duration::from_secs(10))
                .is_none()
        );
        assert_eq!(
            cache
                .lookup_at(&origin_c, now + Duration::from_secs(31))
                .expect("recovered after cooldown")
                .port,
            9443
        );

        // `clear` removes the cached entry.
        let mut clear_headers = HeaderMap::new();
        clear_headers.insert(header::ALT_SVC, "clear".parse().expect("clear"));
        cache.observe_headers_at(&origin_c, &clear_headers, now + Duration::from_secs(32));
        assert!(
            cache
                .lookup_at(&origin_c, now + Duration::from_secs(33))
                .is_none()
        );
    }

    async fn collect_h3_response(
        mut task: super::Http3DataTask<super::Http3Receiving>,
        expected_id: NetworkTaskIdentifier,
    ) -> (Vec<u8>, Option<HeaderMap>) {
        let mut body = Vec::new();
        let mut trailers_seen = None;
        loop {
            match task.next().await.expect("H3 frame") {
                Http3TaskProgress::Frame(NetworkResponseFrame::Data(chunk), next_task) => {
                    body.extend_from_slice(&chunk);
                    task = next_task;
                }
                Http3TaskProgress::Frame(NetworkResponseFrame::Trailers(trailers), next_task) => {
                    trailers_seen = Some(trailers);
                    task = next_task;
                }
                Http3TaskProgress::Completed(done) => {
                    assert_eq!(done.identifier(), expected_id);
                    return (body, trailers_seen);
                }
                Http3TaskProgress::Cancelled(_) => panic!("H3 task cancelled unexpectedly"),
            }
        }
    }

    async fn collect_network_response(
        mut task: crate::NetworkDataTaskHyper<crate::Receiving>,
    ) -> Vec<u8> {
        let mut body = Vec::new();
        loop {
            match task.next().await.expect("network frame") {
                NetworkTaskProgress::Frame(NetworkResponseFrame::Data(chunk), next_task) => {
                    body.extend_from_slice(&chunk);
                    task = next_task;
                }
                NetworkTaskProgress::Frame(NetworkResponseFrame::Trailers(_), next_task) => {
                    task = next_task;
                }
                NetworkTaskProgress::Completed(_) => return body,
                NetworkTaskProgress::Cancelled(_) => panic!("unexpected cancel"),
            }
        }
    }

    #[tokio::test]
    async fn http3_get_post_trailers_connection_reuse_and_cancellation() {
        let pki = LoopbackPki::generate();
        let server = LoopbackH3Server::start(&pki);
        let session = Http3Session::with_extra_roots_pem(
            &tokio::runtime::Handle::current(),
            &pki.ca_pem,
            Duration::from_secs(3),
        )
        .expect("Http3Session");

        // 1. Streaming GET over HTTP/3.
        let id1 = NetworkTaskIdentifier::new(NonZeroU64::new(101).expect("id"));
        let req1 = Request::get(format!("https://localhost:{}/hello", server.port))
            .body(empty_request_body())
            .expect("GET request");
        let (task, _cancel) = session.data_task(id1, req1, None);
        let Http3TaskStart::Receiving(task) = task.start().await.expect("H3 GET start") else {
            panic!("GET was unexpectedly cancelled");
        };
        assert_eq!(task.metadata().status(), StatusCode::OK);
        assert_eq!(task.metadata().version(), Version::HTTP_3);
        let (body, _) = collect_h3_response(task, id1).await;
        assert_eq!(body, b"hello-http3");

        // 2. Streaming POST upload + response trailers reusing the pooled QUIC connection.
        let (upload_tx, upload_rx) = tokio::sync::mpsc::channel(2);
        let producer = tokio::spawn(async move {
            upload_tx
                .send(Bytes::from_static(b"chunk-one-"))
                .await
                .expect("send chunk 1");
            upload_tx
                .send(Bytes::from_static(b"chunk-two"))
                .await
                .expect("send chunk 2");
        });
        let id2 = NetworkTaskIdentifier::new(NonZeroU64::new(102).expect("id"));
        let req2 = Request::post(format!("https://localhost:{}/upload-trailers", server.port))
            .body(upload_request_body(vec![
                NetworkUploadElement::Data(Bytes::from_static(b"prefix-")),
                NetworkUploadElement::Pending(upload_rx),
            ]))
            .expect("POST request");
        let (task, _cancel) = session.data_task(id2, req2, None);
        let Http3TaskStart::Receiving(task) = task.start().await.expect("H3 POST start") else {
            panic!("POST was unexpectedly cancelled");
        };
        producer.await.expect("upload producer");
        assert_eq!(task.metadata().status(), StatusCode::OK);
        assert_eq!(task.metadata().version(), Version::HTTP_3);

        let (echoed, trailers_seen) = collect_h3_response(task, id2).await;
        assert_eq!(echoed, b"prefix-chunk-one-chunk-two");
        let trailers = trailers_seen.expect("response trailers");
        assert_eq!(
            trailers
                .get("x-trailer-status")
                .and_then(|value| value.to_str().ok()),
            Some("verified")
        );
        assert_eq!(
            server.accepted_connections.load(Ordering::SeqCst),
            1,
            "second HTTP/3 request must reuse the pooled QUIC connection"
        );

        // 3. Cancellation mid-stream produces a terminal Cancelled state immediately.
        let id3 = NetworkTaskIdentifier::new(NonZeroU64::new(103).expect("id"));
        let req3 = Request::get(format!("https://localhost:{}/slow-stream", server.port))
            .body(empty_request_body())
            .expect("slow GET request");
        let (task, cancel) = session.data_task(id3, req3, None);
        let Http3TaskStart::Receiving(task) = task.start().await.expect("slow start") else {
            panic!("slow GET cancelled before headers");
        };
        let Http3TaskProgress::Frame(NetworkResponseFrame::Data(first), task) =
            task.next().await.expect("first slow chunk")
        else {
            panic!("expected first data chunk");
        };
        assert_eq!(first, "first-chunk");
        cancel.cancel();
        let Http3TaskProgress::Cancelled(done) =
            tokio::time::timeout(Duration::from_secs(1), task.next())
                .await
                .expect("cancel did not stall")
                .expect("cancelled progress")
        else {
            panic!("expected terminal Cancelled state");
        };
        assert_eq!(done.identifier(), id3);
    }

    #[tokio::test]
    async fn network_session_discovers_alt_svc_upgrades_to_h3_and_falls_back_to_h2_on_dead_udp() {
        let pki = LoopbackPki::generate();
        let h3_server = LoopbackH3Server::start(&pki);
        let h2_upgrade_port =
            spawn_https_h2_server(&pki, format!(r#"h3=":{}"; ma=3600"#, h3_server.port)).await;

        let session = NetworkSessionHyper::with_extra_roots_pem(
            &tokio::runtime::Handle::current(),
            None,
            &pki.ca_pem,
            Duration::from_millis(250),
        )
        .expect("NetworkSessionHyper with test CA");

        // Request 1 hits HTTPS/HTTP2 and records Alt-Svc -> h3_server.port.
        let id1 = NetworkTaskIdentifier::new(NonZeroU64::new(201).expect("id"));
        let req1 = Request::get(format!("https://localhost:{h2_upgrade_port}/hello"))
            .body(empty_request_body())
            .expect("request 1");
        let (task, _cancel) = session.data_task(id1, req1, HstsRequestPolicy::new(false, false));
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("H2 discovery") else {
            panic!("expected receiving task");
        };
        assert_eq!(task.metadata().version(), Version::HTTP_2);
        assert_eq!(collect_network_response(task).await, b"from-h2");
        let origin = AltSvcOrigin::new("localhost", h2_upgrade_port);
        assert_eq!(
            session
                .alt_svc()
                .lookup(&origin)
                .expect("Alt-Svc cached")
                .port,
            h3_server.port
        );

        // Request 2 to the same origin upgrades automatically to HTTP/3.
        let id2 = NetworkTaskIdentifier::new(NonZeroU64::new(202).expect("id"));
        let req2 = Request::get(format!("https://localhost:{h2_upgrade_port}/hello"))
            .body(empty_request_body())
            .expect("request 2");
        let (task, _cancel) = session.data_task(id2, req2, HstsRequestPolicy::new(false, false));
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("H3 upgraded") else {
            panic!("expected receiving task");
        };
        assert_eq!(task.metadata().version(), Version::HTTP_3);
        assert_eq!(collect_network_response(task).await, b"hello-http3");

        // Fallback test: bind a silent UDP socket and advertise it via Alt-Svc.
        let blackhole_udp =
            std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).expect("bind blackhole UDP port");
        let dead_udp_port = blackhole_udp
            .local_addr()
            .expect("blackhole local addr")
            .port();
        let h2_fallback_port =
            spawn_https_h2_server(&pki, format!(r#"h3=":{dead_udp_port}"; ma=3600"#)).await;

        let id3 = NetworkTaskIdentifier::new(NonZeroU64::new(203).expect("id"));
        let req3 = Request::get(format!("https://localhost:{h2_fallback_port}/fallback"))
            .body(empty_request_body())
            .expect("request 3");
        let (task, _cancel) = session.data_task(id3, req3, HstsRequestPolicy::new(false, false));
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("H2 seed") else {
            panic!("expected receiving task");
        };
        assert_eq!(task.metadata().version(), Version::HTTP_2);
        drop(task);

        let dead_origin = AltSvcOrigin::new("localhost", h2_fallback_port);
        assert_eq!(
            session
                .alt_svc()
                .lookup(&dead_origin)
                .expect("dead Alt-Svc cached")
                .port,
            dead_udp_port
        );

        // Second request attempts QUIC, times out quickly, enters negative cooldown,
        // and falls back seamlessly to HTTP/2.
        let id4 = NetworkTaskIdentifier::new(NonZeroU64::new(204).expect("id"));
        let req4 = Request::get(format!("https://localhost:{h2_fallback_port}/fallback"))
            .body(empty_request_body())
            .expect("request 4");
        let (task, _cancel) = session.data_task(id4, req4, HstsRequestPolicy::new(false, false));
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("fallback to HTTP/2")
        else {
            panic!("expected receiving task after fallback");
        };
        assert_eq!(task.metadata().version(), Version::HTTP_2);
        assert!(
            session.alt_svc().lookup(&dead_origin).is_none(),
            "failed QUIC origin must enter negative cooldown"
        );
        assert_eq!(collect_network_response(task).await, b"from-h2");
        drop(blackhole_udp);
    }

    #[tokio::test]
    async fn http3_dial_addrs_races_past_unreachable_first_address() {
        let pki = LoopbackPki::generate();
        let server = LoopbackH3Server::start(&pki);
        let blackhole =
            std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).expect("bind blackhole UDP");
        let blackhole_addr = blackhole.local_addr().expect("blackhole addr");
        let live_addr = SocketAddr::from((Ipv4Addr::LOCALHOST, server.port));

        let session = Http3Session::with_extra_roots_pem(
            &tokio::runtime::Handle::current(),
            &pki.ca_pem,
            Duration::from_millis(500),
        )
        .expect("Http3Session");

        let connected = tokio::time::timeout(
            Duration::from_secs(1),
            session.dial_addrs("localhost", vec![blackhole_addr, live_addr]),
        )
        .await
        .expect("Happy Eyeballs dial did not stall behind blackhole")
        .expect("live address won QUIC race");
        assert!(!connected.is_closed());
        drop(blackhole);
    }

    #[tokio::test]
    async fn sixty_concurrent_subresources_coalesce_onto_one_http3_connection() {
        let pki = LoopbackPki::generate();
        let h3_server = LoopbackH3Server::start(&pki);
        let h2_port =
            spawn_https_h2_server(&pki, format!(r#"h3=":{}"; ma=3600"#, h3_server.port)).await;

        let session = NetworkSessionHyper::with_extra_roots_pem(
            &tokio::runtime::Handle::current(),
            None,
            &pki.ca_pem,
            Duration::from_secs(3),
        )
        .expect("NetworkSessionHyper with test CA");

        // Seed Alt-Svc via initial HTTPS/HTTP2 HTML document request.
        let seed_id = NetworkTaskIdentifier::new(NonZeroU64::new(300).expect("id"));
        let seed_req = Request::get(format!("https://localhost:{h2_port}/doc"))
            .body(empty_request_body())
            .expect("seed request");
        let (seed_task, _cancel) =
            session.data_task(seed_id, seed_req, HstsRequestPolicy::new(false, false));
        let NetworkTaskStart::Receiving(seed_task) = seed_task.start().await.expect("H2 seed")
        else {
            panic!("seed task did not enter receiving");
        };
        assert_eq!(seed_task.metadata().version(), Version::HTTP_2);
        assert_eq!(collect_network_response(seed_task).await, b"from-h2");

        // Launch 60 concurrent same-origin subresource requests (including gzipped
        // responses and explicit HTTP/1.1 Connection/Host headers that H3 must sanitize).
        let mut join_set = tokio::task::JoinSet::new();
        for index in 0_u64..60 {
            let session = session.clone();
            let path = if index % 2 == 0 {
                "/hello"
            } else {
                "/gzip-html"
            };
            let url = format!("https://localhost:{h2_port}{path}");
            join_set.spawn(async move {
                let id = NetworkTaskIdentifier::new(NonZeroU64::new(400 + index).expect("id"));
                let mut req = Request::get(url)
                    .header(header::HOST, "localhost")
                    .header(header::CONNECTION, "keep-alive")
                    .body(empty_request_body())
                    .expect("subresource request");
                // Ensure default Accept-Encoding is injected by start().
                assert!(!req.headers().contains_key(header::ACCEPT_ENCODING));
                let _ = req.headers_mut();
                let (task, _cancel) =
                    session.data_task(id, req, HstsRequestPolicy::new(false, false));
                let NetworkTaskStart::Receiving(task) = task.start().await.expect("subresource h3")
                else {
                    panic!("subresource did not receive");
                };
                assert_eq!(task.metadata().version(), Version::HTTP_3);
                if index % 2 == 1 {
                    assert!(
                        !task
                            .metadata()
                            .headers()
                            .contains_key(header::CONTENT_ENCODING)
                    );
                    assert!(
                        !task
                            .metadata()
                            .headers()
                            .contains_key(header::CONTENT_LENGTH)
                    );
                    assert_eq!(task.metadata().expected_content_length(), None);
                }
                let body = collect_network_response(task).await;
                if index % 2 == 0 {
                    assert_eq!(body, b"hello-http3");
                } else {
                    assert_eq!(body, b"<html><body>compressed-over-h3</body></html>");
                }
            });
        }

        let mut completed = 0_usize;
        while let Some(joined) = tokio::time::timeout(Duration::from_secs(10), join_set.join_next())
            .await
            .expect("60 concurrent HTTP/3 requests must not stall")
        {
            joined.expect("subresource task panicked");
            completed += 1;
        }
        assert_eq!(completed, 60);
        assert_eq!(
            h3_server.accepted_connections.load(Ordering::SeqCst),
            1,
            "60 concurrent same-origin requests must coalesce onto a single QUIC/HTTP3 connection"
        );
    }

    #[tokio::test]
    async fn blocked_udp_origins_fall_back_fast_without_multi_second_quic_stalls() {
        let pki = LoopbackPki::generate();
        let blackhole_udp =
            std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).expect("bind blackhole UDP port");
        let dead_udp_port = blackhole_udp
            .local_addr()
            .expect("blackhole local addr")
            .port();
        let h2_port =
            spawn_https_h2_server(&pki, format!(r#"h3=":{dead_udp_port}"; ma=3600"#)).await;

        // Even with a long 2-second QUIC timeout, opportunistic Alt-Svc
        // upgrades must respect ALT_SVC_FAST_UPGRADE_WAIT (250ms) and fall back
        // to the warm HTTP/2 connection instead of stalling for 2 seconds.
        let session = NetworkSessionHyper::with_extra_roots_pem(
            &tokio::runtime::Handle::current(),
            None,
            &pki.ca_pem,
            Duration::from_secs(2),
        )
        .expect("NetworkSessionHyper with test CA");

        // Request 1 seeds Alt-Svc and starts background QUIC warm-up.
        let id1 = NetworkTaskIdentifier::new(NonZeroU64::new(501).expect("id"));
        let req1 = Request::get(format!("https://localhost:{h2_port}/seed"))
            .body(empty_request_body())
            .expect("seed request");
        let (task, _cancel) = session.data_task(id1, req1, HstsRequestPolicy::new(false, false));
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("H2 seed") else {
            panic!("seed request did not receive");
        };
        assert_eq!(task.metadata().version(), Version::HTTP_2);
        assert_eq!(collect_network_response(task).await, b"from-h2");

        // Request 2 must fall back to HTTP/2 well before the 2-second QUIC timeout.
        let started = Instant::now();
        let id2 = NetworkTaskIdentifier::new(NonZeroU64::new(502).expect("id"));
        let req2 = Request::get(format!("https://localhost:{h2_port}/fast-fallback"))
            .body(empty_request_body())
            .expect("fallback request");
        let (task, _cancel) = session.data_task(id2, req2, HstsRequestPolicy::new(false, false));
        let NetworkTaskStart::Receiving(task) = task.start().await.expect("fast H2 fallback")
        else {
            panic!("fallback request did not receive");
        };
        let elapsed = started.elapsed();
        assert_eq!(task.metadata().version(), Version::HTTP_2);
        assert_eq!(collect_network_response(task).await, b"from-h2");
        assert!(
            elapsed < Duration::from_millis(900),
            "dead-UDP Alt-Svc fallback stalled for {elapsed:?} instead of respecting fast budget"
        );
        drop(blackhole_udp);
    }
}
