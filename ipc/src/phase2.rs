//! Phase 2 typed, bounded, versioned IPC protocol for:
//! - Persistent origin-scoped `IndexedDB` and `localStorage`
//! - `ServiceWorker` registration, lifecycle, messaging, and fetch interception
//!   (all network egress remains brokered through Process-1 Zenwave)
//! - `WebGL` / `WebGPU` (`Gpu3d`) bounded command submission and frame presentation
//!   with zero raw pointers or OS handles
//! - `WebRTC` peer signaling, ICE candidate validation, and `DataChannel` transport
//!   while keeping Process 2 under `heel::DenyAll` network isolation
//! - Stateful protocol tracking (`Phase2SessionTracker`) and crash revocation

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::net::Ipv6Addr;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    MAX_ERROR_BYTES, MAX_HEADER_NAME_BYTES, MAX_HEADER_VALUE_BYTES, MAX_HEADERS, MAX_MESSAGE_BYTES,
    MAX_URL_BYTES,
};

/// Wire protocol version enforced on every [`Phase2Envelope`].
pub const PHASE2_PROTOCOL_VERSION: u32 = 1;

/// On-disk snapshot format version for persisted origin storage.
pub const STORAGE_SNAPSHOT_VERSION: u32 = 1;

/// Maximum UTF-8 byte length of an origin scheme (e.g. `"https"`).
pub const MAX_ORIGIN_SCHEME_BYTES: usize = 32;

/// Maximum UTF-8 byte length of an origin host (DNS RFC 1035 limit).
pub const MAX_ORIGIN_HOST_BYTES: usize = 253;

/// Maximum UTF-8 byte length of an `IndexedDB` database name.
pub const MAX_STORAGE_DB_NAME_BYTES: usize = 256;

/// Maximum UTF-8 byte length of an `IndexedDB` object-store name.
pub const MAX_STORAGE_STORE_NAME_BYTES: usize = 256;

/// Maximum byte length of an `IndexedDB` record key.
pub const MAX_STORAGE_KEY_BYTES: usize = 4 * 1024;

/// Maximum byte length of an `IndexedDB` record value (4 MiB).
pub const MAX_STORAGE_VALUE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum UTF-8 byte length of a `localStorage` key.
pub const MAX_LOCAL_STORAGE_KEY_BYTES: usize = 4 * 1024;

/// Maximum UTF-8 byte length of a single `localStorage` value (2 MiB).
pub const MAX_LOCAL_STORAGE_VALUE_BYTES: usize = 2 * 1024 * 1024;

/// Maximum number of `localStorage` entries returned in a single snapshot reply.
pub const MAX_LOCAL_STORAGE_SNAPSHOT_ENTRIES: usize = 4_096;

/// Maximum number of object stores declared in a single [`IdbOpenDb`] message.
pub const MAX_IDB_STORES_PER_OPEN: usize = 64;

/// Maximum number of keys requested or returned in a single [`IdbListKeys`] operation.
pub const MAX_IDB_LIST_KEYS_LIMIT: u32 = 4_096;

/// Maximum UTF-8 byte length of a `ServiceWorker` scope URL.
pub const MAX_SW_SCOPE_BYTES: usize = 4 * 1024;

/// Maximum UTF-8 byte length of a `ServiceWorker` script URL.
pub const MAX_SW_SCRIPT_URL_BYTES: usize = 4 * 1024;

/// Maximum byte length of a `ServiceWorker` `postMessage` payload (1 MiB).
pub const MAX_SW_MESSAGE_BYTES: usize = 1024 * 1024;

/// Maximum byte length of an HTTP method string in [`SwFetchIntercept`].
pub const MAX_SW_FETCH_METHOD_BYTES: usize = 32;

/// Maximum byte length of an intercepted fetch request or response body (4 MiB).
pub const MAX_SW_FETCH_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Maximum width or height in pixels of a `Gpu3d` offscreen surface.
pub const MAX_GPU3D_DIMENSION: u32 = 8_192;

/// Maximum number of commands in a single [`Gpu3dSubmitCommands`] batch.
pub const MAX_GPU3D_COMMANDS_PER_SUBMIT: usize = 4_096;

/// Maximum aggregate inline byte payload across all commands in one [`Gpu3dSubmitCommands`].
pub const MAX_GPU3D_COMMAND_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

/// Maximum byte size of a single allocated `Gpu3d` buffer (64 MiB).
pub const MAX_GPU3D_BUFFER_ALLOC_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum UTF-8 byte length of a WGSL shader module source in a `Gpu3d` command (512 KiB).
pub const MAX_GPU3D_SHADER_SOURCE_BYTES: usize = 512 * 1024;

/// Maximum UTF-8 byte length of a debug label or shader entry-point name.
pub const MAX_GPU3D_LABEL_BYTES: usize = 256;

/// Maximum inline RGBA8 readback payload in [`Gpu3dReply::FramePresented`] (4 MiB).
pub const MAX_GPU3D_PRESENT_RGBA_BYTES: usize = 4 * 1024 * 1024;

/// Maximum concurrently active `Gpu3d` contexts owned by a single page.
pub const MAX_GPU3D_CONTEXTS_PER_PAGE: usize = 16;

/// Maximum concurrently active `Gpu3d` contexts across the entire session.
pub const MAX_GPU3D_TOTAL_CONTEXTS: usize = 256;

/// Maximum compute dispatch workgroups along any single axis.
pub const MAX_GPU3D_WORKGROUPS_PER_DIM: u32 = 65_535;

/// Maximum UTF-8 byte length of a `WebRTC` SDP offer or answer (256 KiB).
pub const MAX_RTC_SDP_BYTES: usize = 256 * 1024;

/// Maximum UTF-8 byte length of a single ICE candidate line (2 KiB).
pub const MAX_RTC_ICE_CANDIDATE_BYTES: usize = 2 * 1024;

/// Maximum UTF-8 byte length of an ICE `sdpMid` identifier.
pub const MAX_RTC_ICE_MID_BYTES: usize = 256;

/// Maximum number of ICE server entries in [`RtcCreatePeer`].
pub const MAX_RTC_ICE_SERVERS: usize = 16;

/// Maximum number of URLs in a single [`RtcIceServerConfig`].
pub const MAX_RTC_ICE_SERVER_URLS: usize = 8;

/// Maximum UTF-8 byte length of ICE server credentials or usernames.
pub const MAX_RTC_CREDENTIAL_BYTES: usize = 256;

/// Maximum UTF-8 byte length of a `WebRTC` `DataChannel` label.
pub const MAX_RTC_CHANNEL_LABEL_BYTES: usize = 256;

/// Maximum byte length of a single `WebRTC` `DataChannel` message (256 KiB).
pub const MAX_RTC_DATA_CHANNEL_MESSAGE_BYTES: usize = 256 * 1024;

/// Maximum concurrently active `WebRTC` peers owned by a single page.
pub const MAX_RTC_PEERS_PER_PAGE: usize = 32;

/// Maximum concurrently active `WebRTC` peers across the entire session.
pub const MAX_RTC_TOTAL_PEERS: usize = 256;

/// Maximum distinct `DataChannel` IDs tracked per peer.
pub const MAX_RTC_DATA_CHANNELS_PER_PEER: usize = 64;

/// Maximum concurrently in-flight Phase 2 requests tracked by [`Phase2SessionTracker`].
pub const MAX_IN_FLIGHT_PHASE2_REQUESTS: usize = 4_096;

/// Semantic and explicit-bounds validation trait for Phase 2 IPC messages.
pub trait Phase2Validate {
    /// Validates all fields, bounds, and security invariants of `self`.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2ValidationError`] if any field violates bounds or format rules.
    fn validate(&self) -> Result<(), Phase2ValidationError>;
}

/// Validation errors for Phase 2 IPC messages.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Phase2ValidationError {
    /// Protocol version mismatch.
    #[error("phase2 protocol version mismatch: expected {expected}, received {actual}")]
    UnsupportedVersion {
        /// Expected version.
        expected: u32,
        /// Actual received version.
        actual: u32,
    },

    /// Required non-zero identifier was zero.
    #[error("{field} must be non-zero")]
    ZeroIdentifier {
        /// Offending field name.
        field: &'static str,
    },

    /// Required field was empty.
    #[error("{field} must not be empty")]
    EmptyField {
        /// Offending field name.
        field: &'static str,
    },

    /// Byte length or element count exceeded its protocol bound.
    #[error("{field} length {len} exceeds maximum {max}")]
    LengthExceeded {
        /// Offending field name.
        field: &'static str,
        /// Observed length or count.
        len: usize,
        /// Maximum allowed length or count.
        max: usize,
    },

    /// Numeric value fell outside its allowed range.
    #[error("value {value} for {field} is out of range ({min}..={max})")]
    OutOfRange {
        /// Offending field name.
        field: &'static str,
        /// Observed value.
        value: u64,
        /// Minimum allowed value.
        min: u64,
        /// Maximum allowed value.
        max: u64,
    },

    /// Floating-point value was NaN, infinite, or outside `[0.0, 1.0]`.
    #[error("invalid floating-point value for {field}")]
    InvalidFloat {
        /// Offending field name.
        field: &'static str,
    },

    /// Surface dimension was zero or exceeded [`MAX_GPU3D_DIMENSION`].
    #[error("invalid {field} dimensions {width}x{height} (max {max})")]
    InvalidDimensions {
        /// Offending field name.
        field: &'static str,
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
        /// Maximum permitted dimension.
        max: u32,
    },

    /// Origin scheme, host, or port failed strict origin/path-traversal validation.
    #[error("invalid storage origin ({field}): {reason}")]
    InvalidOrigin {
        /// Offending origin field.
        field: &'static str,
        /// Detailed reason.
        reason: &'static str,
    },

    /// A string or URL violated format, character set, or same-origin constraints.
    #[error("invalid {field}: {reason}")]
    InvalidFormat {
        /// Offending field name.
        field: &'static str,
        /// Detailed reason.
        reason: &'static str,
    },

    /// Duplicate entry where uniqueness is required.
    #[error("duplicate entry in {field}: {value}")]
    DuplicateEntry {
        /// Offending field name.
        field: &'static str,
        /// Duplicate value.
        value: String,
    },

    /// Byte buffer length did not match expected dimensions or invariants.
    #[error("{field} byte length {actual} does not match expected {expected}")]
    ByteLengthMismatch {
        /// Offending field name.
        field: &'static str,
        /// Expected byte length.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
}

/// Framing, encoding, decoding, and validation errors for [`Phase2Envelope`].
#[derive(Debug, Error)]
pub enum Phase2IpcError {
    /// Clean EOF at a frame boundary.
    #[error("phase2 IPC connection closed cleanly")]
    ConnectionClosed,

    /// Stream ended mid-frame.
    #[error("phase2 IPC stream ended with a truncated frame")]
    TruncatedFrame,

    /// Underlying I/O error.
    #[error("phase2 IPC I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Declared zero-byte frame.
    #[error("phase2 IPC frame length must be non-zero")]
    EmptyFrame,

    /// Frame exceeded maximum permitted byte length before allocation.
    #[error("phase2 IPC frame length {len} exceeds maximum {max} bytes")]
    FrameTooLarge {
        /// Observed byte length.
        len: usize,
        /// Configured ceiling.
        max: usize,
    },

    /// Configured frame ceiling was zero or exceeded [`MAX_MESSAGE_BYTES`].
    #[error("configured phase2 frame limit {limit} must be in 1..={max}")]
    InvalidFrameLimit {
        /// Requested ceiling.
        limit: usize,
        /// Hard ceiling.
        max: usize,
    },

    /// Protocol version mismatch.
    #[error("unsupported phase2 protocol version {actual} (expected {expected})")]
    UnsupportedVersion {
        /// Expected version.
        expected: u32,
        /// Actual version.
        actual: u32,
    },

    /// `MessagePack` encoding failed.
    #[error("failed to encode phase2 MessagePack payload: {0}")]
    Encode(#[from] rmp_serde::encode::Error),

    /// `MessagePack` decoding failed.
    #[error("malformed phase2 MessagePack payload: {0}")]
    Decode(#[from] rmp_serde::decode::Error),

    /// Validation failed after decode or prior to encode.
    #[error("phase2 payload validation failed: {0}")]
    Validation(#[from] Phase2ValidationError),
}

/// State-machine errors returned by [`Phase2SessionTracker`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Phase2SessionError {
    /// Message failed static validation before state-machine dispatch.
    #[error("phase2 validation failed: {0}")]
    Validation(#[from] Phase2ValidationError),

    /// Envelope version mismatch.
    #[error("phase2 envelope version {actual} does not match expected {expected}")]
    UnsupportedVersion {
        /// Expected version.
        expected: u32,
        /// Actual version.
        actual: u32,
    },

    /// Envelope sequence number was not strictly monotonic.
    #[error("non-monotonic phase2 {direction} sequence {actual} (last {last})")]
    NonMonotonicSequence {
        /// Stream direction label.
        direction: &'static str,
        /// Last accepted sequence number.
        last: u64,
        /// Rejected sequence number.
        actual: u64,
    },

    /// Too many concurrent in-flight requests.
    #[error("in-flight phase2 request limit {max} reached")]
    TooManyInFlightRequests {
        /// Hard ceiling.
        max: usize,
    },

    /// Duplicate in-flight `request_id`.
    #[error("duplicate in-flight phase2 request_id {request_id}")]
    DuplicateRequest {
        /// Conflicting request ID.
        request_id: u64,
    },

    /// Reply referenced an unknown or already-completed `request_id`.
    #[error("unknown phase2 request_id {request_id}")]
    UnknownRequest {
        /// Unknown request ID.
        request_id: u64,
    },

    /// Reply subsystem did not match the in-flight request's subsystem or page.
    #[error(
        "phase2 reply mismatch for request_id {request_id}: expected {expected_kind} on page {expected_page}, got {actual_kind} on page {actual_page}"
    )]
    ReplyMismatch {
        /// Request ID.
        request_id: u64,
        /// Expected subsystem label.
        expected_kind: &'static str,
        /// Actual subsystem label.
        actual_kind: &'static str,
        /// Expected page ID.
        expected_page: u64,
        /// Actual page ID.
        actual_page: u64,
    },

    /// Attempted to create a `Gpu3d` context with an already-active ID.
    #[error("duplicate gpu3d context_id {context_id}")]
    DuplicateGpu3dContext {
        /// Conflicting context ID.
        context_id: u64,
    },

    /// Per-page or global `Gpu3d` context cap exceeded.
    #[error("gpu3d context limit {max} reached ({scope})")]
    Gpu3dContextLimit {
        /// Limit scope (`"per_page"` or `"total"`).
        scope: &'static str,
        /// Hard ceiling.
        max: usize,
    },

    /// Referenced an unknown `Gpu3d` context.
    #[error("unknown gpu3d context_id {context_id}")]
    UnknownGpu3dContext {
        /// Unknown context ID.
        context_id: u64,
    },

    /// Page attempted to access a `Gpu3d` context owned by a different page.
    #[error(
        "cross-page access denied for gpu3d context {context_id} (owner page {owner_page}, caller page {caller_page})"
    )]
    CrossPageGpu3dAccess {
        /// Target context ID.
        context_id: u64,
        /// Owning page ID.
        owner_page: u64,
        /// Rejecting caller page ID.
        caller_page: u64,
    },

    /// `Gpu3d` submission or frame generation was not strictly increasing.
    #[error("non-monotonic gpu3d {field} {actual} for context {context_id} (last {last})")]
    NonMonotonicGpu3dCounter {
        /// Field name (`"submission_id"` or `"frame_generation"`).
        field: &'static str,
        /// Target context ID.
        context_id: u64,
        /// Last accepted counter.
        last: u64,
        /// Rejected counter.
        actual: u64,
    },

    /// Attempted to create a `WebRTC` peer with an already-active ID.
    #[error("duplicate rtc peer_id {peer_id}")]
    DuplicateRtcPeer {
        /// Conflicting peer ID.
        peer_id: u64,
    },

    /// Per-page or global `WebRTC` peer cap exceeded.
    #[error("rtc peer limit {max} reached ({scope})")]
    RtcPeerLimit {
        /// Limit scope (`"per_page"` or `"total"`).
        scope: &'static str,
        /// Hard ceiling.
        max: usize,
    },

    /// Referenced an unknown or closed `WebRTC` peer.
    #[error("unknown rtc peer_id {peer_id}")]
    UnknownRtcPeer {
        /// Unknown peer ID.
        peer_id: u64,
    },

    /// Page attempted to access a `WebRTC` peer owned by a different page.
    #[error(
        "cross-page access denied for rtc peer {peer_id} (owner page {owner_page}, caller page {caller_page})"
    )]
    CrossPageRtcAccess {
        /// Target peer ID.
        peer_id: u64,
        /// Owning page ID.
        owner_page: u64,
        /// Caller page ID.
        caller_page: u64,
    },

    /// Invalid `WebRTC` signaling state transition or premature ICE candidate.
    #[error("invalid rtc state transition for peer {peer_id}: {reason}")]
    InvalidRtcStateTransition {
        /// Target peer ID.
        peer_id: u64,
        /// Precise reason.
        reason: &'static str,
    },
}

// ============================================================================
// Versioned Envelope & Wire Framing
// ============================================================================

/// Versioned, sequenced wire envelope wrapping Phase 2 IPC messages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Phase2Envelope<T> {
    /// Wire protocol version (must equal [`PHASE2_PROTOCOL_VERSION`]).
    pub version: u32,
    /// Monotonic sequence number within one stream direction.
    pub seq: u64,
    /// Typed Phase 2 payload.
    pub payload: T,
}

impl<T> Phase2Envelope<T> {
    /// Wraps `payload` in a [`PHASE2_PROTOCOL_VERSION`] envelope with sequence number `seq`.
    pub const fn new(seq: u64, payload: T) -> Self {
        Self {
            version: PHASE2_PROTOCOL_VERSION,
            seq,
            payload,
        }
    }
}

#[derive(Debug, Deserialize)]
struct Phase2VersionHeader {
    version: u32,
}

fn validate_frame_limit(max_bytes: usize) -> Result<usize, Phase2IpcError> {
    if max_bytes == 0 || max_bytes > MAX_MESSAGE_BYTES {
        return Err(Phase2IpcError::InvalidFrameLimit {
            limit: max_bytes,
            max: MAX_MESSAGE_BYTES,
        });
    }
    Ok(max_bytes)
}

/// Validates and encodes a [`Phase2Envelope`] into a named-map `MessagePack` payload.
///
/// # Errors
///
/// Returns [`Phase2IpcError`] on version mismatch, validation failure, encoding error,
/// or when the encoded buffer exceeds `max_bytes`.
pub fn encode_phase2_envelope<T>(
    envelope: &Phase2Envelope<T>,
    max_bytes: usize,
) -> Result<Vec<u8>, Phase2IpcError>
where
    T: Serialize + Phase2Validate,
{
    let max_bytes = validate_frame_limit(max_bytes)?;
    if envelope.version != PHASE2_PROTOCOL_VERSION {
        return Err(Phase2IpcError::UnsupportedVersion {
            expected: PHASE2_PROTOCOL_VERSION,
            actual: envelope.version,
        });
    }
    envelope.payload.validate()?;
    let bytes = rmp_serde::to_vec_named(envelope)?;
    if bytes.is_empty() {
        return Err(Phase2IpcError::EmptyFrame);
    }
    if bytes.len() > max_bytes {
        return Err(Phase2IpcError::FrameTooLarge {
            len: bytes.len(),
            max: max_bytes,
        });
    }
    Ok(bytes)
}

/// Decodes and validates a `MessagePack` byte slice into a [`Phase2Envelope`].
///
/// Enforces length ceiling, version check prior to full schema decode, and semantic validation.
///
/// # Errors
///
/// Returns [`Phase2IpcError`] on empty/oversized payload, unsupported version,
/// malformed `MessagePack`, or failed validation.
pub fn decode_phase2_envelope<T>(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<Phase2Envelope<T>, Phase2IpcError>
where
    T: DeserializeOwned + Phase2Validate,
{
    let max_bytes = validate_frame_limit(max_bytes)?;
    if bytes.is_empty() {
        return Err(Phase2IpcError::EmptyFrame);
    }
    if bytes.len() > max_bytes {
        return Err(Phase2IpcError::FrameTooLarge {
            len: bytes.len(),
            max: max_bytes,
        });
    }
    if let Ok(header) = rmp_serde::from_slice::<Phase2VersionHeader>(bytes)
        && header.version != PHASE2_PROTOCOL_VERSION
    {
        return Err(Phase2IpcError::UnsupportedVersion {
            expected: PHASE2_PROTOCOL_VERSION,
            actual: header.version,
        });
    }
    let envelope: Phase2Envelope<T> = rmp_serde::from_slice(bytes)?;
    if envelope.version != PHASE2_PROTOCOL_VERSION {
        return Err(Phase2IpcError::UnsupportedVersion {
            expected: PHASE2_PROTOCOL_VERSION,
            actual: envelope.version,
        });
    }
    envelope.payload.validate()?;
    Ok(envelope)
}

/// Writes one length-prefixed [`Phase2Envelope`] frame to `writer`.
///
/// # Errors
///
/// Returns [`Phase2IpcError`] on validation, encoding, limit, or I/O failure.
pub fn write_phase2_frame<W, T>(
    writer: &mut W,
    envelope: &Phase2Envelope<T>,
    max_bytes: usize,
) -> Result<(), Phase2IpcError>
where
    W: Write,
    T: Serialize + Phase2Validate,
{
    let payload = encode_phase2_envelope(envelope, max_bytes)?;
    let len = u32::try_from(payload.len()).map_err(|_| Phase2IpcError::FrameTooLarge {
        len: payload.len(),
        max: max_bytes,
    })?;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(&payload)?;
    writer.flush()?;
    Ok(())
}

/// Reads and validates one length-prefixed [`Phase2Envelope`] frame from `reader`.
///
/// # Errors
///
/// Returns [`Phase2IpcError`] on EOF, truncation, oversized frame, malformed payload,
/// version mismatch, or validation failure.
pub fn read_phase2_frame<R, T>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Phase2Envelope<T>, Phase2IpcError>
where
    R: Read,
    T: DeserializeOwned + Phase2Validate,
{
    let max_bytes = validate_frame_limit(max_bytes)?;
    let mut len_buf = [0u8; 4];
    let mut read_total = 0usize;
    while read_total < len_buf.len() {
        match reader.read(&mut len_buf[read_total..])? {
            0 if read_total == 0 => return Err(Phase2IpcError::ConnectionClosed),
            0 => return Err(Phase2IpcError::TruncatedFrame),
            n => read_total += n,
        }
    }
    let raw_len = u32::from_le_bytes(len_buf) as usize;
    if raw_len == 0 {
        return Err(Phase2IpcError::EmptyFrame);
    }
    if raw_len > max_bytes {
        return Err(Phase2IpcError::FrameTooLarge {
            len: raw_len,
            max: max_bytes,
        });
    }
    let mut payload = vec![0u8; raw_len];
    reader.read_exact(&mut payload).map_err(|err| {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            Phase2IpcError::TruncatedFrame
        } else {
            Phase2IpcError::Io(err)
        }
    })?;
    decode_phase2_envelope(&payload, max_bytes)
}

// ============================================================================
// Validation Helpers & Pure-Rust SHA-256 for Safe Origin Partition Keys
// ============================================================================

fn check_non_zero(field: &'static str, value: u64) -> Result<(), Phase2ValidationError> {
    if value == 0 {
        return Err(Phase2ValidationError::ZeroIdentifier { field });
    }
    Ok(())
}

fn check_non_empty_str(
    field: &'static str,
    value: &str,
    max: usize,
) -> Result<(), Phase2ValidationError> {
    if value.is_empty() {
        return Err(Phase2ValidationError::EmptyField { field });
    }
    if value.len() > max {
        return Err(Phase2ValidationError::LengthExceeded {
            field,
            len: value.len(),
            max,
        });
    }
    if value.as_bytes().contains(&0) {
        return Err(Phase2ValidationError::InvalidFormat {
            field,
            reason: "must not contain NUL bytes",
        });
    }
    Ok(())
}

fn check_bounded_str(
    field: &'static str,
    value: &str,
    max: usize,
) -> Result<(), Phase2ValidationError> {
    if value.len() > max {
        return Err(Phase2ValidationError::LengthExceeded {
            field,
            len: value.len(),
            max,
        });
    }
    if value.as_bytes().contains(&0) {
        return Err(Phase2ValidationError::InvalidFormat {
            field,
            reason: "must not contain NUL bytes",
        });
    }
    Ok(())
}

fn check_non_empty_bytes(
    field: &'static str,
    value: &[u8],
    max: usize,
) -> Result<(), Phase2ValidationError> {
    if value.is_empty() {
        return Err(Phase2ValidationError::EmptyField { field });
    }
    if value.len() > max {
        return Err(Phase2ValidationError::LengthExceeded {
            field,
            len: value.len(),
            max,
        });
    }
    Ok(())
}

fn check_bounded_bytes(
    field: &'static str,
    value: &[u8],
    max: usize,
) -> Result<(), Phase2ValidationError> {
    if value.len() > max {
        return Err(Phase2ValidationError::LengthExceeded {
            field,
            len: value.len(),
            max,
        });
    }
    Ok(())
}

fn validate_headers(
    field: &'static str,
    headers: &[(String, String)],
) -> Result<(), Phase2ValidationError> {
    if headers.len() > MAX_HEADERS {
        return Err(Phase2ValidationError::LengthExceeded {
            field,
            len: headers.len(),
            max: MAX_HEADERS,
        });
    }
    for (name, value) in headers {
        check_non_empty_str("header.name", name, MAX_HEADER_NAME_BYTES)?;
        if !name.bytes().all(is_http_token_byte) {
            return Err(Phase2ValidationError::InvalidFormat {
                field: "header.name",
                reason: "contains illegal HTTP header token characters",
            });
        }
        check_bounded_str("header.value", value, MAX_HEADER_VALUE_BYTES)?;
        if value.bytes().any(|b| b == b'\r' || b == b'\n') {
            return Err(Phase2ValidationError::InvalidFormat {
                field: "header.value",
                reason: "must not contain CR or LF",
            });
        }
    }
    Ok(())
}

const fn is_http_token_byte(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_'
            | b'`' | b'|' | b'~' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z'
    )
}

/// Pure memory-safe SHA-256 (FIPS 180-4) used exclusively to derive deterministic,
/// collision-resistant, path-traversal-proof directory names from validated origins.
#[allow(clippy::unreadable_literal, clippy::many_single_char_names)]
fn sha256_bytes(input: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((input.len() + 9).next_multiple_of(64));
    padded.extend_from_slice(input);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0u8; 32];
    for (idx, word) in state.iter().enumerate() {
        out[idx * 4..(idx + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX[(b >> 4) as usize]));
        out.push(char::from(HEX[(b & 0x0f) as usize]));
    }
    out
}

// ============================================================================
// 1. Origin-Scoped Storage & IndexedDB
// ============================================================================

/// Strictly validated origin tuple `(scheme, host, port)` used to isolate
/// persistent storage, `IndexedDB`, `ServiceWorker`, and `WebRTC` state.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StorageOriginKey {
    /// Lowercase origin scheme (`"http"`, `"https"`, or `"monel"`).
    pub scheme: String,
    /// Lowercase ASCII hostname, IPv4 address, or bracketed lowercase IPv6 literal.
    pub host: String,
    /// Explicit non-zero port number (`1..=65535`).
    pub port: u16,
}

impl StorageOriginKey {
    /// Constructs and validates a new [`StorageOriginKey`].
    ///
    /// # Errors
    ///
    /// Returns [`Phase2ValidationError`] if scheme, host, or port violates strict origin rules.
    pub fn new(
        scheme: impl Into<String>,
        host: impl Into<String>,
        port: u16,
    ) -> Result<Self, Phase2ValidationError> {
        let key = Self {
            scheme: scheme.into(),
            host: host.into(),
            port,
        };
        key.validate()?;
        Ok(key)
    }

    /// Parses and validates an origin from a full URL string (`scheme://host[:port]/...`).
    ///
    /// Rejects userinfo (`user@host`), unsupported schemes, path traversal in host,
    /// and non-ASCII or malformed hostnames.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2ValidationError`] if the URL does not yield a valid origin.
    pub fn from_url_str(url: &str) -> Result<Self, Phase2ValidationError> {
        if url.is_empty() {
            return Err(Phase2ValidationError::EmptyField { field: "url" });
        }
        if url.len() > MAX_URL_BYTES {
            return Err(Phase2ValidationError::LengthExceeded {
                field: "url",
                len: url.len(),
                max: MAX_URL_BYTES,
            });
        }
        let Some((scheme_raw, rest)) = url.split_once("://") else {
            return Err(Phase2ValidationError::InvalidOrigin {
                field: "url",
                reason: "missing '://' scheme separator",
            });
        };
        let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        if authority.is_empty() {
            return Err(Phase2ValidationError::InvalidOrigin {
                field: "host",
                reason: "empty URL authority",
            });
        }
        if authority.contains('@') {
            return Err(Phase2ValidationError::InvalidOrigin {
                field: "host",
                reason: "userinfo is forbidden in origin authority",
            });
        }
        let default_port = match scheme_raw {
            "http" => 80,
            "https" => 443,
            "monel" => 1,
            _ => {
                return Err(Phase2ValidationError::InvalidOrigin {
                    field: "scheme",
                    reason: "unsupported origin scheme (allowed: http, https, monel)",
                });
            }
        };
        let (host, port) = if authority.starts_with('[') {
            let Some(close_idx) = authority.find(']') else {
                return Err(Phase2ValidationError::InvalidOrigin {
                    field: "host",
                    reason: "unterminated IPv6 host bracket",
                });
            };
            let ipv6_host = &authority[..=close_idx];
            let tail = &authority[close_idx + 1..];
            let parsed_port = if tail.is_empty() {
                default_port
            } else if let Some(port_str) = tail.strip_prefix(':') {
                parse_origin_port(port_str)?
            } else {
                return Err(Phase2ValidationError::InvalidOrigin {
                    field: "host",
                    reason: "unexpected characters after IPv6 literal",
                });
            };
            (ipv6_host, parsed_port)
        } else if let Some((h, port_str)) = authority.rsplit_once(':') {
            (h, parse_origin_port(port_str)?)
        } else {
            (authority, default_port)
        };

        Self::new(scheme_raw, host, port)
    }

    /// Returns the canonical origin string (`"{scheme}://{host}:{port}"`).
    pub fn canonical_origin(&self) -> String {
        format!("{}://{}:{}", self.scheme, self.host, self.port)
    }

    /// Derives a collision-resistant, path-traversal-proof single filesystem directory key
    /// (`"origin_<64-hex>"`) after validating `self`.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2ValidationError`] if `self` fails origin validation.
    pub fn storage_dir_key(&self) -> Result<String, Phase2ValidationError> {
        self.validate()?;
        let mut material = Vec::with_capacity(self.scheme.len() + self.host.len() + 8);
        material.extend_from_slice(self.scheme.as_bytes());
        material.push(0);
        material.extend_from_slice(self.host.as_bytes());
        material.push(0);
        material.extend_from_slice(&self.port.to_be_bytes());
        let digest = sha256_bytes(&material);
        Ok(format!("origin_{}", hex_encode_lower(&digest)))
    }
}

fn parse_origin_port(port_str: &str) -> Result<u16, Phase2ValidationError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Phase2ValidationError::InvalidOrigin {
            field: "port",
            reason: "port must contain only ASCII digits",
        });
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|_| Phase2ValidationError::InvalidOrigin {
            field: "port",
            reason: "port out of 1..=65535 range",
        })?;
    if port == 0 {
        return Err(Phase2ValidationError::InvalidOrigin {
            field: "port",
            reason: "port must be non-zero",
        });
    }
    Ok(port)
}

impl Phase2Validate for StorageOriginKey {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        if self.scheme.is_empty() {
            return Err(Phase2ValidationError::EmptyField {
                field: "origin.scheme",
            });
        }
        if self.scheme.len() > MAX_ORIGIN_SCHEME_BYTES {
            return Err(Phase2ValidationError::LengthExceeded {
                field: "origin.scheme",
                len: self.scheme.len(),
                max: MAX_ORIGIN_SCHEME_BYTES,
            });
        }
        if !matches!(self.scheme.as_str(), "http" | "https" | "monel") {
            return Err(Phase2ValidationError::InvalidOrigin {
                field: "origin.scheme",
                reason: "scheme must be one of: http, https, monel",
            });
        }
        if self.host.is_empty() {
            return Err(Phase2ValidationError::EmptyField {
                field: "origin.host",
            });
        }
        if self.host.len() > MAX_ORIGIN_HOST_BYTES {
            return Err(Phase2ValidationError::LengthExceeded {
                field: "origin.host",
                len: self.host.len(),
                max: MAX_ORIGIN_HOST_BYTES,
            });
        }
        if self.host.contains('/')
            || self.host.contains('\\')
            || self.host.contains("..")
            || self.host.contains('%')
            || self.host.as_bytes().contains(&0)
        {
            return Err(Phase2ValidationError::InvalidOrigin {
                field: "origin.host",
                reason: "host contains forbidden path or escape characters",
            });
        }
        if self.host.starts_with('[') && self.host.ends_with(']') {
            let inner = &self.host[1..self.host.len() - 1];
            if inner.is_empty()
                || inner.len() > 45
                || !inner
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f' | b':'))
                || inner.parse::<Ipv6Addr>().is_err()
            {
                return Err(Phase2ValidationError::InvalidOrigin {
                    field: "origin.host",
                    reason: "invalid lowercase IPv6 literal",
                });
            }
        } else {
            if self.host.starts_with('.') || self.host.ends_with('.') {
                return Err(Phase2ValidationError::InvalidOrigin {
                    field: "origin.host",
                    reason: "host must not start or end with '.'",
                });
            }
            for label in self.host.split('.') {
                if label.is_empty() || label.len() > 63 {
                    return Err(Phase2ValidationError::InvalidOrigin {
                        field: "origin.host",
                        reason: "hostname label length must be 1..=63",
                    });
                }
                if label.starts_with('-') || label.ends_with('-') {
                    return Err(Phase2ValidationError::InvalidOrigin {
                        field: "origin.host",
                        reason: "hostname label must not start or end with '-'",
                    });
                }
                if !label
                    .bytes()
                    .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'-'))
                {
                    return Err(Phase2ValidationError::InvalidOrigin {
                        field: "origin.host",
                        reason: "hostname labels must be lowercase ASCII alphanumeric or '-'",
                    });
                }
            }
        }
        if self.port == 0 {
            return Err(Phase2ValidationError::InvalidOrigin {
                field: "origin.port",
                reason: "port must be non-zero",
            });
        }
        Ok(())
    }
}

/// Error codes returned by origin storage and `IndexedDB` replies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StorageErrorCode {
    /// Origin failed validation.
    InvalidOrigin,
    /// Page attempted to access storage belonging to another bound origin.
    CrossOriginDenied,
    /// Requested `IndexedDB` version is lower than the existing persisted version.
    VersionDowngrade,
    /// Requested database does not exist in this origin.
    DatabaseNotFound,
    /// Requested object store does not exist in the database.
    StoreNotFound,
    /// `overwrite == false` (`add`) collided with an existing record key.
    ConstraintExists,
    /// Origin storage quota was exceeded.
    QuotaExceeded,
    /// Disk persistence failed.
    PersistenceIo,
    /// Malformed or invalid request parameters.
    InvalidRequest,
}

/// Opens (or upgrades) an origin-scoped `IndexedDB` database and ensures declared object stores exist.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdbOpenDb {
    /// Engine-assigned non-zero request identifier.
    pub request_id: u64,
    /// Originating page identifier.
    pub page_id: u64,
    /// Target storage origin.
    pub origin: StorageOriginKey,
    /// Database name (`1..=MAX_STORAGE_DB_NAME_BYTES`).
    pub db_name: String,
    /// Positive schema version (`>= 1`).
    pub version: u64,
    /// Object stores to create if missing during open/upgrade.
    pub object_stores: Vec<String>,
}

impl Phase2Validate for IdbOpenDb {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("idb_open_db.request_id", self.request_id)?;
        check_non_zero("idb_open_db.page_id", self.page_id)?;
        self.origin.validate()?;
        check_non_empty_str(
            "idb_open_db.db_name",
            &self.db_name,
            MAX_STORAGE_DB_NAME_BYTES,
        )?;
        if self.version == 0 {
            return Err(Phase2ValidationError::OutOfRange {
                field: "idb_open_db.version",
                value: 0,
                min: 1,
                max: u64::MAX,
            });
        }
        if self.object_stores.len() > MAX_IDB_STORES_PER_OPEN {
            return Err(Phase2ValidationError::LengthExceeded {
                field: "idb_open_db.object_stores",
                len: self.object_stores.len(),
                max: MAX_IDB_STORES_PER_OPEN,
            });
        }
        let mut seen = BTreeSet::new();
        for store in &self.object_stores {
            check_non_empty_str(
                "idb_open_db.object_stores[]",
                store,
                MAX_STORAGE_STORE_NAME_BYTES,
            )?;
            if !seen.insert(store.as_str()) {
                return Err(Phase2ValidationError::DuplicateEntry {
                    field: "idb_open_db.object_stores",
                    value: store.clone(),
                });
            }
        }
        Ok(())
    }
}

/// Inserts or updates a record in an origin-scoped `IndexedDB` object store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdbPutRecord {
    /// Engine-assigned non-zero request identifier.
    pub request_id: u64,
    /// Originating page identifier.
    pub page_id: u64,
    /// Target storage origin.
    pub origin: StorageOriginKey,
    /// Target database name.
    pub db_name: String,
    /// Target object store name.
    pub store_name: String,
    /// Encoded `IndexedDB` key bytes (`1..=MAX_STORAGE_KEY_BYTES`).
    #[serde(with = "crate::wire_bytes")]
    pub key: Vec<u8>,
    /// Encoded record value bytes (`<= MAX_STORAGE_VALUE_BYTES`).
    #[serde(with = "crate::wire_bytes")]
    pub value: Vec<u8>,
    /// `true` for `put()` (upsert), `false` for `add()` (fail if key already exists).
    pub overwrite: bool,
}

impl Phase2Validate for IdbPutRecord {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("idb_put_record.request_id", self.request_id)?;
        check_non_zero("idb_put_record.page_id", self.page_id)?;
        self.origin.validate()?;
        check_non_empty_str(
            "idb_put_record.db_name",
            &self.db_name,
            MAX_STORAGE_DB_NAME_BYTES,
        )?;
        check_non_empty_str(
            "idb_put_record.store_name",
            &self.store_name,
            MAX_STORAGE_STORE_NAME_BYTES,
        )?;
        check_non_empty_bytes("idb_put_record.key", &self.key, MAX_STORAGE_KEY_BYTES)?;
        check_bounded_bytes("idb_put_record.value", &self.value, MAX_STORAGE_VALUE_BYTES)?;
        Ok(())
    }
}

/// Reads a single record by key from an origin-scoped `IndexedDB` object store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdbGetRecord {
    /// Engine-assigned non-zero request identifier.
    pub request_id: u64,
    /// Originating page identifier.
    pub page_id: u64,
    /// Target storage origin.
    pub origin: StorageOriginKey,
    /// Target database name.
    pub db_name: String,
    /// Target object store name.
    pub store_name: String,
    /// Encoded key bytes.
    #[serde(with = "crate::wire_bytes")]
    pub key: Vec<u8>,
}

impl Phase2Validate for IdbGetRecord {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("idb_get_record.request_id", self.request_id)?;
        check_non_zero("idb_get_record.page_id", self.page_id)?;
        self.origin.validate()?;
        check_non_empty_str(
            "idb_get_record.db_name",
            &self.db_name,
            MAX_STORAGE_DB_NAME_BYTES,
        )?;
        check_non_empty_str(
            "idb_get_record.store_name",
            &self.store_name,
            MAX_STORAGE_STORE_NAME_BYTES,
        )?;
        check_non_empty_bytes("idb_get_record.key", &self.key, MAX_STORAGE_KEY_BYTES)?;
        Ok(())
    }
}

/// Deletes a single record by key from an origin-scoped `IndexedDB` object store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdbDeleteRecord {
    /// Engine-assigned non-zero request identifier.
    pub request_id: u64,
    /// Originating page identifier.
    pub page_id: u64,
    /// Target storage origin.
    pub origin: StorageOriginKey,
    /// Target database name.
    pub db_name: String,
    /// Target object store name.
    pub store_name: String,
    /// Encoded key bytes.
    #[serde(with = "crate::wire_bytes")]
    pub key: Vec<u8>,
}

impl Phase2Validate for IdbDeleteRecord {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("idb_delete_record.request_id", self.request_id)?;
        check_non_zero("idb_delete_record.page_id", self.page_id)?;
        self.origin.validate()?;
        check_non_empty_str(
            "idb_delete_record.db_name",
            &self.db_name,
            MAX_STORAGE_DB_NAME_BYTES,
        )?;
        check_non_empty_str(
            "idb_delete_record.store_name",
            &self.store_name,
            MAX_STORAGE_STORE_NAME_BYTES,
        )?;
        check_non_empty_bytes("idb_delete_record.key", &self.key, MAX_STORAGE_KEY_BYTES)?;
        Ok(())
    }
}

/// Removes all records from an origin-scoped `IndexedDB` object store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdbClearStore {
    /// Engine-assigned non-zero request identifier.
    pub request_id: u64,
    /// Originating page identifier.
    pub page_id: u64,
    /// Target storage origin.
    pub origin: StorageOriginKey,
    /// Target database name.
    pub db_name: String,
    /// Target object store name.
    pub store_name: String,
}

impl Phase2Validate for IdbClearStore {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("idb_clear_store.request_id", self.request_id)?;
        check_non_zero("idb_clear_store.page_id", self.page_id)?;
        self.origin.validate()?;
        check_non_empty_str(
            "idb_clear_store.db_name",
            &self.db_name,
            MAX_STORAGE_DB_NAME_BYTES,
        )?;
        check_non_empty_str(
            "idb_clear_store.store_name",
            &self.store_name,
            MAX_STORAGE_STORE_NAME_BYTES,
        )?;
        Ok(())
    }
}

/// Lists bounded keys from an origin-scoped `IndexedDB` object store, optionally filtered by prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdbListKeys {
    /// Engine-assigned non-zero request identifier.
    pub request_id: u64,
    /// Originating page identifier.
    pub page_id: u64,
    /// Target storage origin.
    pub origin: StorageOriginKey,
    /// Target database name.
    pub db_name: String,
    /// Target object store name.
    pub store_name: String,
    /// Optional binary key prefix filter (`<= MAX_STORAGE_KEY_BYTES`).
    pub prefix: Option<Vec<u8>>,
    /// Maximum number of keys to return (`1..=MAX_IDB_LIST_KEYS_LIMIT`).
    pub limit: u32,
}

impl Phase2Validate for IdbListKeys {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("idb_list_keys.request_id", self.request_id)?;
        check_non_zero("idb_list_keys.page_id", self.page_id)?;
        self.origin.validate()?;
        check_non_empty_str(
            "idb_list_keys.db_name",
            &self.db_name,
            MAX_STORAGE_DB_NAME_BYTES,
        )?;
        check_non_empty_str(
            "idb_list_keys.store_name",
            &self.store_name,
            MAX_STORAGE_STORE_NAME_BYTES,
        )?;
        if let Some(prefix) = &self.prefix {
            check_bounded_bytes("idb_list_keys.prefix", prefix, MAX_STORAGE_KEY_BYTES)?;
        }
        if self.limit == 0 || self.limit > MAX_IDB_LIST_KEYS_LIMIT {
            return Err(Phase2ValidationError::OutOfRange {
                field: "idb_list_keys.limit",
                value: u64::from(self.limit),
                min: 1,
                max: u64::from(MAX_IDB_LIST_KEYS_LIMIT),
            });
        }
        Ok(())
    }
}

/// Host reply for an `IndexedDB` operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum IdbReply {
    /// Database opened or upgraded successfully.
    Opened {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Current persisted schema version.
        version: u64,
        /// Sorted list of object store names currently present in the database.
        object_stores: Vec<String>,
    },
    /// Record inserted or updated.
    PutOk {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// `true` if a new record was created, `false` if an existing key was overwritten.
        created: bool,
    },
    /// Result of [`IdbGetRecord`].
    Record {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// `true` when the key existed.
        found: bool,
        /// Value bytes (empty when `found == false`).
        #[serde(with = "crate::wire_bytes")]
        value: Vec<u8>,
    },
    /// Result of [`IdbDeleteRecord`].
    Deleted {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// `true` if the key existed and was removed.
        existed: bool,
    },
    /// Result of [`IdbClearStore`].
    Cleared {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Number of records removed.
        removed_count: u64,
    },
    /// Result of [`IdbListKeys`].
    Keys {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Lexicographically ordered matching keys.
        keys: Vec<Vec<u8>>,
        /// `true` if additional matching keys existed beyond `limit`.
        truncated: bool,
    },
    /// Operation failed with a structured [`StorageErrorCode`].
    Error {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Typed error classification.
        code: StorageErrorCode,
        /// Human-readable ASCII diagnostic.
        message: String,
    },
}

impl IdbReply {
    /// Returns the correlation `request_id` carried by this reply.
    pub const fn request_id(&self) -> u64 {
        match self {
            Self::Opened { request_id, .. }
            | Self::PutOk { request_id, .. }
            | Self::Record { request_id, .. }
            | Self::Deleted { request_id, .. }
            | Self::Cleared { request_id, .. }
            | Self::Keys { request_id, .. }
            | Self::Error { request_id, .. } => *request_id,
        }
    }

    /// Returns the originating `page_id` carried by this reply.
    pub const fn page_id(&self) -> u64 {
        match self {
            Self::Opened { page_id, .. }
            | Self::PutOk { page_id, .. }
            | Self::Record { page_id, .. }
            | Self::Deleted { page_id, .. }
            | Self::Cleared { page_id, .. }
            | Self::Keys { page_id, .. }
            | Self::Error { page_id, .. } => *page_id,
        }
    }
}

impl Phase2Validate for IdbReply {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("idb_reply.request_id", self.request_id())?;
        check_non_zero("idb_reply.page_id", self.page_id())?;
        match self {
            Self::Opened {
                version,
                object_stores,
                ..
            } => {
                if *version == 0 {
                    return Err(Phase2ValidationError::OutOfRange {
                        field: "idb_reply.version",
                        value: 0,
                        min: 1,
                        max: u64::MAX,
                    });
                }
                if object_stores.len() > MAX_IDB_STORES_PER_OPEN {
                    return Err(Phase2ValidationError::LengthExceeded {
                        field: "idb_reply.object_stores",
                        len: object_stores.len(),
                        max: MAX_IDB_STORES_PER_OPEN,
                    });
                }
                for store in object_stores {
                    check_non_empty_str(
                        "idb_reply.object_stores[]",
                        store,
                        MAX_STORAGE_STORE_NAME_BYTES,
                    )?;
                }
            }
            Self::Record { found, value, .. } => {
                if !*found && !value.is_empty() {
                    return Err(Phase2ValidationError::InvalidFormat {
                        field: "idb_reply.value",
                        reason: "non-empty value when found is false",
                    });
                }
                check_bounded_bytes("idb_reply.value", value, MAX_STORAGE_VALUE_BYTES)?;
            }
            Self::Keys { keys, .. } => {
                if keys.len() > MAX_IDB_LIST_KEYS_LIMIT as usize {
                    return Err(Phase2ValidationError::LengthExceeded {
                        field: "idb_reply.keys",
                        len: keys.len(),
                        max: MAX_IDB_LIST_KEYS_LIMIT as usize,
                    });
                }
                for key in keys {
                    check_non_empty_bytes("idb_reply.keys[]", key, MAX_STORAGE_KEY_BYTES)?;
                }
            }
            Self::Error { message, .. } => {
                check_non_empty_str("idb_reply.message", message, MAX_ERROR_BYTES)?;
            }
            Self::PutOk { .. } | Self::Deleted { .. } | Self::Cleared { .. } => {}
        }
        Ok(())
    }
}

/// Persistent origin-scoped `localStorage` request from Process 2 to Process 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum LocalStorageRequest {
    /// Reads one key from origin `localStorage`.
    Get {
        /// Request ID.
        request_id: u64,
        /// Page ID.
        page_id: u64,
        /// Storage origin.
        origin: StorageOriginKey,
        /// Key string.
        key: String,
    },
    /// Inserts or updates one key/value pair in origin `localStorage`.
    Set {
        /// Request ID.
        request_id: u64,
        /// Page ID.
        page_id: u64,
        /// Storage origin.
        origin: StorageOriginKey,
        /// Key string.
        key: String,
        /// Value string.
        value: String,
    },
    /// Removes one key from origin `localStorage`.
    Remove {
        /// Request ID.
        request_id: u64,
        /// Page ID.
        page_id: u64,
        /// Storage origin.
        origin: StorageOriginKey,
        /// Key string.
        key: String,
    },
    /// Clears all entries in origin `localStorage`.
    Clear {
        /// Request ID.
        request_id: u64,
        /// Page ID.
        page_id: u64,
        /// Storage origin.
        origin: StorageOriginKey,
    },
    /// Loads a full snapshot of all persisted key/value pairs for an origin.
    LoadSnapshot {
        /// Request ID.
        request_id: u64,
        /// Page ID.
        page_id: u64,
        /// Storage origin.
        origin: StorageOriginKey,
    },
}

impl LocalStorageRequest {
    /// Returns the request ID.
    pub const fn request_id(&self) -> u64 {
        match self {
            Self::Get { request_id, .. }
            | Self::Set { request_id, .. }
            | Self::Remove { request_id, .. }
            | Self::Clear { request_id, .. }
            | Self::LoadSnapshot { request_id, .. } => *request_id,
        }
    }

    /// Returns the page ID.
    pub const fn page_id(&self) -> u64 {
        match self {
            Self::Get { page_id, .. }
            | Self::Set { page_id, .. }
            | Self::Remove { page_id, .. }
            | Self::Clear { page_id, .. }
            | Self::LoadSnapshot { page_id, .. } => *page_id,
        }
    }

    /// Returns the storage origin.
    pub const fn origin(&self) -> &StorageOriginKey {
        match self {
            Self::Get { origin, .. }
            | Self::Set { origin, .. }
            | Self::Remove { origin, .. }
            | Self::Clear { origin, .. }
            | Self::LoadSnapshot { origin, .. } => origin,
        }
    }
}

impl Phase2Validate for LocalStorageRequest {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("local_storage.request_id", self.request_id())?;
        check_non_zero("local_storage.page_id", self.page_id())?;
        self.origin().validate()?;
        match self {
            Self::Get { key, .. } | Self::Remove { key, .. } => {
                check_bounded_str("local_storage.key", key, MAX_LOCAL_STORAGE_KEY_BYTES)?;
            }
            Self::Set { key, value, .. } => {
                check_bounded_str("local_storage.key", key, MAX_LOCAL_STORAGE_KEY_BYTES)?;
                check_bounded_str("local_storage.value", value, MAX_LOCAL_STORAGE_VALUE_BYTES)?;
            }
            Self::Clear { .. } | Self::LoadSnapshot { .. } => {}
        }
        Ok(())
    }
}

/// Host reply for a `localStorage` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum LocalStorageReply {
    /// Result of [`LocalStorageRequest::Get`].
    Value {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// `true` when the key exists.
        found: bool,
        /// Value string (empty when `found == false`).
        value: String,
    },
    /// Result of [`LocalStorageRequest::Set`].
    Updated {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Total persisted `localStorage` byte usage for this origin.
        total_bytes: u64,
    },
    /// Result of [`LocalStorageRequest::Remove`].
    Removed {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// `true` when the key existed and was removed.
        existed: bool,
    },
    /// Result of [`LocalStorageRequest::Clear`].
    Cleared {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Number of keys removed.
        removed_count: u64,
    },
    /// Result of [`LocalStorageRequest::LoadSnapshot`].
    Snapshot {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Sorted key/value pairs belonging to this origin.
        entries: Vec<(String, String)>,
    },
    /// Operation failed.
    Error {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Typed error classification.
        code: StorageErrorCode,
        /// Human-readable ASCII diagnostic.
        message: String,
    },
}

impl LocalStorageReply {
    /// Returns the correlation `request_id`.
    pub const fn request_id(&self) -> u64 {
        match self {
            Self::Value { request_id, .. }
            | Self::Updated { request_id, .. }
            | Self::Removed { request_id, .. }
            | Self::Cleared { request_id, .. }
            | Self::Snapshot { request_id, .. }
            | Self::Error { request_id, .. } => *request_id,
        }
    }

    /// Returns the originating `page_id`.
    pub const fn page_id(&self) -> u64 {
        match self {
            Self::Value { page_id, .. }
            | Self::Updated { page_id, .. }
            | Self::Removed { page_id, .. }
            | Self::Cleared { page_id, .. }
            | Self::Snapshot { page_id, .. }
            | Self::Error { page_id, .. } => *page_id,
        }
    }
}

impl Phase2Validate for LocalStorageReply {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("local_storage_reply.request_id", self.request_id())?;
        check_non_zero("local_storage_reply.page_id", self.page_id())?;
        match self {
            Self::Value { found, value, .. } => {
                if !*found && !value.is_empty() {
                    return Err(Phase2ValidationError::InvalidFormat {
                        field: "local_storage_reply.value",
                        reason: "non-empty value when found is false",
                    });
                }
                check_bounded_str(
                    "local_storage_reply.value",
                    value,
                    MAX_LOCAL_STORAGE_VALUE_BYTES,
                )?;
            }
            Self::Snapshot { entries, .. } => {
                if entries.len() > MAX_LOCAL_STORAGE_SNAPSHOT_ENTRIES {
                    return Err(Phase2ValidationError::LengthExceeded {
                        field: "local_storage_reply.entries",
                        len: entries.len(),
                        max: MAX_LOCAL_STORAGE_SNAPSHOT_ENTRIES,
                    });
                }
                for (k, v) in entries {
                    check_bounded_str(
                        "local_storage_reply.entries[].key",
                        k,
                        MAX_LOCAL_STORAGE_KEY_BYTES,
                    )?;
                    check_bounded_str(
                        "local_storage_reply.entries[].value",
                        v,
                        MAX_LOCAL_STORAGE_VALUE_BYTES,
                    )?;
                }
            }
            Self::Error { message, .. } => {
                check_non_empty_str("local_storage_reply.message", message, MAX_ERROR_BYTES)?;
            }
            Self::Updated { .. } | Self::Removed { .. } | Self::Cleared { .. } => {}
        }
        Ok(())
    }
}

// ============================================================================
// 2. ServiceWorker IPC Protocol
// ============================================================================

/// `ServiceWorker` update-via-cache mode per W3C `ServiceWorkerUpdateViaCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SwUpdateViaCache {
    /// Only imported scripts use HTTP cache (spec default).
    #[default]
    Imports,
    /// Both top-level and imported scripts use HTTP cache.
    All,
    /// Never consult HTTP cache when checking for updates.
    None,
}

/// Lifecycle state of a registered `ServiceWorker`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SwLifecycleState {
    /// Installing event in progress.
    Installing,
    /// Installed and waiting for activation.
    Installed,
    /// Activate event in progress.
    Activating,
    /// Active and eligible to intercept same-origin fetches.
    Activated,
    /// Replaced or unregistered.
    Redundant,
}

/// Persisted `ServiceWorker` registration summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwRegistrationRecord {
    /// Host-assigned non-zero registration identifier.
    pub registration_id: u64,
    /// Owning origin.
    pub origin: StorageOriginKey,
    /// Canonical scope URL prefix belonging to `origin`.
    pub scope: String,
    /// Script URL belonging to `origin`.
    pub script_url: String,
    /// Current lifecycle state.
    pub state: SwLifecycleState,
    /// Monotonic update generation (`>= 1`).
    pub version: u64,
    /// Update cache policy.
    pub update_via_cache: SwUpdateViaCache,
}

impl Phase2Validate for SwRegistrationRecord {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("sw_registration.registration_id", self.registration_id)?;
        self.origin.validate()?;
        validate_same_origin_url(
            "sw_registration.scope",
            &self.scope,
            MAX_SW_SCOPE_BYTES,
            &self.origin,
        )?;
        validate_same_origin_url(
            "sw_registration.script_url",
            &self.script_url,
            MAX_SW_SCRIPT_URL_BYTES,
            &self.origin,
        )?;
        if self.version == 0 {
            return Err(Phase2ValidationError::OutOfRange {
                field: "sw_registration.version",
                value: 0,
                min: 1,
                max: u64::MAX,
            });
        }
        Ok(())
    }
}

fn validate_same_origin_url(
    field: &'static str,
    url: &str,
    max_len: usize,
    expected_origin: &StorageOriginKey,
) -> Result<(), Phase2ValidationError> {
    check_non_empty_str(field, url, max_len)?;
    if url.bytes().any(|b| b.is_ascii_control() || b == b' ') {
        return Err(Phase2ValidationError::InvalidFormat {
            field,
            reason: "URL must not contain ASCII control characters or spaces",
        });
    }
    let parsed_origin = StorageOriginKey::from_url_str(url)?;
    if &parsed_origin != expected_origin {
        return Err(Phase2ValidationError::InvalidFormat {
            field,
            reason: "URL origin does not match declared origin",
        });
    }
    Ok(())
}

/// Error codes returned in [`SwReply::Error`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SwErrorCode {
    /// Scope or script URL violated same-origin security policy.
    CrossOriginDenied,
    /// Registration identifier was not found or belongs to another origin.
    RegistrationNotFound,
    /// Registration table reached its configured capacity.
    LimitExceeded,
    /// Worker is not active or cannot accept messages/fetches in its current state.
    InvalidLifecycleState,
    /// Persistence error while recording registration state.
    PersistenceIo,
    /// Malformed request.
    InvalidRequest,
}

/// Registers or updates a `ServiceWorker` for a same-origin scope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwRegister {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Originating page ID.
    pub page_id: u64,
    /// Owning origin.
    pub origin: StorageOriginKey,
    /// Same-origin scope URL.
    pub scope: String,
    /// Same-origin worker script URL.
    pub script_url: String,
    /// Update cache policy.
    pub update_via_cache: SwUpdateViaCache,
}

impl Phase2Validate for SwRegister {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("sw_register.request_id", self.request_id)?;
        check_non_zero("sw_register.page_id", self.page_id)?;
        self.origin.validate()?;
        validate_same_origin_url(
            "sw_register.scope",
            &self.scope,
            MAX_SW_SCOPE_BYTES,
            &self.origin,
        )?;
        validate_same_origin_url(
            "sw_register.script_url",
            &self.script_url,
            MAX_SW_SCRIPT_URL_BYTES,
            &self.origin,
        )?;
        Ok(())
    }
}

/// Unregisters a `ServiceWorker` scope within `origin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwUnregister {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Originating page ID.
    pub page_id: u64,
    /// Owning origin.
    pub origin: StorageOriginKey,
    /// Scope URL to unregister.
    pub scope: String,
}

impl Phase2Validate for SwUnregister {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("sw_unregister.request_id", self.request_id)?;
        check_non_zero("sw_unregister.page_id", self.page_id)?;
        self.origin.validate()?;
        validate_same_origin_url(
            "sw_unregister.scope",
            &self.scope,
            MAX_SW_SCOPE_BYTES,
            &self.origin,
        )?;
        Ok(())
    }
}

/// Looks up the longest-matching `ServiceWorker` registration for `document_url` within `origin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwLookup {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Originating page ID.
    pub page_id: u64,
    /// Owning origin.
    pub origin: StorageOriginKey,
    /// Document or resource URL to match against registered scopes.
    pub document_url: String,
}

impl Phase2Validate for SwLookup {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("sw_lookup.request_id", self.request_id)?;
        check_non_zero("sw_lookup.page_id", self.page_id)?;
        self.origin.validate()?;
        validate_same_origin_url(
            "sw_lookup.document_url",
            &self.document_url,
            MAX_SW_SCOPE_BYTES,
            &self.origin,
        )?;
        Ok(())
    }
}

/// Posts a bounded binary message to an active `ServiceWorker` registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwPostMessage {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Originating page ID.
    pub page_id: u64,
    /// Caller origin (must match the registration's origin).
    pub origin: StorageOriginKey,
    /// Target registration identifier.
    pub registration_id: u64,
    /// Serialized message payload (`<= MAX_SW_MESSAGE_BYTES`).
    #[serde(with = "crate::wire_bytes")]
    pub payload: Vec<u8>,
}

impl Phase2Validate for SwPostMessage {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("sw_post_message.request_id", self.request_id)?;
        check_non_zero("sw_post_message.page_id", self.page_id)?;
        self.origin.validate()?;
        check_non_zero("sw_post_message.registration_id", self.registration_id)?;
        check_bounded_bytes(
            "sw_post_message.payload",
            &self.payload,
            MAX_SW_MESSAGE_BYTES,
        )?;
        Ok(())
    }
}

/// Offers a fetch request to a `ServiceWorker` registration; unintercepted requests fall back
/// to Process-1 Zenwave `NetworkBroker` (Process 2 never obtains direct network access).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwFetchIntercept {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Originating page ID.
    pub page_id: u64,
    /// Caller origin (must match the registration's origin).
    pub origin: StorageOriginKey,
    /// Controlling registration identifier.
    pub registration_id: u64,
    /// Non-zero fetch correlation identifier.
    pub fetch_id: u64,
    /// HTTP method token (`1..=MAX_SW_FETCH_METHOD_BYTES`).
    pub method: String,
    /// Target `http://`, `https://`, or `monel://` URL.
    pub url: String,
    /// Bounded HTTP request headers.
    pub headers: Vec<(String, String)>,
    /// Bounded request body bytes (`<= MAX_SW_FETCH_BODY_BYTES`).
    #[serde(with = "crate::wire_bytes")]
    pub body: Vec<u8>,
}

impl Phase2Validate for SwFetchIntercept {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("sw_fetch_intercept.request_id", self.request_id)?;
        check_non_zero("sw_fetch_intercept.page_id", self.page_id)?;
        self.origin.validate()?;
        check_non_zero("sw_fetch_intercept.registration_id", self.registration_id)?;
        check_non_zero("sw_fetch_intercept.fetch_id", self.fetch_id)?;
        check_non_empty_str(
            "sw_fetch_intercept.method",
            &self.method,
            MAX_SW_FETCH_METHOD_BYTES,
        )?;
        if !self.method.bytes().all(is_http_token_byte) {
            return Err(Phase2ValidationError::InvalidFormat {
                field: "sw_fetch_intercept.method",
                reason: "method must be a valid HTTP token",
            });
        }
        check_non_empty_str("sw_fetch_intercept.url", &self.url, MAX_URL_BYTES)?;
        let _ = StorageOriginKey::from_url_str(&self.url)?;
        validate_headers("sw_fetch_intercept.headers", &self.headers)?;
        check_bounded_bytes(
            "sw_fetch_intercept.body",
            &self.body,
            MAX_SW_FETCH_BODY_BYTES,
        )?;
        Ok(())
    }
}

/// Disposition returned by [`SwReply::FetchResult`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "disposition", deny_unknown_fields)]
pub enum SwFetchDisposition {
    /// The `ServiceWorker` synthesized or cached a bounded HTTP response.
    HandledByWorker {
        /// HTTP status code (`100..=599`).
        status: u16,
        /// Response headers.
        headers: Vec<(String, String)>,
        /// Response body bytes (`<= MAX_SW_FETCH_BODY_BYTES`).
        #[serde(with = "crate::wire_bytes")]
        body: Vec<u8>,
    },
    /// The `ServiceWorker` declined interception; Process 1 must execute via Zenwave `NetworkBroker`.
    FallbackToZenwaveNetwork,
}

impl Phase2Validate for SwFetchDisposition {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        match self {
            Self::HandledByWorker {
                status,
                headers,
                body,
            } => {
                if !(100..=599).contains(status) {
                    return Err(Phase2ValidationError::OutOfRange {
                        field: "sw_fetch_disposition.status",
                        value: u64::from(*status),
                        min: 100,
                        max: 599,
                    });
                }
                validate_headers("sw_fetch_disposition.headers", headers)?;
                check_bounded_bytes("sw_fetch_disposition.body", body, MAX_SW_FETCH_BODY_BYTES)?;
            }
            Self::FallbackToZenwaveNetwork => {}
        }
        Ok(())
    }
}

/// Host reply for a `ServiceWorker` operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum SwReply {
    /// Registration created or updated.
    Registered {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Persisted registration state.
        registration: SwRegistrationRecord,
    },
    /// Unregister completed.
    Unregistered {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// `true` if a registration existed and was removed.
        removed: bool,
    },
    /// Scope lookup result.
    LookupResult {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Longest matching active registration, if any.
        registration: Option<SwRegistrationRecord>,
    },
    /// `postMessage` accepted and queued for the worker.
    MessageQueued {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Target registration ID.
        registration_id: u64,
        /// Monotonic message sequence number for this registration.
        delivered_sequence: u64,
    },
    /// Result of [`SwFetchIntercept`].
    FetchResult {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Matching fetch ID.
        fetch_id: u64,
        /// Intercept response or explicit fallback to Zenwave.
        disposition: SwFetchDisposition,
    },
    /// Operation failed.
    Error {
        /// Matching request ID.
        request_id: u64,
        /// Originating page ID.
        page_id: u64,
        /// Typed error classification.
        code: SwErrorCode,
        /// Human-readable ASCII diagnostic.
        message: String,
    },
}

impl SwReply {
    /// Returns the correlation `request_id`.
    pub const fn request_id(&self) -> u64 {
        match self {
            Self::Registered { request_id, .. }
            | Self::Unregistered { request_id, .. }
            | Self::LookupResult { request_id, .. }
            | Self::MessageQueued { request_id, .. }
            | Self::FetchResult { request_id, .. }
            | Self::Error { request_id, .. } => *request_id,
        }
    }

    /// Returns the originating `page_id`.
    pub const fn page_id(&self) -> u64 {
        match self {
            Self::Registered { page_id, .. }
            | Self::Unregistered { page_id, .. }
            | Self::LookupResult { page_id, .. }
            | Self::MessageQueued { page_id, .. }
            | Self::FetchResult { page_id, .. }
            | Self::Error { page_id, .. } => *page_id,
        }
    }
}

impl Phase2Validate for SwReply {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("sw_reply.request_id", self.request_id())?;
        check_non_zero("sw_reply.page_id", self.page_id())?;
        match self {
            Self::Registered { registration, .. } => registration.validate()?,
            Self::LookupResult {
                registration: Some(reg),
                ..
            } => reg.validate()?,
            Self::MessageQueued {
                registration_id,
                delivered_sequence,
                ..
            } => {
                check_non_zero("sw_reply.registration_id", *registration_id)?;
                check_non_zero("sw_reply.delivered_sequence", *delivered_sequence)?;
            }
            Self::FetchResult {
                fetch_id,
                disposition,
                ..
            } => {
                check_non_zero("sw_reply.fetch_id", *fetch_id)?;
                disposition.validate()?;
            }
            Self::Error { message, .. } => {
                check_non_empty_str("sw_reply.message", message, MAX_ERROR_BYTES)?;
            }
            Self::Unregistered { .. }
            | Self::LookupResult {
                registration: None, ..
            } => {}
        }
        Ok(())
    }
}

// ============================================================================
// 3. WebGL / WebGPU (Gpu3d) IPC Protocol (Zero Raw Pointers / Handles)
// ============================================================================

/// Requested 3D graphics API flavor for a `Gpu3d` context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Gpu3dApiKind {
    /// WebGL 2.0 compatible context translated onto `wgpu`.
    WebGl2,
    /// Native WebGPU context executed directly on `wgpu`.
    WebGpu,
}

/// Error codes returned in [`Gpu3dReply::Error`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Gpu3dErrorCode {
    /// Context ID already exists.
    DuplicateContext,
    /// Context ID was not found.
    UnknownContext,
    /// Caller page does not own the target context.
    CrossPageDenied,
    /// Per-page or global context cap exceeded.
    ContextLimitExceeded,
    /// Non-monotonic submission or frame generation counter.
    StaleCounter,
    /// Invalid command, shader, or resource reference rejected by the `wgpu` backend.
    ExecutionFailed,
    /// No `Gpu3d` execution backend is attached to the broker.
    BackendUnavailable,
}

/// Creates a bounded offscreen `WebGL2` or `WebGPU` context in Process 1.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gpu3dCreateContext {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Non-zero logical context identifier (never a pointer or OS handle).
    pub context_id: u64,
    /// API flavor (`WebGl2` or `WebGpu`).
    pub api: Gpu3dApiKind,
    /// Offscreen width in pixels (`1..=MAX_GPU3D_DIMENSION`).
    pub width: u32,
    /// Offscreen height in pixels (`1..=MAX_GPU3D_DIMENSION`).
    pub height: u32,
    /// Whether the color target includes an alpha channel.
    pub alpha: bool,
    /// Whether a depth attachment is requested.
    pub depth: bool,
    /// Whether a stencil attachment is requested.
    pub stencil: bool,
    /// Whether multisample antialiasing is requested.
    pub antialias: bool,
}

impl Phase2Validate for Gpu3dCreateContext {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("gpu3d_create_context.request_id", self.request_id)?;
        check_non_zero("gpu3d_create_context.page_id", self.page_id)?;
        check_non_zero("gpu3d_create_context.context_id", self.context_id)?;
        if self.width == 0
            || self.height == 0
            || self.width > MAX_GPU3D_DIMENSION
            || self.height > MAX_GPU3D_DIMENSION
        {
            return Err(Phase2ValidationError::InvalidDimensions {
                field: "gpu3d_create_context",
                width: self.width,
                height: self.height,
                max: MAX_GPU3D_DIMENSION,
            });
        }
        Ok(())
    }
}

/// Destroys a `Gpu3d` context and releases all host-side `wgpu` resources owned by it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gpu3dDestroyContext {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Context ID to destroy.
    pub context_id: u64,
}

impl Phase2Validate for Gpu3dDestroyContext {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("gpu3d_destroy_context.request_id", self.request_id)?;
        check_non_zero("gpu3d_destroy_context.page_id", self.page_id)?;
        check_non_zero("gpu3d_destroy_context.context_id", self.context_id)?;
        Ok(())
    }
}

/// Typed, bounded `Gpu3d` command referencing only logical `u64` resource IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum Gpu3dCommand {
    /// Allocates a logical GPU buffer inside the context.
    CreateBuffer {
        /// Non-zero buffer ID unique within the context.
        buffer_id: u64,
        /// Byte size (`1..=MAX_GPU3D_BUFFER_ALLOC_BYTES`).
        size: u64,
        /// Bitmask of WebGPU buffer usage flags (non-zero).
        usage_bits: u32,
        /// Optional debug label (`<= MAX_GPU3D_LABEL_BYTES`).
        label: String,
    },
    /// Writes bounded bytes into a previously created logical GPU buffer.
    WriteBuffer {
        /// Target buffer ID.
        buffer_id: u64,
        /// Byte offset within the buffer.
        offset: u64,
        /// Inline byte payload.
        #[serde(with = "crate::wire_bytes")]
        data: Vec<u8>,
    },
    /// Destroys a logical GPU buffer.
    DestroyBuffer {
        /// Target buffer ID.
        buffer_id: u64,
    },
    /// Compiles a validated WGSL shader module.
    CreateShaderModule {
        /// Non-zero shader module ID.
        shader_id: u64,
        /// UTF-8 WGSL source (`1..=MAX_GPU3D_SHADER_SOURCE_BYTES`).
        wgsl_source: String,
        /// Optional debug label (`<= MAX_GPU3D_LABEL_BYTES`).
        label: String,
    },
    /// Destroys a compiled shader module.
    DestroyShaderModule {
        /// Target shader module ID.
        shader_id: u64,
    },
    /// Creates a render pipeline from compiled vertex and fragment shaders.
    CreateRenderPipeline {
        /// Non-zero pipeline ID.
        pipeline_id: u64,
        /// Vertex shader ID.
        vertex_shader_id: u64,
        /// Fragment shader ID.
        fragment_shader_id: u64,
        /// Vertex entry-point function name.
        vertex_entry: String,
        /// Fragment entry-point function name.
        fragment_entry: String,
    },
    /// Creates a compute pipeline from a compiled compute shader.
    CreateComputePipeline {
        /// Non-zero pipeline ID.
        pipeline_id: u64,
        /// Compute shader ID.
        compute_shader_id: u64,
        /// Compute entry-point function name.
        entry_point: String,
    },
    /// Destroys a render or compute pipeline.
    DestroyPipeline {
        /// Target pipeline ID.
        pipeline_id: u64,
    },
    /// Executes a render pass clearing the offscreen target and drawing vertices.
    RenderPass {
        /// Bound render pipeline ID.
        pipeline_id: u64,
        /// Clear color in normalized `[0.0, 1.0]` RGBA.
        clear_rgba: [f32; 4],
        /// Optional vertex buffer ID.
        vertex_buffer_id: Option<u64>,
        /// Number of vertices to draw (`1..=1_000_000`).
        vertex_count: u32,
        /// Number of instances to draw (`1..=65_535`).
        instance_count: u32,
    },
    /// Dispatches a compute pass with bounded workgroup dimensions.
    ComputePass {
        /// Bound compute pipeline ID.
        pipeline_id: u64,
        /// Workgroup counts `[x, y, z]`, each `1..=MAX_GPU3D_WORKGROUPS_PER_DIM`.
        workgroups: [u32; 3],
    },
    /// Resizes the offscreen render target.
    ResizeSurface {
        /// New width (`1..=MAX_GPU3D_DIMENSION`).
        width: u32,
        /// New height (`1..=MAX_GPU3D_DIMENSION`).
        height: u32,
    },
}

impl Gpu3dCommand {
    fn inline_payload_bytes(&self) -> usize {
        match self {
            Self::CreateBuffer { label, .. } => label.len(),
            Self::WriteBuffer { data, .. } => data.len(),
            Self::CreateShaderModule {
                wgsl_source, label, ..
            } => wgsl_source.len().saturating_add(label.len()),
            Self::CreateRenderPipeline {
                vertex_entry,
                fragment_entry,
                ..
            } => vertex_entry.len().saturating_add(fragment_entry.len()),
            Self::CreateComputePipeline { entry_point, .. } => entry_point.len(),
            Self::DestroyBuffer { .. }
            | Self::DestroyShaderModule { .. }
            | Self::DestroyPipeline { .. }
            | Self::RenderPass { .. }
            | Self::ComputePass { .. }
            | Self::ResizeSurface { .. } => 0,
        }
    }
}

fn validate_gpu3d_render_pass(
    pipeline_id: u64,
    clear_rgba: &[f32; 4],
    vertex_buffer_id: Option<u64>,
    vertex_count: u32,
    instance_count: u32,
) -> Result<(), Phase2ValidationError> {
    check_non_zero("gpu3d.render_pass.pipeline_id", pipeline_id)?;
    for channel in clear_rgba {
        if !channel.is_finite() || !(0.0..=1.0).contains(channel) {
            return Err(Phase2ValidationError::InvalidFloat {
                field: "gpu3d.render_pass.clear_rgba",
            });
        }
    }
    if let Some(vb) = vertex_buffer_id {
        check_non_zero("gpu3d.render_pass.vertex_buffer_id", vb)?;
    }
    if vertex_count == 0 || vertex_count > 1_000_000 {
        return Err(Phase2ValidationError::OutOfRange {
            field: "gpu3d.render_pass.vertex_count",
            value: u64::from(vertex_count),
            min: 1,
            max: 1_000_000,
        });
    }
    if instance_count == 0 || instance_count > 65_535 {
        return Err(Phase2ValidationError::OutOfRange {
            field: "gpu3d.render_pass.instance_count",
            value: u64::from(instance_count),
            min: 1,
            max: 65_535,
        });
    }
    Ok(())
}

fn validate_gpu3d_buffer_op(cmd: &Gpu3dCommand) -> Result<(), Phase2ValidationError> {
    match cmd {
        Gpu3dCommand::CreateBuffer {
            buffer_id,
            size,
            usage_bits,
            label,
        } => {
            check_non_zero("gpu3d.create_buffer.buffer_id", *buffer_id)?;
            if *size == 0 || *size > MAX_GPU3D_BUFFER_ALLOC_BYTES {
                return Err(Phase2ValidationError::OutOfRange {
                    field: "gpu3d.create_buffer.size",
                    value: *size,
                    min: 1,
                    max: MAX_GPU3D_BUFFER_ALLOC_BYTES,
                });
            }
            if *usage_bits == 0 {
                return Err(Phase2ValidationError::OutOfRange {
                    field: "gpu3d.create_buffer.usage_bits",
                    value: 0,
                    min: 1,
                    max: u64::from(u32::MAX),
                });
            }
            check_bounded_str("gpu3d.create_buffer.label", label, MAX_GPU3D_LABEL_BYTES)?;
        }
        Gpu3dCommand::WriteBuffer {
            buffer_id,
            offset,
            data,
        } => {
            check_non_zero("gpu3d.write_buffer.buffer_id", *buffer_id)?;
            check_non_empty_bytes(
                "gpu3d.write_buffer.data",
                data,
                MAX_GPU3D_COMMAND_PAYLOAD_BYTES,
            )?;
            let end =
                offset
                    .checked_add(data.len() as u64)
                    .ok_or(Phase2ValidationError::OutOfRange {
                        field: "gpu3d.write_buffer.offset",
                        value: *offset,
                        min: 0,
                        max: MAX_GPU3D_BUFFER_ALLOC_BYTES,
                    })?;
            if end > MAX_GPU3D_BUFFER_ALLOC_BYTES {
                return Err(Phase2ValidationError::OutOfRange {
                    field: "gpu3d.write_buffer.end",
                    value: end,
                    min: 1,
                    max: MAX_GPU3D_BUFFER_ALLOC_BYTES,
                });
            }
        }
        Gpu3dCommand::DestroyBuffer { buffer_id } => {
            check_non_zero("gpu3d.destroy_buffer.buffer_id", *buffer_id)?;
        }
        _ => {}
    }
    Ok(())
}

impl Phase2Validate for Gpu3dCommand {
    #[allow(clippy::too_many_lines)]
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        match self {
            Self::CreateBuffer { .. } | Self::WriteBuffer { .. } | Self::DestroyBuffer { .. } => {
                validate_gpu3d_buffer_op(self)?;
            }
            Self::CreateShaderModule {
                shader_id,
                wgsl_source,
                label,
            } => {
                check_non_zero("gpu3d.create_shader_module.shader_id", *shader_id)?;
                check_non_empty_str(
                    "gpu3d.create_shader_module.wgsl_source",
                    wgsl_source,
                    MAX_GPU3D_SHADER_SOURCE_BYTES,
                )?;
                check_bounded_str(
                    "gpu3d.create_shader_module.label",
                    label,
                    MAX_GPU3D_LABEL_BYTES,
                )?;
            }
            Self::DestroyShaderModule { shader_id } => {
                check_non_zero("gpu3d.destroy_shader_module.shader_id", *shader_id)?;
            }
            Self::CreateRenderPipeline {
                pipeline_id,
                vertex_shader_id,
                fragment_shader_id,
                vertex_entry,
                fragment_entry,
            } => {
                check_non_zero("gpu3d.create_render_pipeline.pipeline_id", *pipeline_id)?;
                check_non_zero(
                    "gpu3d.create_render_pipeline.vertex_shader_id",
                    *vertex_shader_id,
                )?;
                check_non_zero(
                    "gpu3d.create_render_pipeline.fragment_shader_id",
                    *fragment_shader_id,
                )?;
                check_non_empty_str(
                    "gpu3d.create_render_pipeline.vertex_entry",
                    vertex_entry,
                    MAX_GPU3D_LABEL_BYTES,
                )?;
                check_non_empty_str(
                    "gpu3d.create_render_pipeline.fragment_entry",
                    fragment_entry,
                    MAX_GPU3D_LABEL_BYTES,
                )?;
            }
            Self::CreateComputePipeline {
                pipeline_id,
                compute_shader_id,
                entry_point,
            } => {
                check_non_zero("gpu3d.create_compute_pipeline.pipeline_id", *pipeline_id)?;
                check_non_zero(
                    "gpu3d.create_compute_pipeline.compute_shader_id",
                    *compute_shader_id,
                )?;
                check_non_empty_str(
                    "gpu3d.create_compute_pipeline.entry_point",
                    entry_point,
                    MAX_GPU3D_LABEL_BYTES,
                )?;
            }
            Self::DestroyPipeline { pipeline_id } => {
                check_non_zero("gpu3d.destroy_pipeline.pipeline_id", *pipeline_id)?;
            }
            Self::RenderPass {
                pipeline_id,
                clear_rgba,
                vertex_buffer_id,
                vertex_count,
                instance_count,
            } => {
                validate_gpu3d_render_pass(
                    *pipeline_id,
                    clear_rgba,
                    *vertex_buffer_id,
                    *vertex_count,
                    *instance_count,
                )?;
            }
            Self::ComputePass {
                pipeline_id,
                workgroups,
            } => {
                check_non_zero("gpu3d.compute_pass.pipeline_id", *pipeline_id)?;
                for dim in workgroups {
                    if *dim == 0 || *dim > MAX_GPU3D_WORKGROUPS_PER_DIM {
                        return Err(Phase2ValidationError::OutOfRange {
                            field: "gpu3d.compute_pass.workgroups",
                            value: u64::from(*dim),
                            min: 1,
                            max: u64::from(MAX_GPU3D_WORKGROUPS_PER_DIM),
                        });
                    }
                }
            }
            Self::ResizeSurface { width, height } => {
                if *width == 0
                    || *height == 0
                    || *width > MAX_GPU3D_DIMENSION
                    || *height > MAX_GPU3D_DIMENSION
                {
                    return Err(Phase2ValidationError::InvalidDimensions {
                        field: "gpu3d.resize_surface",
                        width: *width,
                        height: *height,
                        max: MAX_GPU3D_DIMENSION,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Submits a strictly bounded batch of typed `Gpu3d` commands to an existing context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gpu3dSubmitCommands {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Target context ID.
    pub context_id: u64,
    /// Strictly increasing submission counter per context (`>= 1`).
    pub submission_id: u64,
    /// Bounded batch of commands (`1..=MAX_GPU3D_COMMANDS_PER_SUBMIT`).
    pub commands: Vec<Gpu3dCommand>,
}

impl Phase2Validate for Gpu3dSubmitCommands {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("gpu3d_submit_commands.request_id", self.request_id)?;
        check_non_zero("gpu3d_submit_commands.page_id", self.page_id)?;
        check_non_zero("gpu3d_submit_commands.context_id", self.context_id)?;
        check_non_zero("gpu3d_submit_commands.submission_id", self.submission_id)?;
        if self.commands.is_empty() {
            return Err(Phase2ValidationError::EmptyField {
                field: "gpu3d_submit_commands.commands",
            });
        }
        if self.commands.len() > MAX_GPU3D_COMMANDS_PER_SUBMIT {
            return Err(Phase2ValidationError::LengthExceeded {
                field: "gpu3d_submit_commands.commands",
                len: self.commands.len(),
                max: MAX_GPU3D_COMMANDS_PER_SUBMIT,
            });
        }
        let mut total_payload = 0usize;
        for cmd in &self.commands {
            cmd.validate()?;
            total_payload = total_payload.saturating_add(cmd.inline_payload_bytes());
            if total_payload > MAX_GPU3D_COMMAND_PAYLOAD_BYTES {
                return Err(Phase2ValidationError::LengthExceeded {
                    field: "gpu3d_submit_commands.total_payload_bytes",
                    len: total_payload,
                    max: MAX_GPU3D_COMMAND_PAYLOAD_BYTES,
                });
            }
        }
        Ok(())
    }
}

/// Presents the current offscreen render target for composition into Cherenkov.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gpu3dPresentFrame {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Target context ID.
    pub context_id: u64,
    /// Strictly increasing frame generation per context (`>= 1`).
    pub frame_generation: u64,
    /// Logical Cherenkov image identifier to receive the presented frame (`>= 1`).
    pub target_image_id: u64,
}

impl Phase2Validate for Gpu3dPresentFrame {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("gpu3d_present_frame.request_id", self.request_id)?;
        check_non_zero("gpu3d_present_frame.page_id", self.page_id)?;
        check_non_zero("gpu3d_present_frame.context_id", self.context_id)?;
        check_non_zero(
            "gpu3d_present_frame.frame_generation",
            self.frame_generation,
        )?;
        check_non_zero("gpu3d_present_frame.target_image_id", self.target_image_id)?;
        Ok(())
    }
}

/// Host reply for a `Gpu3d` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Gpu3dReply {
    /// Offscreen context initialized successfully.
    ContextCreated {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Created context ID.
        context_id: u64,
        /// Active surface width.
        width: u32,
        /// Active surface height.
        height: u32,
    },
    /// Context destroyed and resources freed.
    ContextDestroyed {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Destroyed context ID.
        context_id: u64,
    },
    /// Command batch executed cleanly.
    CommandsSubmitted {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Context ID.
        context_id: u64,
        /// Completed submission ID.
        submission_id: u64,
        /// Count of executed commands.
        executed_commands: u32,
    },
    /// Frame presented with optional bounded inline RGBA8 readback (`rgba8` empty when handed off purely host-side).
    FramePresented {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Context ID.
        context_id: u64,
        /// Presented frame generation.
        frame_generation: u64,
        /// Logical Cherenkov image ID updated by the host.
        target_image_id: u64,
        /// Presented surface width.
        width: u32,
        /// Presented surface height.
        height: u32,
        /// Optional inline RGBA8 pixel bytes (either empty or exact `width * height * 4`, bounded by [`MAX_GPU3D_PRESENT_RGBA_BYTES`]).
        #[serde(with = "crate::wire_bytes")]
        rgba8: Vec<u8>,
    },
    /// Operation failed.
    Error {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Context ID.
        context_id: u64,
        /// Typed error classification.
        code: Gpu3dErrorCode,
        /// Human-readable ASCII diagnostic.
        message: String,
    },
}

impl Gpu3dReply {
    /// Returns the correlation `request_id`.
    pub const fn request_id(&self) -> u64 {
        match self {
            Self::ContextCreated { request_id, .. }
            | Self::ContextDestroyed { request_id, .. }
            | Self::CommandsSubmitted { request_id, .. }
            | Self::FramePresented { request_id, .. }
            | Self::Error { request_id, .. } => *request_id,
        }
    }

    /// Returns the owning `page_id`.
    pub const fn page_id(&self) -> u64 {
        match self {
            Self::ContextCreated { page_id, .. }
            | Self::ContextDestroyed { page_id, .. }
            | Self::CommandsSubmitted { page_id, .. }
            | Self::FramePresented { page_id, .. }
            | Self::Error { page_id, .. } => *page_id,
        }
    }
}

impl Phase2Validate for Gpu3dReply {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("gpu3d_reply.request_id", self.request_id())?;
        check_non_zero("gpu3d_reply.page_id", self.page_id())?;
        match self {
            Self::ContextCreated {
                context_id,
                width,
                height,
                ..
            } => {
                check_non_zero("gpu3d_reply.context_id", *context_id)?;
                if *width == 0
                    || *height == 0
                    || *width > MAX_GPU3D_DIMENSION
                    || *height > MAX_GPU3D_DIMENSION
                {
                    return Err(Phase2ValidationError::InvalidDimensions {
                        field: "gpu3d_reply.context_created",
                        width: *width,
                        height: *height,
                        max: MAX_GPU3D_DIMENSION,
                    });
                }
            }
            Self::ContextDestroyed { context_id, .. } => {
                check_non_zero("gpu3d_reply.context_id", *context_id)?;
            }
            Self::CommandsSubmitted {
                context_id,
                submission_id,
                ..
            } => {
                check_non_zero("gpu3d_reply.context_id", *context_id)?;
                check_non_zero("gpu3d_reply.submission_id", *submission_id)?;
            }
            Self::FramePresented {
                context_id,
                frame_generation,
                target_image_id,
                width,
                height,
                rgba8,
                ..
            } => {
                check_non_zero("gpu3d_reply.context_id", *context_id)?;
                check_non_zero("gpu3d_reply.frame_generation", *frame_generation)?;
                check_non_zero("gpu3d_reply.target_image_id", *target_image_id)?;
                if *width == 0
                    || *height == 0
                    || *width > MAX_GPU3D_DIMENSION
                    || *height > MAX_GPU3D_DIMENSION
                {
                    return Err(Phase2ValidationError::InvalidDimensions {
                        field: "gpu3d_reply.frame_presented",
                        width: *width,
                        height: *height,
                        max: MAX_GPU3D_DIMENSION,
                    });
                }
                if !rgba8.is_empty() {
                    check_bounded_bytes("gpu3d_reply.rgba8", rgba8, MAX_GPU3D_PRESENT_RGBA_BYTES)?;
                    let expected = (*width as usize)
                        .saturating_mul(*height as usize)
                        .saturating_mul(4);
                    if rgba8.len() != expected {
                        return Err(Phase2ValidationError::ByteLengthMismatch {
                            field: "gpu3d_reply.rgba8",
                            expected,
                            actual: rgba8.len(),
                        });
                    }
                }
            }
            Self::Error {
                context_id,
                message,
                ..
            } => {
                check_non_zero("gpu3d_reply.context_id", *context_id)?;
                check_non_empty_str("gpu3d_reply.message", message, MAX_ERROR_BYTES)?;
            }
        }
        Ok(())
    }
}

// ============================================================================
// 4. WebRTC IPC Protocol (`heel::DenyAll` Intact in Process 2)
// ============================================================================

/// `RTCSdpType` per W3C WebRTC 1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RtcSdpType {
    /// Initial SDP offer.
    Offer,
    /// Provisional SDP answer.
    Pranswer,
    /// Final SDP answer.
    Answer,
    /// Rollback pending offer/pranswer to `Stable`.
    Rollback,
}

/// `RTCSignalingState` per W3C WebRTC 1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RtcSignalingState {
    /// No pending offer/answer exchange.
    Stable,
    /// Local offer applied; awaiting remote answer or rollback.
    HaveLocalOffer,
    /// Remote offer applied; awaiting local answer or rollback.
    HaveRemoteOffer,
    /// Local provisional answer applied.
    HaveLocalPranswer,
    /// Remote provisional answer applied.
    HaveRemotePranswer,
    /// Peer connection closed permanently.
    Closed,
}

/// `RTCIceConnectionState` per W3C WebRTC 1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RtcIceConnectionState {
    /// Fresh peer before ICE checks begin.
    New,
    /// ICE connectivity checks running.
    Checking,
    /// Usable candidate pair found.
    Connected,
    /// All ICE checks completed.
    Completed,
    /// Liveness checks failed temporarily.
    Disconnected,
    /// ICE connectivity failed.
    Failed,
    /// Peer closed.
    Closed,
}

/// ICE transport candidate filtering policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RtcIceTransportPolicy {
    /// Allow host, server-reflexive, and relay candidates (subject to host SSRF policy).
    #[default]
    All,
    /// Restrict to TURN relay candidates only.
    RelayOnly,
}

/// Bounded STUN/TURN server configuration entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtcIceServerConfig {
    /// One or more `stun:`, `stuns:`, `turn:`, or `turns:` URLs.
    pub urls: Vec<String>,
    /// Optional TURN username (`<= MAX_RTC_CREDENTIAL_BYTES`).
    pub username: Option<String>,
    /// Optional TURN credential (`<= MAX_RTC_CREDENTIAL_BYTES`).
    pub credential: Option<String>,
}

impl Phase2Validate for RtcIceServerConfig {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        if self.urls.is_empty() {
            return Err(Phase2ValidationError::EmptyField {
                field: "rtc_ice_server.urls",
            });
        }
        if self.urls.len() > MAX_RTC_ICE_SERVER_URLS {
            return Err(Phase2ValidationError::LengthExceeded {
                field: "rtc_ice_server.urls",
                len: self.urls.len(),
                max: MAX_RTC_ICE_SERVER_URLS,
            });
        }
        for url in &self.urls {
            check_non_empty_str("rtc_ice_server.urls[]", url, MAX_URL_BYTES)?;
            let valid_scheme = url.starts_with("stun:")
                || url.starts_with("stuns:")
                || url.starts_with("turn:")
                || url.starts_with("turns:");
            if !valid_scheme {
                return Err(Phase2ValidationError::InvalidFormat {
                    field: "rtc_ice_server.urls[]",
                    reason: "ICE server URL must use stun:, stuns:, turn:, or turns: scheme",
                });
            }
            if url.bytes().any(|b| b.is_ascii_control() || b == b' ') {
                return Err(Phase2ValidationError::InvalidFormat {
                    field: "rtc_ice_server.urls[]",
                    reason: "ICE server URL must not contain spaces or control bytes",
                });
            }
        }
        if let Some(username) = &self.username {
            check_bounded_str(
                "rtc_ice_server.username",
                username,
                MAX_RTC_CREDENTIAL_BYTES,
            )?;
        }
        if let Some(credential) = &self.credential {
            check_bounded_str(
                "rtc_ice_server.credential",
                credential,
                MAX_RTC_CREDENTIAL_BYTES,
            )?;
        }
        Ok(())
    }
}

/// Validates an SDP description string against RFC 4566/8866 structure and length bounds.
///
/// # Errors
///
/// Returns [`Phase2ValidationError`] if the SDP exceeds [`MAX_RTC_SDP_BYTES`], contains NUL
/// bytes, omits `v=0` on non-rollback descriptions, or contains malformed `<type>=<value>` lines.
pub fn validate_sdp_payload(
    field: &'static str,
    sdp_type: RtcSdpType,
    sdp: &str,
) -> Result<(), Phase2ValidationError> {
    if sdp.len() > MAX_RTC_SDP_BYTES {
        return Err(Phase2ValidationError::LengthExceeded {
            field,
            len: sdp.len(),
            max: MAX_RTC_SDP_BYTES,
        });
    }
    if sdp.as_bytes().contains(&0) {
        return Err(Phase2ValidationError::InvalidFormat {
            field,
            reason: "SDP must not contain NUL bytes",
        });
    }
    if sdp_type == RtcSdpType::Rollback {
        if !sdp.is_empty() {
            return Err(Phase2ValidationError::InvalidFormat {
                field,
                reason: "rollback SDP payload must be empty",
            });
        }
        return Ok(());
    }
    if sdp.is_empty() {
        return Err(Phase2ValidationError::EmptyField { field });
    }
    let mut saw_version = false;
    let mut line_count = 0usize;
    for raw_line in sdp.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        line_count += 1;
        let bytes = line.as_bytes();
        if bytes.len() < 2 || !bytes[0].is_ascii_lowercase() || bytes[1] != b'=' {
            return Err(Phase2ValidationError::InvalidFormat {
                field,
                reason: "SDP lines must match RFC 4566 '<lowercase-char>=<value>' syntax",
            });
        }
        if line_count == 1 {
            if line != "v=0" {
                return Err(Phase2ValidationError::InvalidFormat {
                    field,
                    reason: "SDP must begin with 'v=0'",
                });
            }
            saw_version = true;
        }
    }
    if !saw_version {
        return Err(Phase2ValidationError::InvalidFormat {
            field,
            reason: "SDP must contain a 'v=0' version line",
        });
    }
    Ok(())
}

/// Validates an ICE candidate attribute string against RFC 8839 length and format bounds.
///
/// An empty string is permitted as the standard WebRTC end-of-candidates signal.
///
/// # Errors
///
/// Returns [`Phase2ValidationError`] if the candidate exceeds [`MAX_RTC_ICE_CANDIDATE_BYTES`],
/// contains control/newline characters, or fails the `"candidate:"` prefix check.
pub fn validate_ice_candidate_payload(
    field: &'static str,
    candidate: &str,
) -> Result<(), Phase2ValidationError> {
    if candidate.len() > MAX_RTC_ICE_CANDIDATE_BYTES {
        return Err(Phase2ValidationError::LengthExceeded {
            field,
            len: candidate.len(),
            max: MAX_RTC_ICE_CANDIDATE_BYTES,
        });
    }
    if candidate.bytes().any(|b| b.is_ascii_control()) {
        return Err(Phase2ValidationError::InvalidFormat {
            field,
            reason: "ICE candidate must not contain ASCII control characters or newlines",
        });
    }
    if candidate.is_empty() {
        return Ok(());
    }
    let trimmed = candidate.strip_prefix("a=").unwrap_or(candidate);
    if !trimmed.starts_with("candidate:") {
        return Err(Phase2ValidationError::InvalidFormat {
            field,
            reason: "non-empty ICE candidate must start with 'candidate:'",
        });
    }
    let tokens: Vec<&str> = trimmed.split_ascii_whitespace().collect();
    if tokens.len() < 8 {
        return Err(Phase2ValidationError::InvalidFormat {
            field,
            reason: "ICE candidate missing required RFC 8839 fields",
        });
    }
    Ok(())
}

/// Computes the next [`RtcSignalingState`] for a local description transition.
///
/// # Errors
///
/// Returns an explanatory static reason string when the transition violates W3C WebRTC 1.0.
pub const fn transition_local_sdp(
    current: RtcSignalingState,
    sdp_type: RtcSdpType,
) -> Result<RtcSignalingState, &'static str> {
    match (current, sdp_type) {
        (RtcSignalingState::Stable | RtcSignalingState::HaveLocalOffer, RtcSdpType::Offer) => {
            Ok(RtcSignalingState::HaveLocalOffer)
        }
        (
            RtcSignalingState::HaveRemoteOffer | RtcSignalingState::HaveLocalPranswer,
            RtcSdpType::Pranswer,
        ) => Ok(RtcSignalingState::HaveLocalPranswer),
        (
            RtcSignalingState::HaveRemoteOffer | RtcSignalingState::HaveLocalPranswer,
            RtcSdpType::Answer,
        )
        | (
            RtcSignalingState::HaveLocalOffer | RtcSignalingState::HaveLocalPranswer,
            RtcSdpType::Rollback,
        ) => Ok(RtcSignalingState::Stable),
        (RtcSignalingState::Closed, _) => Err("peer connection is closed"),
        _ => Err("illegal local SDP transition for current signaling state"),
    }
}

/// Computes the next [`RtcSignalingState`] for a remote description transition.
///
/// # Errors
///
/// Returns an explanatory static reason string when the transition violates W3C WebRTC 1.0.
pub const fn transition_remote_sdp(
    current: RtcSignalingState,
    sdp_type: RtcSdpType,
) -> Result<RtcSignalingState, &'static str> {
    match (current, sdp_type) {
        (RtcSignalingState::Stable | RtcSignalingState::HaveRemoteOffer, RtcSdpType::Offer) => {
            Ok(RtcSignalingState::HaveRemoteOffer)
        }
        (
            RtcSignalingState::HaveLocalOffer | RtcSignalingState::HaveRemotePranswer,
            RtcSdpType::Pranswer,
        ) => Ok(RtcSignalingState::HaveRemotePranswer),
        (
            RtcSignalingState::HaveLocalOffer | RtcSignalingState::HaveRemotePranswer,
            RtcSdpType::Answer,
        )
        | (
            RtcSignalingState::HaveRemoteOffer | RtcSignalingState::HaveRemotePranswer,
            RtcSdpType::Rollback,
        ) => Ok(RtcSignalingState::Stable),
        (RtcSignalingState::Closed, _) => Err("peer connection is closed"),
        _ => Err("illegal remote SDP transition for current signaling state"),
    }
}

/// Error codes returned in [`RtcEvent::Error`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RtcErrorCode {
    /// Peer ID already exists.
    DuplicatePeer,
    /// Peer ID was not found or already closed.
    UnknownPeer,
    /// Caller page does not own the target peer.
    CrossPageDenied,
    /// Per-page or global peer cap exceeded.
    PeerLimitExceeded,
    /// Signaling transition or ICE ordering violated WebRTC state machine rules.
    InvalidSignalingState,
    /// `DataChannel` limit exceeded or message rejected.
    DataChannelRejected,
    /// Backend execution error.
    BackendFailed,
}

/// Creates a Process-1 brokered `WebRTC` peer connection on behalf of a sandboxed page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtcCreatePeer {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Non-zero logical peer identifier.
    pub peer_id: u64,
    /// Owning document origin.
    pub origin: StorageOriginKey,
    /// Bounded STUN/TURN server list.
    pub ice_servers: Vec<RtcIceServerConfig>,
    /// ICE candidate transport policy.
    pub ice_transport_policy: RtcIceTransportPolicy,
}

impl Phase2Validate for RtcCreatePeer {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("rtc_create_peer.request_id", self.request_id)?;
        check_non_zero("rtc_create_peer.page_id", self.page_id)?;
        check_non_zero("rtc_create_peer.peer_id", self.peer_id)?;
        self.origin.validate()?;
        if self.ice_servers.len() > MAX_RTC_ICE_SERVERS {
            return Err(Phase2ValidationError::LengthExceeded {
                field: "rtc_create_peer.ice_servers",
                len: self.ice_servers.len(),
                max: MAX_RTC_ICE_SERVERS,
            });
        }
        for server in &self.ice_servers {
            server.validate()?;
        }
        Ok(())
    }
}

/// Permanently closes a `WebRTC` peer connection and releases host networking resources.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtcClosePeer {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Peer ID to close.
    pub peer_id: u64,
}

impl Phase2Validate for RtcClosePeer {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("rtc_close_peer.request_id", self.request_id)?;
        check_non_zero("rtc_close_peer.page_id", self.page_id)?;
        check_non_zero("rtc_close_peer.peer_id", self.peer_id)?;
        Ok(())
    }
}

/// Applies a validated local SDP description to a `WebRTC` peer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtcSetLocalDescription {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Target peer ID.
    pub peer_id: u64,
    /// SDP type (`Offer`, `Pranswer`, `Answer`, or `Rollback`).
    pub sdp_type: RtcSdpType,
    /// RFC 4566 SDP payload (`<= MAX_RTC_SDP_BYTES`).
    pub sdp: String,
}

impl Phase2Validate for RtcSetLocalDescription {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("rtc_set_local_description.request_id", self.request_id)?;
        check_non_zero("rtc_set_local_description.page_id", self.page_id)?;
        check_non_zero("rtc_set_local_description.peer_id", self.peer_id)?;
        validate_sdp_payload("rtc_set_local_description.sdp", self.sdp_type, &self.sdp)?;
        Ok(())
    }
}

/// Applies a validated remote SDP description to a `WebRTC` peer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtcSetRemoteDescription {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Target peer ID.
    pub peer_id: u64,
    /// SDP type (`Offer`, `Pranswer`, `Answer`, or `Rollback`).
    pub sdp_type: RtcSdpType,
    /// RFC 4566 SDP payload (`<= MAX_RTC_SDP_BYTES`).
    pub sdp: String,
}

impl Phase2Validate for RtcSetRemoteDescription {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("rtc_set_remote_description.request_id", self.request_id)?;
        check_non_zero("rtc_set_remote_description.page_id", self.page_id)?;
        check_non_zero("rtc_set_remote_description.peer_id", self.peer_id)?;
        validate_sdp_payload("rtc_set_remote_description.sdp", self.sdp_type, &self.sdp)?;
        Ok(())
    }
}

/// Adds a validated remote ICE candidate (or end-of-candidates marker) to a `WebRTC` peer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtcAddIceCandidate {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Target peer ID.
    pub peer_id: u64,
    /// ICE candidate string (`<= MAX_RTC_ICE_CANDIDATE_BYTES`, empty for end-of-candidates).
    pub candidate: String,
    /// Optional SDP media ID (`<= MAX_RTC_ICE_MID_BYTES`).
    pub sdp_mid: Option<String>,
    /// Optional SDP m-line index.
    pub sdp_mline_index: Option<u16>,
}

impl Phase2Validate for RtcAddIceCandidate {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("rtc_add_ice_candidate.request_id", self.request_id)?;
        check_non_zero("rtc_add_ice_candidate.page_id", self.page_id)?;
        check_non_zero("rtc_add_ice_candidate.peer_id", self.peer_id)?;
        validate_ice_candidate_payload("rtc_add_ice_candidate.candidate", &self.candidate)?;
        if let Some(mid) = &self.sdp_mid {
            check_bounded_str("rtc_add_ice_candidate.sdp_mid", mid, MAX_RTC_ICE_MID_BYTES)?;
        }
        Ok(())
    }
}

/// Typed `WebRTC` `DataChannel` message payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "encoding", content = "data", deny_unknown_fields)]
pub enum RtcDataChannelPayload {
    /// UTF-8 text `DataChannel` message.
    Text(String),
    /// Binary `DataChannel` message.
    Binary(#[serde(with = "crate::wire_bytes")] Vec<u8>),
}

impl RtcDataChannelPayload {
    /// Returns the payload size in bytes.
    pub const fn byte_len(&self) -> usize {
        match self {
            Self::Text(s) => s.len(),
            Self::Binary(b) => b.len(),
        }
    }
}

impl Phase2Validate for RtcDataChannelPayload {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        let len = self.byte_len();
        if len > MAX_RTC_DATA_CHANNEL_MESSAGE_BYTES {
            return Err(Phase2ValidationError::LengthExceeded {
                field: "rtc_data_channel.payload",
                len,
                max: MAX_RTC_DATA_CHANNEL_MESSAGE_BYTES,
            });
        }
        Ok(())
    }
}

/// Sends a bounded message over a `WebRTC` `DataChannel` via Process 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RtcSendDataChannel {
    /// Engine-assigned request ID.
    pub request_id: u64,
    /// Owning page ID.
    pub page_id: u64,
    /// Target peer ID.
    pub peer_id: u64,
    /// SCTP stream / channel identifier.
    pub channel_id: u16,
    /// `DataChannel` label (`1..=MAX_RTC_CHANNEL_LABEL_BYTES`).
    pub label: String,
    /// Whether ordered delivery is requested.
    pub ordered: bool,
    /// Bounded text or binary payload.
    pub payload: RtcDataChannelPayload,
}

impl Phase2Validate for RtcSendDataChannel {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        check_non_zero("rtc_send_data_channel.request_id", self.request_id)?;
        check_non_zero("rtc_send_data_channel.page_id", self.page_id)?;
        check_non_zero("rtc_send_data_channel.peer_id", self.peer_id)?;
        check_non_empty_str(
            "rtc_send_data_channel.label",
            &self.label,
            MAX_RTC_CHANNEL_LABEL_BYTES,
        )?;
        self.payload.validate()?;
        Ok(())
    }
}

/// Host reply or asynchronous event for `WebRTC` peers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum RtcEvent {
    /// Peer created successfully.
    PeerCreated {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Created peer ID.
        peer_id: u64,
        /// Initial signaling state (`Stable`).
        signaling_state: RtcSignalingState,
    },
    /// Peer closed and resources released.
    PeerClosed {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Closed peer ID.
        peer_id: u64,
    },
    /// Local or remote description applied, transitioning signaling state.
    SignalingStateChanged {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Peer ID.
        peer_id: u64,
        /// New signaling state.
        state: RtcSignalingState,
    },
    /// Asynchronous ICE connection state transition.
    IceConnectionStateChanged {
        /// Owning page ID.
        page_id: u64,
        /// Peer ID.
        peer_id: u64,
        /// New ICE connection state.
        state: RtcIceConnectionState,
    },
    /// Remote ICE candidate accepted by the host broker.
    IceCandidateAccepted {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Peer ID.
        peer_id: u64,
        /// `true` when the candidate was the end-of-candidates marker.
        end_of_candidates: bool,
    },
    /// Asynchronous host-gathered local ICE candidate forwarded to the page.
    LocalIceCandidate {
        /// Owning page ID.
        page_id: u64,
        /// Peer ID.
        peer_id: u64,
        /// Validated ICE candidate string.
        candidate: String,
        /// Optional SDP media ID.
        sdp_mid: Option<String>,
        /// Optional SDP m-line index.
        sdp_mline_index: Option<u16>,
    },
    /// `DataChannel` message accepted for transmission.
    DataChannelSent {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Peer ID.
        peer_id: u64,
        /// Channel ID.
        channel_id: u16,
        /// Byte count transmitted.
        bytes: u32,
    },
    /// Asynchronous inbound `DataChannel` message delivered to the page.
    DataChannelMessage {
        /// Owning page ID.
        page_id: u64,
        /// Peer ID.
        peer_id: u64,
        /// Channel ID.
        channel_id: u16,
        /// Channel label.
        label: String,
        /// Inbound payload.
        payload: RtcDataChannelPayload,
    },
    /// Request failed with a structured [`RtcErrorCode`].
    Error {
        /// Matching request ID.
        request_id: u64,
        /// Owning page ID.
        page_id: u64,
        /// Peer ID.
        peer_id: u64,
        /// Error classification.
        code: RtcErrorCode,
        /// Human-readable ASCII diagnostic.
        message: String,
    },
}

impl RtcEvent {
    /// Returns the correlation `request_id` if this event is a direct reply to a request.
    pub const fn request_id(&self) -> Option<u64> {
        match self {
            Self::PeerCreated { request_id, .. }
            | Self::PeerClosed { request_id, .. }
            | Self::SignalingStateChanged { request_id, .. }
            | Self::IceCandidateAccepted { request_id, .. }
            | Self::DataChannelSent { request_id, .. }
            | Self::Error { request_id, .. } => Some(*request_id),
            Self::IceConnectionStateChanged { .. }
            | Self::LocalIceCandidate { .. }
            | Self::DataChannelMessage { .. } => None,
        }
    }

    /// Returns the owning `page_id`.
    pub const fn page_id(&self) -> u64 {
        match self {
            Self::PeerCreated { page_id, .. }
            | Self::PeerClosed { page_id, .. }
            | Self::SignalingStateChanged { page_id, .. }
            | Self::IceConnectionStateChanged { page_id, .. }
            | Self::IceCandidateAccepted { page_id, .. }
            | Self::LocalIceCandidate { page_id, .. }
            | Self::DataChannelSent { page_id, .. }
            | Self::DataChannelMessage { page_id, .. }
            | Self::Error { page_id, .. } => *page_id,
        }
    }

    /// Returns the target `peer_id`.
    pub const fn peer_id(&self) -> u64 {
        match self {
            Self::PeerCreated { peer_id, .. }
            | Self::PeerClosed { peer_id, .. }
            | Self::SignalingStateChanged { peer_id, .. }
            | Self::IceConnectionStateChanged { peer_id, .. }
            | Self::IceCandidateAccepted { peer_id, .. }
            | Self::LocalIceCandidate { peer_id, .. }
            | Self::DataChannelSent { peer_id, .. }
            | Self::DataChannelMessage { peer_id, .. }
            | Self::Error { peer_id, .. } => *peer_id,
        }
    }
}

impl Phase2Validate for RtcEvent {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        if let Some(request_id) = self.request_id() {
            check_non_zero("rtc_event.request_id", request_id)?;
        }
        check_non_zero("rtc_event.page_id", self.page_id())?;
        check_non_zero("rtc_event.peer_id", self.peer_id())?;
        match self {
            Self::LocalIceCandidate {
                candidate, sdp_mid, ..
            } => {
                validate_ice_candidate_payload("rtc_event.local_ice_candidate", candidate)?;
                if let Some(mid) = sdp_mid {
                    check_bounded_str("rtc_event.sdp_mid", mid, MAX_RTC_ICE_MID_BYTES)?;
                }
            }
            Self::DataChannelMessage { label, payload, .. } => {
                check_non_empty_str("rtc_event.label", label, MAX_RTC_CHANNEL_LABEL_BYTES)?;
                payload.validate()?;
            }
            Self::Error { message, .. } => {
                check_non_empty_str("rtc_event.message", message, MAX_ERROR_BYTES)?;
            }
            Self::PeerCreated { .. }
            | Self::PeerClosed { .. }
            | Self::SignalingStateChanged { .. }
            | Self::IceConnectionStateChanged { .. }
            | Self::IceCandidateAccepted { .. }
            | Self::DataChannelSent { .. } => {}
        }
        Ok(())
    }
}

// ============================================================================
// Unified Phase 2 Wire Unions
// ============================================================================

/// Phase 2 requests sent from Process 2 (`MonelWebCore`) to Process 1 (safe Rust host).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum Phase2EngineToHost {
    /// Open or upgrade an `IndexedDB` database.
    IdbOpenDb(IdbOpenDb),
    /// Insert or update an `IndexedDB` record.
    IdbPutRecord(IdbPutRecord),
    /// Read an `IndexedDB` record.
    IdbGetRecord(IdbGetRecord),
    /// Delete an `IndexedDB` record.
    IdbDeleteRecord(IdbDeleteRecord),
    /// Clear an `IndexedDB` object store.
    IdbClearStore(IdbClearStore),
    /// List keys in an `IndexedDB` object store.
    IdbListKeys(IdbListKeys),
    /// Persistent origin-scoped `localStorage` operation.
    LocalStorage(LocalStorageRequest),
    /// Register a `ServiceWorker`.
    SwRegister(SwRegister),
    /// Unregister a `ServiceWorker`.
    SwUnregister(SwUnregister),
    /// Look up a `ServiceWorker` registration for a document URL.
    SwLookup(SwLookup),
    /// Post a message to a `ServiceWorker`.
    SwPostMessage(SwPostMessage),
    /// Offer a fetch request for `ServiceWorker` interception.
    SwFetchIntercept(SwFetchIntercept),
    /// Create a `WebGL2` or `WebGPU` offscreen context.
    Gpu3dCreateContext(Gpu3dCreateContext),
    /// Destroy a `Gpu3d` context.
    Gpu3dDestroyContext(Gpu3dDestroyContext),
    /// Submit a bounded `Gpu3d` command batch.
    Gpu3dSubmitCommands(Gpu3dSubmitCommands),
    /// Present a `Gpu3d` offscreen frame.
    Gpu3dPresentFrame(Gpu3dPresentFrame),
    /// Create a brokered `WebRTC` peer connection.
    RtcCreatePeer(RtcCreatePeer),
    /// Close a `WebRTC` peer connection.
    RtcClosePeer(RtcClosePeer),
    /// Apply a local SDP description.
    RtcSetLocalDescription(RtcSetLocalDescription),
    /// Apply a remote SDP description.
    RtcSetRemoteDescription(RtcSetRemoteDescription),
    /// Add a remote ICE candidate.
    RtcAddIceCandidate(RtcAddIceCandidate),
    /// Send a `DataChannel` message.
    RtcSendDataChannel(RtcSendDataChannel),
}

impl Phase2EngineToHost {
    /// Returns the correlation `request_id` of this message.
    pub const fn request_id(&self) -> u64 {
        match self {
            Self::IdbOpenDb(m) => m.request_id,
            Self::IdbPutRecord(m) => m.request_id,
            Self::IdbGetRecord(m) => m.request_id,
            Self::IdbDeleteRecord(m) => m.request_id,
            Self::IdbClearStore(m) => m.request_id,
            Self::IdbListKeys(m) => m.request_id,
            Self::LocalStorage(m) => m.request_id(),
            Self::SwRegister(m) => m.request_id,
            Self::SwUnregister(m) => m.request_id,
            Self::SwLookup(m) => m.request_id,
            Self::SwPostMessage(m) => m.request_id,
            Self::SwFetchIntercept(m) => m.request_id,
            Self::Gpu3dCreateContext(m) => m.request_id,
            Self::Gpu3dDestroyContext(m) => m.request_id,
            Self::Gpu3dSubmitCommands(m) => m.request_id,
            Self::Gpu3dPresentFrame(m) => m.request_id,
            Self::RtcCreatePeer(m) => m.request_id,
            Self::RtcClosePeer(m) => m.request_id,
            Self::RtcSetLocalDescription(m) => m.request_id,
            Self::RtcSetRemoteDescription(m) => m.request_id,
            Self::RtcAddIceCandidate(m) => m.request_id,
            Self::RtcSendDataChannel(m) => m.request_id,
        }
    }

    /// Returns the originating `page_id` of this message.
    pub const fn page_id(&self) -> u64 {
        match self {
            Self::IdbOpenDb(m) => m.page_id,
            Self::IdbPutRecord(m) => m.page_id,
            Self::IdbGetRecord(m) => m.page_id,
            Self::IdbDeleteRecord(m) => m.page_id,
            Self::IdbClearStore(m) => m.page_id,
            Self::IdbListKeys(m) => m.page_id,
            Self::LocalStorage(m) => m.page_id(),
            Self::SwRegister(m) => m.page_id,
            Self::SwUnregister(m) => m.page_id,
            Self::SwLookup(m) => m.page_id,
            Self::SwPostMessage(m) => m.page_id,
            Self::SwFetchIntercept(m) => m.page_id,
            Self::Gpu3dCreateContext(m) => m.page_id,
            Self::Gpu3dDestroyContext(m) => m.page_id,
            Self::Gpu3dSubmitCommands(m) => m.page_id,
            Self::Gpu3dPresentFrame(m) => m.page_id,
            Self::RtcCreatePeer(m) => m.page_id,
            Self::RtcClosePeer(m) => m.page_id,
            Self::RtcSetLocalDescription(m) => m.page_id,
            Self::RtcSetRemoteDescription(m) => m.page_id,
            Self::RtcAddIceCandidate(m) => m.page_id,
            Self::RtcSendDataChannel(m) => m.page_id,
        }
    }

    const fn subsystem(&self) -> Phase2Subsystem {
        match self {
            Self::IdbOpenDb(_)
            | Self::IdbPutRecord(_)
            | Self::IdbGetRecord(_)
            | Self::IdbDeleteRecord(_)
            | Self::IdbClearStore(_)
            | Self::IdbListKeys(_) => Phase2Subsystem::Idb,
            Self::LocalStorage(_) => Phase2Subsystem::LocalStorage,
            Self::SwRegister(_)
            | Self::SwUnregister(_)
            | Self::SwLookup(_)
            | Self::SwPostMessage(_)
            | Self::SwFetchIntercept(_) => Phase2Subsystem::ServiceWorker,
            Self::Gpu3dCreateContext(_)
            | Self::Gpu3dDestroyContext(_)
            | Self::Gpu3dSubmitCommands(_)
            | Self::Gpu3dPresentFrame(_) => Phase2Subsystem::Gpu3d,
            Self::RtcCreatePeer(_)
            | Self::RtcClosePeer(_)
            | Self::RtcSetLocalDescription(_)
            | Self::RtcSetRemoteDescription(_)
            | Self::RtcAddIceCandidate(_)
            | Self::RtcSendDataChannel(_) => Phase2Subsystem::WebRtc,
        }
    }
}

impl Phase2Validate for Phase2EngineToHost {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        match self {
            Self::IdbOpenDb(m) => m.validate(),
            Self::IdbPutRecord(m) => m.validate(),
            Self::IdbGetRecord(m) => m.validate(),
            Self::IdbDeleteRecord(m) => m.validate(),
            Self::IdbClearStore(m) => m.validate(),
            Self::IdbListKeys(m) => m.validate(),
            Self::LocalStorage(m) => m.validate(),
            Self::SwRegister(m) => m.validate(),
            Self::SwUnregister(m) => m.validate(),
            Self::SwLookup(m) => m.validate(),
            Self::SwPostMessage(m) => m.validate(),
            Self::SwFetchIntercept(m) => m.validate(),
            Self::Gpu3dCreateContext(m) => m.validate(),
            Self::Gpu3dDestroyContext(m) => m.validate(),
            Self::Gpu3dSubmitCommands(m) => m.validate(),
            Self::Gpu3dPresentFrame(m) => m.validate(),
            Self::RtcCreatePeer(m) => m.validate(),
            Self::RtcClosePeer(m) => m.validate(),
            Self::RtcSetLocalDescription(m) => m.validate(),
            Self::RtcSetRemoteDescription(m) => m.validate(),
            Self::RtcAddIceCandidate(m) => m.validate(),
            Self::RtcSendDataChannel(m) => m.validate(),
        }
    }
}

/// Phase 2 replies and asynchronous events sent from Process 1 to Process 2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum Phase2HostToEngine {
    /// Reply to an `IndexedDB` request.
    IdbReply(IdbReply),
    /// Reply to a `localStorage` request.
    LocalStorageReply(LocalStorageReply),
    /// Reply to a `ServiceWorker` request.
    SwReply(SwReply),
    /// Reply to a `Gpu3d` request.
    Gpu3dReply(Gpu3dReply),
    /// Reply or async event for a `WebRTC` peer.
    RtcEvent(RtcEvent),
}

impl Phase2HostToEngine {
    /// Returns the correlation `request_id` if this message replies to a request.
    pub const fn request_id(&self) -> Option<u64> {
        match self {
            Self::IdbReply(m) => Some(m.request_id()),
            Self::LocalStorageReply(m) => Some(m.request_id()),
            Self::SwReply(m) => Some(m.request_id()),
            Self::Gpu3dReply(m) => Some(m.request_id()),
            Self::RtcEvent(m) => m.request_id(),
        }
    }

    /// Returns the target `page_id`.
    pub const fn page_id(&self) -> u64 {
        match self {
            Self::IdbReply(m) => m.page_id(),
            Self::LocalStorageReply(m) => m.page_id(),
            Self::SwReply(m) => m.page_id(),
            Self::Gpu3dReply(m) => m.page_id(),
            Self::RtcEvent(m) => m.page_id(),
        }
    }

    const fn subsystem(&self) -> Phase2Subsystem {
        match self {
            Self::IdbReply(_) => Phase2Subsystem::Idb,
            Self::LocalStorageReply(_) => Phase2Subsystem::LocalStorage,
            Self::SwReply(_) => Phase2Subsystem::ServiceWorker,
            Self::Gpu3dReply(_) => Phase2Subsystem::Gpu3d,
            Self::RtcEvent(_) => Phase2Subsystem::WebRtc,
        }
    }
}

impl Phase2Validate for Phase2HostToEngine {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        match self {
            Self::IdbReply(m) => m.validate(),
            Self::LocalStorageReply(m) => m.validate(),
            Self::SwReply(m) => m.validate(),
            Self::Gpu3dReply(m) => m.validate(),
            Self::RtcEvent(m) => m.validate(),
        }
    }
}

// ============================================================================
// Phase 2 Protocol State Machine & Crash Revocation
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase2Subsystem {
    Idb,
    LocalStorage,
    ServiceWorker,
    Gpu3d,
    WebRtc,
}

impl Phase2Subsystem {
    const fn label(self) -> &'static str {
        match self {
            Self::Idb => "idb",
            Self::LocalStorage => "local_storage",
            Self::ServiceWorker => "service_worker",
            Self::Gpu3d => "gpu3d",
            Self::WebRtc => "webrtc",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingPhase2Request {
    page_id: u64,
    subsystem: Phase2Subsystem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackedGpu3dContext {
    page_id: u64,
    last_submission_id: u64,
    last_frame_generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackedRtcPeer {
    page_id: u64,
    signaling_state: RtcSignalingState,
    has_remote_description: bool,
}

/// Summary of Phase 2 resources torn down on page close or engine process crash.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Phase2RevocationReport {
    /// In-flight Phase 2 request IDs aborted.
    pub aborted_requests: Vec<u64>,
    /// `Gpu3d` context IDs revoked.
    pub revoked_gpu3d_contexts: Vec<u64>,
    /// `WebRTC` peer IDs closed and revoked.
    pub revoked_rtc_peers: Vec<u64>,
}

/// Stateful validator enforcing Phase 2 sequence numbers, request-reply correlation,
/// `Gpu3d` context ownership and counter monotonicity, `WebRTC` signaling state
/// transitions, and crash/page-close revocation.
#[derive(Debug, Default)]
pub struct Phase2SessionTracker {
    last_engine_seq: Option<u64>,
    last_host_seq: Option<u64>,
    in_flight: BTreeMap<u64, PendingPhase2Request>,
    gpu3d_contexts: BTreeMap<u64, TrackedGpu3dContext>,
    rtc_peers: BTreeMap<u64, TrackedRtcPeer>,
}

impl Phase2SessionTracker {
    /// Creates an empty [`Phase2SessionTracker`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of currently in-flight Phase 2 requests.
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Returns the number of active tracked `Gpu3d` contexts.
    pub fn active_gpu3d_context_count(&self) -> usize {
        self.gpu3d_contexts.len()
    }

    /// Returns the number of active tracked `WebRTC` peers.
    pub fn active_rtc_peer_count(&self) -> usize {
        self.rtc_peers.len()
    }

    /// Validates an engine->host [`Phase2Envelope`] (version, monotonic `seq`, and state transitions).
    ///
    /// # Errors
    ///
    /// Returns [`Phase2SessionError`] if version, sequence number, validation, or state fails.
    pub fn on_engine_envelope(
        &mut self,
        envelope: &Phase2Envelope<Phase2EngineToHost>,
    ) -> Result<(), Phase2SessionError> {
        if envelope.version != PHASE2_PROTOCOL_VERSION {
            return Err(Phase2SessionError::UnsupportedVersion {
                expected: PHASE2_PROTOCOL_VERSION,
                actual: envelope.version,
            });
        }
        if let Some(last) = self.last_engine_seq
            && envelope.seq <= last
        {
            return Err(Phase2SessionError::NonMonotonicSequence {
                direction: "engine->host",
                last,
                actual: envelope.seq,
            });
        }
        self.on_engine_message(&envelope.payload)?;
        self.last_engine_seq = Some(envelope.seq);
        Ok(())
    }

    /// Validates a host->engine [`Phase2Envelope`] (version, monotonic `seq`, and correlation).
    ///
    /// # Errors
    ///
    /// Returns [`Phase2SessionError`] if version, sequence number, validation, or correlation fails.
    pub fn on_host_envelope(
        &mut self,
        envelope: &Phase2Envelope<Phase2HostToEngine>,
    ) -> Result<(), Phase2SessionError> {
        if envelope.version != PHASE2_PROTOCOL_VERSION {
            return Err(Phase2SessionError::UnsupportedVersion {
                expected: PHASE2_PROTOCOL_VERSION,
                actual: envelope.version,
            });
        }
        if let Some(last) = self.last_host_seq
            && envelope.seq <= last
        {
            return Err(Phase2SessionError::NonMonotonicSequence {
                direction: "host->engine",
                last,
                actual: envelope.seq,
            });
        }
        self.on_host_message(&envelope.payload)?;
        self.last_host_seq = Some(envelope.seq);
        Ok(())
    }

    /// Validates and records a [`Phase2EngineToHost`] request against active session state.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2SessionError`] if validation, limits, ownership, or state transitions fail.
    pub fn on_engine_message(
        &mut self,
        msg: &Phase2EngineToHost,
    ) -> Result<(), Phase2SessionError> {
        msg.validate()?;

        let request_id = msg.request_id();
        if self.in_flight.contains_key(&request_id) {
            return Err(Phase2SessionError::DuplicateRequest { request_id });
        }
        if self.in_flight.len() >= MAX_IN_FLIGHT_PHASE2_REQUESTS {
            return Err(Phase2SessionError::TooManyInFlightRequests {
                max: MAX_IN_FLIGHT_PHASE2_REQUESTS,
            });
        }

        match msg {
            Phase2EngineToHost::Gpu3dCreateContext(req) => self.track_gpu3d_create(req)?,
            Phase2EngineToHost::Gpu3dDestroyContext(req) => self.track_gpu3d_destroy(req)?,
            Phase2EngineToHost::Gpu3dSubmitCommands(req) => self.track_gpu3d_submit(req)?,
            Phase2EngineToHost::Gpu3dPresentFrame(req) => self.track_gpu3d_present(req)?,
            Phase2EngineToHost::RtcCreatePeer(req) => self.track_rtc_create(req)?,
            Phase2EngineToHost::RtcClosePeer(req) => self.track_rtc_close(req)?,
            Phase2EngineToHost::RtcSetLocalDescription(req) => self.track_rtc_local_sdp(req)?,
            Phase2EngineToHost::RtcSetRemoteDescription(req) => self.track_rtc_remote_sdp(req)?,
            Phase2EngineToHost::RtcAddIceCandidate(req) => self.track_rtc_ice(req)?,
            Phase2EngineToHost::RtcSendDataChannel(req) => self.track_rtc_data_channel(req)?,
            Phase2EngineToHost::IdbOpenDb(_)
            | Phase2EngineToHost::IdbPutRecord(_)
            | Phase2EngineToHost::IdbGetRecord(_)
            | Phase2EngineToHost::IdbDeleteRecord(_)
            | Phase2EngineToHost::IdbClearStore(_)
            | Phase2EngineToHost::IdbListKeys(_)
            | Phase2EngineToHost::LocalStorage(_)
            | Phase2EngineToHost::SwRegister(_)
            | Phase2EngineToHost::SwUnregister(_)
            | Phase2EngineToHost::SwLookup(_)
            | Phase2EngineToHost::SwPostMessage(_)
            | Phase2EngineToHost::SwFetchIntercept(_) => {}
        }

        self.in_flight.insert(
            request_id,
            PendingPhase2Request {
                page_id: msg.page_id(),
                subsystem: msg.subsystem(),
            },
        );
        Ok(())
    }

    fn track_gpu3d_create(&mut self, req: &Gpu3dCreateContext) -> Result<(), Phase2SessionError> {
        if self.gpu3d_contexts.contains_key(&req.context_id) {
            return Err(Phase2SessionError::DuplicateGpu3dContext {
                context_id: req.context_id,
            });
        }
        if self.gpu3d_contexts.len() >= MAX_GPU3D_TOTAL_CONTEXTS {
            return Err(Phase2SessionError::Gpu3dContextLimit {
                scope: "total",
                max: MAX_GPU3D_TOTAL_CONTEXTS,
            });
        }
        let page_count = self
            .gpu3d_contexts
            .values()
            .filter(|c| c.page_id == req.page_id)
            .count();
        if page_count >= MAX_GPU3D_CONTEXTS_PER_PAGE {
            return Err(Phase2SessionError::Gpu3dContextLimit {
                scope: "per_page",
                max: MAX_GPU3D_CONTEXTS_PER_PAGE,
            });
        }
        self.gpu3d_contexts.insert(
            req.context_id,
            TrackedGpu3dContext {
                page_id: req.page_id,
                last_submission_id: 0,
                last_frame_generation: 0,
            },
        );
        Ok(())
    }

    fn track_gpu3d_destroy(&mut self, req: &Gpu3dDestroyContext) -> Result<(), Phase2SessionError> {
        let ctx = self.gpu3d_contexts.get(&req.context_id).copied().ok_or(
            Phase2SessionError::UnknownGpu3dContext {
                context_id: req.context_id,
            },
        )?;
        if ctx.page_id != req.page_id {
            return Err(Phase2SessionError::CrossPageGpu3dAccess {
                context_id: req.context_id,
                owner_page: ctx.page_id,
                caller_page: req.page_id,
            });
        }
        self.gpu3d_contexts.remove(&req.context_id);
        Ok(())
    }

    fn track_gpu3d_submit(&mut self, req: &Gpu3dSubmitCommands) -> Result<(), Phase2SessionError> {
        let ctx = self.gpu3d_contexts.get_mut(&req.context_id).ok_or(
            Phase2SessionError::UnknownGpu3dContext {
                context_id: req.context_id,
            },
        )?;
        if ctx.page_id != req.page_id {
            return Err(Phase2SessionError::CrossPageGpu3dAccess {
                context_id: req.context_id,
                owner_page: ctx.page_id,
                caller_page: req.page_id,
            });
        }
        if req.submission_id <= ctx.last_submission_id {
            return Err(Phase2SessionError::NonMonotonicGpu3dCounter {
                field: "submission_id",
                context_id: req.context_id,
                last: ctx.last_submission_id,
                actual: req.submission_id,
            });
        }
        ctx.last_submission_id = req.submission_id;
        Ok(())
    }

    fn track_gpu3d_present(&mut self, req: &Gpu3dPresentFrame) -> Result<(), Phase2SessionError> {
        let ctx = self.gpu3d_contexts.get_mut(&req.context_id).ok_or(
            Phase2SessionError::UnknownGpu3dContext {
                context_id: req.context_id,
            },
        )?;
        if ctx.page_id != req.page_id {
            return Err(Phase2SessionError::CrossPageGpu3dAccess {
                context_id: req.context_id,
                owner_page: ctx.page_id,
                caller_page: req.page_id,
            });
        }
        if req.frame_generation <= ctx.last_frame_generation {
            return Err(Phase2SessionError::NonMonotonicGpu3dCounter {
                field: "frame_generation",
                context_id: req.context_id,
                last: ctx.last_frame_generation,
                actual: req.frame_generation,
            });
        }
        ctx.last_frame_generation = req.frame_generation;
        Ok(())
    }

    fn track_rtc_create(&mut self, req: &RtcCreatePeer) -> Result<(), Phase2SessionError> {
        if self.rtc_peers.contains_key(&req.peer_id) {
            return Err(Phase2SessionError::DuplicateRtcPeer {
                peer_id: req.peer_id,
            });
        }
        if self.rtc_peers.len() >= MAX_RTC_TOTAL_PEERS {
            return Err(Phase2SessionError::RtcPeerLimit {
                scope: "total",
                max: MAX_RTC_TOTAL_PEERS,
            });
        }
        let page_count = self
            .rtc_peers
            .values()
            .filter(|p| p.page_id == req.page_id)
            .count();
        if page_count >= MAX_RTC_PEERS_PER_PAGE {
            return Err(Phase2SessionError::RtcPeerLimit {
                scope: "per_page",
                max: MAX_RTC_PEERS_PER_PAGE,
            });
        }
        self.rtc_peers.insert(
            req.peer_id,
            TrackedRtcPeer {
                page_id: req.page_id,
                signaling_state: RtcSignalingState::Stable,
                has_remote_description: false,
            },
        );
        Ok(())
    }

    fn track_rtc_close(&mut self, req: &RtcClosePeer) -> Result<(), Phase2SessionError> {
        let peer = self.rtc_peers.get(&req.peer_id).copied().ok_or(
            Phase2SessionError::UnknownRtcPeer {
                peer_id: req.peer_id,
            },
        )?;
        if peer.page_id != req.page_id {
            return Err(Phase2SessionError::CrossPageRtcAccess {
                peer_id: req.peer_id,
                owner_page: peer.page_id,
                caller_page: req.page_id,
            });
        }
        self.rtc_peers.remove(&req.peer_id);
        Ok(())
    }

    fn track_rtc_local_sdp(
        &mut self,
        req: &RtcSetLocalDescription,
    ) -> Result<(), Phase2SessionError> {
        let peer =
            self.rtc_peers
                .get_mut(&req.peer_id)
                .ok_or(Phase2SessionError::UnknownRtcPeer {
                    peer_id: req.peer_id,
                })?;
        if peer.page_id != req.page_id {
            return Err(Phase2SessionError::CrossPageRtcAccess {
                peer_id: req.peer_id,
                owner_page: peer.page_id,
                caller_page: req.page_id,
            });
        }
        peer.signaling_state =
            transition_local_sdp(peer.signaling_state, req.sdp_type).map_err(|reason| {
                Phase2SessionError::InvalidRtcStateTransition {
                    peer_id: req.peer_id,
                    reason,
                }
            })?;
        Ok(())
    }

    fn track_rtc_remote_sdp(
        &mut self,
        req: &RtcSetRemoteDescription,
    ) -> Result<(), Phase2SessionError> {
        let peer =
            self.rtc_peers
                .get_mut(&req.peer_id)
                .ok_or(Phase2SessionError::UnknownRtcPeer {
                    peer_id: req.peer_id,
                })?;
        if peer.page_id != req.page_id {
            return Err(Phase2SessionError::CrossPageRtcAccess {
                peer_id: req.peer_id,
                owner_page: peer.page_id,
                caller_page: req.page_id,
            });
        }
        peer.signaling_state =
            transition_remote_sdp(peer.signaling_state, req.sdp_type).map_err(|reason| {
                Phase2SessionError::InvalidRtcStateTransition {
                    peer_id: req.peer_id,
                    reason,
                }
            })?;
        if req.sdp_type != RtcSdpType::Rollback {
            peer.has_remote_description = true;
        }
        Ok(())
    }

    fn track_rtc_ice(&self, req: &RtcAddIceCandidate) -> Result<(), Phase2SessionError> {
        let peer = self.rtc_peers.get(&req.peer_id).copied().ok_or(
            Phase2SessionError::UnknownRtcPeer {
                peer_id: req.peer_id,
            },
        )?;
        if peer.page_id != req.page_id {
            return Err(Phase2SessionError::CrossPageRtcAccess {
                peer_id: req.peer_id,
                owner_page: peer.page_id,
                caller_page: req.page_id,
            });
        }
        if !peer.has_remote_description {
            return Err(Phase2SessionError::InvalidRtcStateTransition {
                peer_id: req.peer_id,
                reason: "remote description must be set before adding remote ICE candidates",
            });
        }
        Ok(())
    }

    fn track_rtc_data_channel(&self, req: &RtcSendDataChannel) -> Result<(), Phase2SessionError> {
        let peer = self.rtc_peers.get(&req.peer_id).copied().ok_or(
            Phase2SessionError::UnknownRtcPeer {
                peer_id: req.peer_id,
            },
        )?;
        if peer.page_id != req.page_id {
            return Err(Phase2SessionError::CrossPageRtcAccess {
                peer_id: req.peer_id,
                owner_page: peer.page_id,
                caller_page: req.page_id,
            });
        }
        Ok(())
    }

    /// Validates a [`Phase2HostToEngine`] reply or async event against in-flight request state.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2SessionError`] on validation failure, unknown `request_id`, or
    /// subsystem/page mismatch.
    pub fn on_host_message(&mut self, msg: &Phase2HostToEngine) -> Result<(), Phase2SessionError> {
        msg.validate()?;

        if let Some(request_id) = msg.request_id() {
            let pending = self
                .in_flight
                .get(&request_id)
                .copied()
                .ok_or(Phase2SessionError::UnknownRequest { request_id })?;
            let actual_subsystem = msg.subsystem();
            let actual_page = msg.page_id();
            if pending.subsystem != actual_subsystem || pending.page_id != actual_page {
                return Err(Phase2SessionError::ReplyMismatch {
                    request_id,
                    expected_kind: pending.subsystem.label(),
                    actual_kind: actual_subsystem.label(),
                    expected_page: pending.page_id,
                    actual_page,
                });
            }
            self.in_flight.remove(&request_id);
        } else if let Phase2HostToEngine::RtcEvent(evt) = msg {
            let peer = self.rtc_peers.get(&evt.peer_id()).copied().ok_or(
                Phase2SessionError::UnknownRtcPeer {
                    peer_id: evt.peer_id(),
                },
            )?;
            if peer.page_id != evt.page_id() {
                return Err(Phase2SessionError::CrossPageRtcAccess {
                    peer_id: evt.peer_id(),
                    owner_page: peer.page_id,
                    caller_page: evt.page_id(),
                });
            }
        }
        Ok(())
    }

    /// Revokes all tracked in-flight requests, `Gpu3d` contexts, and `WebRTC` peers
    /// owned by `page_id` (e.g. on page close or tab crash).
    pub fn revoke_page(&mut self, page_id: u64) -> Phase2RevocationReport {
        let mut report = Phase2RevocationReport::default();

        let aborted: Vec<u64> = self
            .in_flight
            .iter()
            .filter_map(|(&id, pending)| (pending.page_id == page_id).then_some(id))
            .collect();
        for id in aborted {
            self.in_flight.remove(&id);
            report.aborted_requests.push(id);
        }

        let gpu_ids: Vec<u64> = self
            .gpu3d_contexts
            .iter()
            .filter_map(|(&id, ctx)| (ctx.page_id == page_id).then_some(id))
            .collect();
        for id in gpu_ids {
            self.gpu3d_contexts.remove(&id);
            report.revoked_gpu3d_contexts.push(id);
        }

        let rtc_ids: Vec<u64> = self
            .rtc_peers
            .iter()
            .filter_map(|(&id, peer)| (peer.page_id == page_id).then_some(id))
            .collect();
        for id in rtc_ids {
            self.rtc_peers.remove(&id);
            report.revoked_rtc_peers.push(id);
        }

        report
    }

    /// Revokes all active Phase 2 state across every page when the engine process crashes.
    pub fn on_engine_crash(&mut self) -> Phase2RevocationReport {
        let report = Phase2RevocationReport {
            aborted_requests: self.in_flight.keys().copied().collect(),
            revoked_gpu3d_contexts: self.gpu3d_contexts.keys().copied().collect(),
            revoked_rtc_peers: self.rtc_peers.keys().copied().collect(),
        };
        self.in_flight.clear();
        self.gpu3d_contexts.clear();
        self.rtc_peers.clear();
        report
    }
}

// ============================================================================
// Versioned Origin Persistence Snapshot Codec (Used by Process-1 Phase2Broker)
// ============================================================================

/// Persisted `IndexedDB` database representation for disk snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedIdbDatabase {
    /// Positive schema version.
    pub version: u64,
    /// Object store name -> ordered `(key -> value)` map.
    pub stores: BTreeMap<String, BTreeMap<Vec<u8>, Vec<u8>>>,
}

/// Versioned per-origin disk snapshot written atomically by `Phase2Broker`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OriginStorageSnapshot {
    /// Snapshot format version (must equal [`STORAGE_SNAPSHOT_VERSION`]).
    pub format_version: u32,
    /// Owning origin validated on encode and decode.
    pub origin: StorageOriginKey,
    /// Persisted `localStorage` entries.
    pub local_storage: BTreeMap<String, String>,
    /// Persisted `IndexedDB` databases.
    pub idb_databases: BTreeMap<String, PersistedIdbDatabase>,
    /// Persisted `ServiceWorker` registrations keyed by scope URL.
    pub sw_registrations: BTreeMap<String, SwRegistrationRecord>,
}

impl OriginStorageSnapshot {
    /// Creates an empty versioned snapshot for `origin`.
    pub fn empty(origin: StorageOriginKey) -> Self {
        Self {
            format_version: STORAGE_SNAPSHOT_VERSION,
            origin,
            local_storage: BTreeMap::new(),
            idb_databases: BTreeMap::new(),
            sw_registrations: BTreeMap::new(),
        }
    }
}

impl Phase2Validate for OriginStorageSnapshot {
    fn validate(&self) -> Result<(), Phase2ValidationError> {
        if self.format_version != STORAGE_SNAPSHOT_VERSION {
            return Err(Phase2ValidationError::UnsupportedVersion {
                expected: STORAGE_SNAPSHOT_VERSION,
                actual: self.format_version,
            });
        }
        self.origin.validate()?;
        for (k, v) in &self.local_storage {
            check_bounded_str("snapshot.local_storage.key", k, MAX_LOCAL_STORAGE_KEY_BYTES)?;
            check_bounded_str(
                "snapshot.local_storage.value",
                v,
                MAX_LOCAL_STORAGE_VALUE_BYTES,
            )?;
        }
        for (db_name, db) in &self.idb_databases {
            check_non_empty_str("snapshot.idb.db_name", db_name, MAX_STORAGE_DB_NAME_BYTES)?;
            if db.version == 0 {
                return Err(Phase2ValidationError::OutOfRange {
                    field: "snapshot.idb.version",
                    value: 0,
                    min: 1,
                    max: u64::MAX,
                });
            }
            for (store_name, records) in &db.stores {
                check_non_empty_str(
                    "snapshot.idb.store_name",
                    store_name,
                    MAX_STORAGE_STORE_NAME_BYTES,
                )?;
                for (k, v) in records {
                    check_non_empty_bytes("snapshot.idb.key", k, MAX_STORAGE_KEY_BYTES)?;
                    check_bounded_bytes("snapshot.idb.value", v, MAX_STORAGE_VALUE_BYTES)?;
                }
            }
        }
        for (scope, reg) in &self.sw_registrations {
            reg.validate()?;
            if reg.origin != self.origin || scope != &reg.scope {
                return Err(Phase2ValidationError::InvalidFormat {
                    field: "snapshot.sw_registrations",
                    reason: "service worker registration does not match snapshot origin or scope key",
                });
            }
        }
        Ok(())
    }
}

/// Encodes and validates an [`OriginStorageSnapshot`] into bounded `MessagePack` bytes.
///
/// # Errors
///
/// Returns [`Phase2IpcError`] on validation failure, encoding failure, or size overflow.
pub fn encode_origin_snapshot(
    snapshot: &OriginStorageSnapshot,
    max_bytes: usize,
) -> Result<Vec<u8>, Phase2IpcError> {
    snapshot.validate()?;
    let bytes = rmp_serde::to_vec_named(snapshot)?;
    if bytes.is_empty() {
        return Err(Phase2IpcError::EmptyFrame);
    }
    if bytes.len() > max_bytes {
        return Err(Phase2IpcError::FrameTooLarge {
            len: bytes.len(),
            max: max_bytes,
        });
    }
    Ok(bytes)
}

/// Decodes and validates an [`OriginStorageSnapshot`] from bounded `MessagePack` bytes.
///
/// # Errors
///
/// Returns [`Phase2IpcError`] on empty/oversized input, malformed `MessagePack`,
/// unsupported version, or failed origin/schema validation.
pub fn decode_origin_snapshot(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<OriginStorageSnapshot, Phase2IpcError> {
    if bytes.is_empty() {
        return Err(Phase2IpcError::EmptyFrame);
    }
    if bytes.len() > max_bytes {
        return Err(Phase2IpcError::FrameTooLarge {
            len: bytes.len(),
            max: max_bytes,
        });
    }
    let snapshot: OriginStorageSnapshot = rmp_serde::from_slice(bytes)?;
    snapshot.validate()?;
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn sample_origin() -> StorageOriginKey {
        StorageOriginKey::new("https", "example.com", 443).expect("valid origin")
    }

    fn sample_sdp() -> String {
        "v=0\r\no=- 12345 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n".to_string()
    }

    #[test]
    fn origin_validation_and_traversal_rejection() {
        let valid = StorageOriginKey::new("https", "sub-1.example.com", 8443).expect("valid");
        let dir_key = valid.storage_dir_key().expect("dir key");
        assert!(dir_key.starts_with("origin_"));
        assert_eq!(dir_key.len(), 7 + 64);
        assert!(
            dir_key[7..]
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        );

        let ipv6 = StorageOriginKey::from_url_str("https://[::1]:8443/app").expect("valid ipv6");
        assert_eq!(ipv6.host, "[::1]");
        assert_eq!(ipv6.port, 8443);

        // Path traversal, bad schemes, port 0, uppercase, userinfo must all fail.
        let bad_origins = [
            StorageOriginKey {
                scheme: "https".into(),
                host: "../etc/passwd".into(),
                port: 443,
            },
            StorageOriginKey {
                scheme: "https".into(),
                host: "example.com/..".into(),
                port: 443,
            },
            StorageOriginKey {
                scheme: "https".into(),
                host: "example.com\\evil".into(),
                port: 443,
            },
            StorageOriginKey {
                scheme: "https".into(),
                host: "example.com%2f..".into(),
                port: 443,
            },
            StorageOriginKey {
                scheme: "file".into(),
                host: "localhost".into(),
                port: 1,
            },
            StorageOriginKey {
                scheme: "javascript".into(),
                host: "example.com".into(),
                port: 80,
            },
            StorageOriginKey {
                scheme: "https".into(),
                host: "EXAMPLE.COM".into(),
                port: 443,
            },
            StorageOriginKey {
                scheme: "https".into(),
                host: "example.com".into(),
                port: 0,
            },
            StorageOriginKey {
                scheme: "https".into(),
                host: "-bad.com".into(),
                port: 443,
            },
        ];
        for bad in &bad_origins {
            assert!(
                bad.validate().is_err(),
                "expected origin rejection for {bad:?}"
            );
            assert!(bad.storage_dir_key().is_err());
        }

        assert!(StorageOriginKey::from_url_str("https://user:pass@example.com/").is_err());
    }

    #[test]
    fn phase2_envelope_framing_roundtrip_and_version_rejection() {
        let msg = Phase2EngineToHost::IdbPutRecord(IdbPutRecord {
            request_id: 1,
            page_id: 7,
            origin: sample_origin(),
            db_name: "notes".into(),
            store_name: "items".into(),
            key: b"k1".to_vec(),
            value: b"hello".to_vec(),
            overwrite: true,
        });
        let env = Phase2Envelope::new(1, msg);
        let mut wire = Vec::new();
        write_phase2_frame(&mut wire, &env, MAX_MESSAGE_BYTES).expect("write frame");

        let mut cursor = Cursor::new(wire);
        let decoded: Phase2Envelope<Phase2EngineToHost> =
            read_phase2_frame(&mut cursor, MAX_MESSAGE_BYTES).expect("read frame");
        assert_eq!(decoded, env);

        let wrong_version = Phase2Envelope {
            version: PHASE2_PROTOCOL_VERSION + 1,
            seq: 2,
            payload: env.payload,
        };
        let err = encode_phase2_envelope(&wrong_version, MAX_MESSAGE_BYTES).unwrap_err();
        assert!(matches!(err, Phase2IpcError::UnsupportedVersion { .. }));
    }

    #[test]
    fn oversized_payloads_rejected_before_dispatch() {
        let huge_idb = IdbPutRecord {
            request_id: 1,
            page_id: 1,
            origin: sample_origin(),
            db_name: "db".into(),
            store_name: "s".into(),
            key: vec![1u8; MAX_STORAGE_KEY_BYTES + 1],
            value: vec![],
            overwrite: true,
        };
        assert!(matches!(
            huge_idb.validate(),
            Err(Phase2ValidationError::LengthExceeded { .. })
        ));

        let huge_sdp = RtcSetLocalDescription {
            request_id: 2,
            page_id: 1,
            peer_id: 10,
            sdp_type: RtcSdpType::Offer,
            sdp: format!("v=0\r\na={}", "x".repeat(MAX_RTC_SDP_BYTES)),
        };
        assert!(matches!(
            huge_sdp.validate(),
            Err(Phase2ValidationError::LengthExceeded { .. })
        ));

        let huge_ice = RtcAddIceCandidate {
            request_id: 3,
            page_id: 1,
            peer_id: 10,
            candidate: format!("candidate:{}", "a".repeat(MAX_RTC_ICE_CANDIDATE_BYTES)),
            sdp_mid: None,
            sdp_mline_index: None,
        };
        assert!(matches!(
            huge_ice.validate(),
            Err(Phase2ValidationError::LengthExceeded { .. })
        ));

        let huge_gpu = Gpu3dCreateContext {
            request_id: 4,
            page_id: 1,
            context_id: 99,
            api: Gpu3dApiKind::WebGpu,
            width: MAX_GPU3D_DIMENSION + 1,
            height: 64,
            alpha: true,
            depth: false,
            stencil: false,
            antialias: false,
        };
        assert!(matches!(
            huge_gpu.validate(),
            Err(Phase2ValidationError::InvalidDimensions { .. })
        ));

        // Oversized wire frame rejected before allocation.
        let mut bad_frame = Vec::new();
        let oversized_len = u32::try_from(MAX_MESSAGE_BYTES).expect("fits u32") + 1;
        bad_frame.extend_from_slice(&oversized_len.to_le_bytes());
        let mut cursor = Cursor::new(bad_frame);
        let err =
            read_phase2_frame::<_, Phase2EngineToHost>(&mut cursor, MAX_MESSAGE_BYTES).unwrap_err();
        assert!(matches!(err, Phase2IpcError::FrameTooLarge { .. }));
    }

    #[test]
    fn sw_same_origin_and_rtc_sdp_ice_syntax_validation() {
        let cross_origin_sw = SwRegister {
            request_id: 1,
            page_id: 1,
            origin: sample_origin(),
            scope: "https://evil.com/".into(),
            script_url: "https://example.com/sw.js".into(),
            update_via_cache: SwUpdateViaCache::Imports,
        };
        assert!(matches!(
            cross_origin_sw.validate(),
            Err(Phase2ValidationError::InvalidFormat { .. })
        ));

        let bad_sdp = RtcSetRemoteDescription {
            request_id: 2,
            page_id: 1,
            peer_id: 5,
            sdp_type: RtcSdpType::Answer,
            sdp: "not-an-sdp-line".into(),
        };
        assert!(matches!(
            bad_sdp.validate(),
            Err(Phase2ValidationError::InvalidFormat { .. })
        ));

        let bad_ice = RtcAddIceCandidate {
            request_id: 3,
            page_id: 1,
            peer_id: 5,
            candidate: "candidate:1 1 udp\r\ninjected".into(),
            sdp_mid: None,
            sdp_mline_index: Some(0),
        };
        assert!(matches!(
            bad_ice.validate(),
            Err(Phase2ValidationError::InvalidFormat { .. })
        ));
    }

    #[test]
    fn session_tracker_enforces_state_ownership_and_crash_revocation() {
        let mut tracker = Phase2SessionTracker::new();

        // Create GPU3D context on page 1.
        let create_gpu = Phase2Envelope::new(
            1,
            Phase2EngineToHost::Gpu3dCreateContext(Gpu3dCreateContext {
                request_id: 10,
                page_id: 1,
                context_id: 100,
                api: Gpu3dApiKind::WebGpu,
                width: 256,
                height: 256,
                alpha: true,
                depth: false,
                stencil: false,
                antialias: false,
            }),
        );
        tracker.on_engine_envelope(&create_gpu).expect("create gpu");

        // Cross-page access from page 2 must fail.
        let cross_gpu = Phase2Envelope::new(
            2,
            Phase2EngineToHost::Gpu3dPresentFrame(Gpu3dPresentFrame {
                request_id: 11,
                page_id: 2,
                context_id: 100,
                frame_generation: 1,
                target_image_id: 1,
            }),
        );
        assert!(matches!(
            tracker.on_engine_envelope(&cross_gpu),
            Err(Phase2SessionError::CrossPageGpu3dAccess { .. })
        ));

        // WebRTC invalid signaling transition (Answer from Stable) and premature ICE fail.
        let create_rtc = Phase2Envelope::new(
            2,
            Phase2EngineToHost::RtcCreatePeer(RtcCreatePeer {
                request_id: 12,
                page_id: 1,
                peer_id: 200,
                origin: sample_origin(),
                ice_servers: vec![],
                ice_transport_policy: RtcIceTransportPolicy::All,
            }),
        );
        tracker
            .on_engine_envelope(&create_rtc)
            .expect("create peer");

        let bad_answer = Phase2Envelope::new(
            3,
            Phase2EngineToHost::RtcSetLocalDescription(RtcSetLocalDescription {
                request_id: 13,
                page_id: 1,
                peer_id: 200,
                sdp_type: RtcSdpType::Answer,
                sdp: sample_sdp(),
            }),
        );
        assert!(matches!(
            tracker.on_engine_envelope(&bad_answer),
            Err(Phase2SessionError::InvalidRtcStateTransition { .. })
        ));

        let premature_ice = Phase2Envelope::new(
            3,
            Phase2EngineToHost::RtcAddIceCandidate(RtcAddIceCandidate {
                request_id: 14,
                page_id: 1,
                peer_id: 200,
                candidate: "candidate:1 1 udp 2122260223 192.0.2.1 54400 typ host".into(),
                sdp_mid: Some("0".into()),
                sdp_mline_index: Some(0),
            }),
        );
        assert!(matches!(
            tracker.on_engine_envelope(&premature_ice),
            Err(Phase2SessionError::InvalidRtcStateTransition { .. })
        ));

        // Revoke page 1 cleans up in-flight requests, GPU3D contexts, and WebRTC peers.
        let report = tracker.revoke_page(1);
        assert_eq!(report.aborted_requests, vec![10, 12]);
        assert_eq!(report.revoked_gpu3d_contexts, vec![100]);
        assert_eq!(report.revoked_rtc_peers, vec![200]);
        assert_eq!(tracker.in_flight_count(), 0);
        assert_eq!(tracker.active_gpu3d_context_count(), 0);
        assert_eq!(tracker.active_rtc_peer_count(), 0);
    }
}
