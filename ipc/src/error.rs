//! Typed error definitions for the Monel IPC protocol.

use thiserror::Error;

/// Framing, transport, serialization, and validation errors at the IPC boundary.
#[derive(Debug, Error)]
pub enum IpcError {
    /// The peer closed the stream cleanly at a frame boundary.
    #[error("IPC connection closed cleanly")]
    ConnectionClosed,

    /// The stream ended in the middle of a length prefix or payload.
    #[error("IPC stream ended with a truncated frame")]
    TruncatedFrame,

    /// Underlying I/O error while reading or writing a frame.
    #[error("IPC I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// A frame declared a zero-byte payload.
    #[error("IPC frame length must be non-zero")]
    EmptyFrame,

    /// A frame exceeded the configured maximum payload size before allocation.
    #[error("IPC frame length {len} exceeds maximum allowed {max} bytes")]
    FrameTooLarge {
        /// Declared or encoded frame length in bytes.
        len: usize,
        /// Maximum allowed frame length in bytes.
        max: usize,
    },

    /// Configured limit exceeds the protocol hard maximum.
    #[error("configured frame limit {limit} must be in 1..={max}")]
    InvalidFrameLimit {
        /// Requested frame limit in bytes.
        limit: usize,
        /// Hard protocol ceiling in bytes.
        max: usize,
    },

    /// Envelope protocol version does not match [`crate::PROTOCOL_VERSION`].
    #[error("unsupported IPC protocol version {actual} (expected {expected})")]
    UnsupportedVersion {
        /// Supported protocol version.
        expected: u32,
        /// Version received on the wire.
        actual: u32,
    },

    /// `MessagePack` encoding failed.
    #[error("failed to encode IPC MessagePack payload: {0}")]
    Encode(#[from] rmp_serde::encode::Error),

    /// `MessagePack` decoding failed due to malformed or schema-violating wire data.
    #[error("malformed IPC MessagePack payload: {0}")]
    Decode(#[from] rmp_serde::decode::Error),

    /// Payload decoded syntactically but failed semantic or bounds validation.
    #[error("IPC payload validation failed: {0}")]
    Validation(#[from] ValidationError),
}

/// Semantic, numeric, and explicit-bounds validation failures for IPC messages and draw ops.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ValidationError {
    /// A protocol version field did not match [`crate::PROTOCOL_VERSION`].
    #[error("protocol version mismatch: expected {expected}, received {actual}")]
    UnsupportedVersion {
        /// Expected protocol version.
        expected: u32,
        /// Actual protocol version.
        actual: u32,
    },

    /// A required non-zero identifier was zero.
    #[error("{field} must be non-zero")]
    ZeroIdentifier {
        /// Name of the offending identifier field.
        field: &'static str,
    },

    /// A string or byte buffer exceeded its protocol bound.
    #[error("{field} length {len} exceeds maximum {max} bytes")]
    LengthExceeded {
        /// Name of the offending field.
        field: &'static str,
        /// Observed length.
        len: usize,
        /// Maximum permitted length.
        max: usize,
    },

    /// A required string or collection was empty.
    #[error("{field} must not be empty")]
    EmptyField {
        /// Name of the offending field.
        field: &'static str,
    },

    /// A floating-point value was NaN, infinite, or outside its valid domain.
    #[error("invalid floating-point value for {field}: {value}")]
    InvalidFloat {
        /// Name of the offending field.
        field: &'static str,
        /// Offending numeric value.
        value: f64,
    },

    /// A viewport or image dimension was zero or exceeded [`crate::MAX_VIEWPORT_DIM`].
    #[error("invalid {field} dimensions {width}x{height} (max {max})")]
    InvalidDimensions {
        /// Field or message context.
        field: &'static str,
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
        /// Maximum permitted dimension.
        max: u32,
    },

    /// An integer value fell outside its allowed range.
    #[error("value {value} for {field} is out of range ({min}..={max})")]
    OutOfRange {
        /// Name of the offending field.
        field: &'static str,
        /// Observed value.
        value: u64,
        /// Minimum allowed value.
        min: u64,
        /// Maximum allowed value.
        max: u64,
    },

    /// A bitmask contained undocumented or reserved bits.
    #[error("unknown bits 0x{bits:02x} set in {field}")]
    InvalidBitmask {
        /// Name of the offending bitmask field.
        field: &'static str,
        /// Unexpected bits.
        bits: u8,
    },

    /// A byte buffer did not match the exact length required by image dimensions and pixel format.
    #[error("{field} byte length {actual} does not match expected {expected}")]
    ByteLengthMismatch {
        /// Field name.
        field: &'static str,
        /// Expected byte length.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },

    /// Inline payload and shared-memory lease transport were either both empty or both populated.
    #[error("{field} must specify exactly one of inline bytes or shm_lease")]
    AmbiguousBlobTransport {
        /// Message or field context.
        field: &'static str,
    },

    /// An `ShmSliceRef` had an invalid range or overflowed.
    #[error("invalid shared-memory slice (lease_id={lease_id}, offset={offset}, len={len})")]
    InvalidShmSlice {
        /// Lease identifier.
        lease_id: u64,
        /// Byte offset inside the lease.
        offset: u64,
        /// Byte length of the slice.
        len: u64,
    },

    /// Draw operation count exceeded [`crate::MAX_DRAW_OPS_PER_FRAME`].
    #[error("frame contains {count} draw operations, exceeding maximum {max}")]
    TooManyDrawOps {
        /// Number of operations in the frame.
        count: usize,
        /// Maximum permitted operations per frame.
        max: usize,
    },

    /// Validation failed on a specific draw operation index.
    #[error("invalid draw operation at index {index}: {reason}")]
    InvalidDrawOp {
        /// Zero-based index into `ops`.
        index: usize,
        /// Detailed failure message.
        reason: String,
    },

    /// `Save`/`Restore` or `BeginTransparencyLayer`/`EndTransparencyLayer` nesting was invalid.
    #[error("unbalanced graphics state stack at draw operation index {index}: {reason}")]
    UnbalancedStateStack {
        /// Operation index where the mismatch was detected, or `ops.len()` at end-of-frame.
        index: usize,
        /// Detailed mismatch reason.
        reason: &'static str,
    },

    /// Graphics state stack exceeded maximum nesting depth.
    #[error("graphics state stack depth exceeded maximum {max} at draw operation index {index}")]
    StateStackOverflow {
        /// Operation index where overflow occurred.
        index: usize,
        /// Maximum allowed depth.
        max: usize,
    },

    /// A draw operation referenced an unregistered font or image resource.
    #[error("draw operation at index {index} referenced unregistered {resource_kind} id {id}")]
    UnregisteredResource {
        /// Operation index.
        index: usize,
        /// Kind of resource (`"font"` or `"image"`).
        resource_kind: &'static str,
        /// Unregistered resource identifier.
        id: u64,
    },

    /// A Phase 2 payload failed strict bounds or format validation.
    #[error("phase2 payload validation failed: {0}")]
    Phase2(#[from] crate::phase2::Phase2ValidationError),

    /// A string or structured field failed semantic format validation.
    #[error("invalid value for {field}: {reason}")]
    InvalidValue {
        /// Name of the offending field.
        field: &'static str,
        /// Precise reason for rejection.
        reason: &'static str,
    },
}

/// Errors returned by [`crate::LeaseTable`] when acquiring, transferring, or releasing leases.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LeaseError {
    /// Requested lease ID was zero.
    #[error("lease_id must be non-zero")]
    ZeroLeaseId,

    /// Lease byte length was zero or exceeded [`crate::MAX_SHM_LEASE_BYTES`].
    #[error("lease byte length {byte_len} is out of bounds (1..={max})")]
    InvalidByteLength {
        /// Requested length in bytes.
        byte_len: usize,
        /// Maximum permitted length in bytes.
        max: usize,
    },

    /// Active lease table reached [`crate::MAX_ACTIVE_LEASES`].
    #[error("active lease limit {max} reached")]
    TooManyActiveLeases {
        /// Maximum concurrent active leases.
        max: usize,
    },

    /// Attempted to register a lease ID that is already active.
    #[error("lease {lease_id} is already active")]
    DuplicateLeaseId {
        /// Conflicting lease identifier.
        lease_id: u64,
    },

    /// Attempted to release or reference a lease ID that was never issued.
    #[error("unknown lease {lease_id}")]
    UnknownLease {
        /// Unknown lease identifier.
        lease_id: u64,
    },

    /// Attempted to release or reuse a lease ID that was already released.
    #[error("lease {lease_id} was already released")]
    DoubleRelease {
        /// Already-released lease identifier.
        lease_id: u64,
    },

    /// Attempted to release or reuse a lease that was revoked (e.g. after engine crash or page close).
    #[error("lease {lease_id} was revoked")]
    LeaseRevoked {
        /// Revoked lease identifier.
        lease_id: u64,
    },

    /// A shared-memory slice fell outside the bounds of its active lease.
    #[error(
        "shm slice offset {offset} + len {len} exceeds lease {lease_id} size {lease_len} bytes"
    )]
    SliceOutOfBounds {
        /// Lease identifier.
        lease_id: u64,
        /// Requested offset.
        offset: u64,
        /// Requested length.
        len: u64,
        /// Active lease size in bytes.
        lease_len: usize,
    },
}

/// Protocol state machine errors returned by [`crate::ProtocolSession`].
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SessionError {
    /// Payload failed message or draw-op validation before dispatch.
    #[error("message validation failed: {0}")]
    Validation(#[from] ValidationError),

    /// Lease transition failed.
    #[error("lease violation: {0}")]
    Lease(#[from] LeaseError),

    /// Envelope protocol version did not match [`crate::PROTOCOL_VERSION`].
    #[error("envelope version {actual} does not match expected {expected}")]
    UnsupportedVersion {
        /// Expected protocol version.
        expected: u32,
        /// Received protocol version.
        actual: u32,
    },

    /// Envelope sequence number was not strictly increasing.
    #[error("non-monotonic {direction} sequence number {actual} (last seen {last})")]
    NonMonotonicSequence {
        /// Direction label (`"host->engine"` or `"engine->host"`).
        direction: &'static str,
        /// Last accepted sequence number.
        last: u64,
        /// Received sequence number.
        actual: u64,
    },

    /// Command is illegal in the current session lifecycle state.
    #[error("out-of-state message {message} while session is {state}")]
    OutOfState {
        /// Variant name of the rejected message.
        message: &'static str,
        /// Current session state label.
        state: &'static str,
    },

    /// Active page count exceeded the session limit.
    #[error("active page limit {max} reached")]
    TooManyPages {
        /// Maximum active pages.
        max: usize,
    },

    /// Attempted to create a page with an already-active `page_id`.
    #[error("page {page_id} already exists")]
    DuplicatePage {
        /// Conflicting page identifier.
        page_id: u64,
    },

    /// Referenced a `page_id` that is not currently open.
    #[error("unknown or closed page {page_id}")]
    UnknownPage {
        /// Unknown page identifier.
        page_id: u64,
    },

    /// Attempted to reuse an in-flight request identifier.
    #[error("duplicate in-flight {kind} request_id {request_id}")]
    DuplicateRequest {
        /// Kind of request (`"fetch"`, `"eval_js"`, `"canvas_readback"`).
        kind: &'static str,
        /// Conflicting request identifier.
        request_id: u64,
    },

    /// Referenced a request identifier that is not currently in flight.
    #[error("unknown {kind} request_id {request_id}")]
    UnknownRequest {
        /// Kind of request (`"fetch"`, `"eval_js"`, `"canvas_readback"`).
        kind: &'static str,
        /// Unknown request identifier.
        request_id: u64,
    },

    /// Fetch response chunk/complete arrived before `FetchResponseHead`, or head arrived twice.
    #[error("invalid fetch response sequence for request_id {request_id}: {reason}")]
    InvalidFetchState {
        /// Fetch request identifier.
        request_id: u64,
        /// Explanation of the ordering violation.
        reason: &'static str,
    },

    /// `CommitFrame` or `CommitLayerTree` carried a frame generation less than or equal to the last committed generation.
    #[error("non-monotonic frame generation {actual} for page {page_id} (last committed {last})")]
    StaleFrameGeneration {
        /// Page identifier.
        page_id: u64,
        /// Last accepted frame generation.
        last: u64,
        /// Received frame generation.
        actual: u64,
    },

    /// Active Remote 2D Canvas count exceeded [`crate::MAX_CANVASES_PER_PAGE`].
    #[error("active Remote 2D Canvas limit {max} reached on page {page_id}")]
    TooManyCanvases {
        /// Page identifier.
        page_id: u64,
        /// Maximum active canvases per page.
        max: usize,
    },

    /// Attempted to create a Remote 2D Canvas with an already-active `canvas_id` on the page.
    #[error("canvas {canvas_id} already exists on page {page_id}")]
    DuplicateCanvas {
        /// Page identifier.
        page_id: u64,
        /// Conflicting canvas identifier.
        canvas_id: u64,
    },

    /// Referenced a Remote 2D Canvas that is not active on the page.
    #[error("unknown or destroyed canvas {canvas_id} on page {page_id}")]
    UnknownCanvas {
        /// Page identifier.
        page_id: u64,
        /// Unknown canvas identifier.
        canvas_id: u64,
    },

    /// `Canvas2DCommitOps` carried a generation less than or equal to the last committed generation.
    #[error(
        "non-monotonic canvas generation {actual} for canvas {canvas_id} on page {page_id} (last committed {last})"
    )]
    StaleCanvasGeneration {
        /// Page identifier.
        page_id: u64,
        /// Canvas identifier.
        canvas_id: u64,
        /// Last accepted canvas generation.
        last: u64,
        /// Received canvas generation.
        actual: u64,
    },

    /// A `Canvas2DPutPixels` or `Canvas2DReadbackRequest` rectangle fell outside the canvas bounds.
    #[error(
        "region ({x},{y} {width}x{height}) exceeds canvas {canvas_id} bounds {canvas_width}x{canvas_height}"
    )]
    CanvasBoundsExceeded {
        /// Canvas identifier.
        canvas_id: u64,
        /// Region X offset.
        x: u32,
        /// Region Y offset.
        y: u32,
        /// Region width.
        width: u32,
        /// Region height.
        height: u32,
        /// Backing canvas width.
        canvas_width: u32,
        /// Backing canvas height.
        canvas_height: u32,
    },

    /// Active retained layer count exceeded [`crate::MAX_LAYERS_PER_PAGE`].
    #[error("active retained layer limit {max} reached on page {page_id}")]
    TooManyLayers {
        /// Page identifier.
        page_id: u64,
        /// Maximum active layers per page.
        max: usize,
    },

    /// Attempted to create a layer with an already-active `layer_id` on the page.
    #[error("layer {layer_id} already exists on page {page_id}")]
    DuplicateLayer {
        /// Page identifier.
        page_id: u64,
        /// Conflicting layer identifier.
        layer_id: u64,
    },

    /// Referenced a layer identifier that is not active on the page.
    #[error("unknown or destroyed layer {layer_id} on page {page_id}")]
    UnknownLayer {
        /// Page identifier.
        page_id: u64,
        /// Unknown layer identifier.
        layer_id: u64,
    },
}
