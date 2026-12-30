//! Memory-safe, typed, bounded IPC wire protocol between Monel Process 1
//! (safe Rust host) and Process 2 (sandboxed C++ `monel-webcore` daemon).
//!
//! # Wire Format
//! - Transport framing: 4-byte little-endian `u32` byte length prefix followed by
//!   a `MessagePack` named-map payload (`{"version": 3, "seq": u64, "payload": ...}`).
//! - Byte buffers (`sfnt_bytes`, `pixels`, `data`, `body`, `rgba`) are encoded as
//!   compact `MessagePack` `bin` payloads and decoded from either `bin` or integer arrays.
//! - Hard size limits are enforced before allocating payload buffers or deserializing.

#![forbid(unsafe_code)]

pub mod draw;
pub mod error;
pub mod framing;
pub mod layers;
pub mod lease;
pub mod messages;
pub mod packed_draw;
pub mod phase2;
pub mod session;
pub(crate) mod wire_bytes;

/// Current wire protocol version enforced on every [`IpcEnvelope`], `Hello`, and `Ready`.
pub const PROTOCOL_VERSION: u32 = 5;

/// Hard maximum `MessagePack` frame payload size (8 MiB). Larger blobs use shared-memory leases.
pub const MAX_MESSAGE_BYTES: usize = 8 * 1024 * 1024;

/// Maximum UTF-8 byte length of any URL string in IPC messages (256 KiB).
pub const MAX_URL_BYTES: usize = 256 * 1024;

/// Maximum number of [`DrawOp`] elements permitted in a single `CommitFrame`.
pub const MAX_DRAW_OPS_PER_FRAME: usize = 250_000;

/// Maximum viewport, image, or video-plane width or height in pixels.
pub const MAX_VIEWPORT_DIM: u32 = 16_384;

/// Maximum number of concurrently active resource leases in [`LeaseTable`].
pub const MAX_ACTIVE_LEASES: usize = 4096;

/// Maximum byte size of a single shared-memory lease (64 MiB).
pub const MAX_SHM_LEASE_BYTES: usize = 64 * 1024 * 1024;

/// Maximum allowed device scale factor.
pub const MAX_SCALE: f32 = 16.0;

/// Minimum allowed page zoom factor.
pub const MIN_ZOOM: f32 = 0.1;

/// Maximum allowed page zoom factor.
pub const MAX_ZOOM: f32 = 10.0;

/// Maximum number of HTTP headers in a single fetch request or response head.
pub const MAX_HEADERS: usize = 1024;

/// Maximum UTF-8 byte length of an HTTP header name.
pub const MAX_HEADER_NAME_BYTES: usize = 1024;

/// Maximum UTF-8 byte length of an HTTP header value (64 KiB).
pub const MAX_HEADER_VALUE_BYTES: usize = 64 * 1024;

/// Maximum UTF-8 byte length of a document title.
pub const MAX_TITLE_BYTES: usize = 4 * 1024;

/// Square edge of the rasterized favicon in pixels (16 points at 2x).
/// `FaviconChanged::rgba` must carry exactly `FAVICON_SIDE * FAVICON_SIDE * 4` bytes.
pub const FAVICON_SIDE: u32 = 32;

/// Maximum UTF-8 byte length of an error message.
pub const MAX_ERROR_BYTES: usize = 16 * 1024;

/// Maximum UTF-8 byte length of a single text/IME input event.
pub const MAX_TEXT_INPUT_BYTES: usize = 64 * 1024;

/// Maximum UTF-8 byte length of a `KeyboardEvent.key` or `code` string.
pub const MAX_KEY_BYTES: usize = 256;

/// Maximum number of path segments in a single `ClipPath`, `FillPath`, or `StrokePath` op.
pub const MAX_PATH_ELEMENTS_PER_OP: usize = 65_536;

/// Maximum number of positioned glyphs in a single `DrawGlyphs` op.
pub const MAX_GLYPHS_PER_RUN: usize = 65_536;

/// Maximum number of variable-font axes in a single `DrawGlyphs` op.
pub const MAX_VARIATIONS_PER_RUN: usize = 64;

/// Maximum number of stops in a single linear or radial gradient op.
pub const MAX_GRADIENT_STOPS: usize = 4096;

/// Maximum number of elements in a stroke dash pattern.
pub const MAX_DASH_PATTERN_LEN: usize = 256;

/// Maximum combined `Save` + `BeginTransparencyLayer` nesting depth within one frame.
pub const MAX_STATE_STACK_DEPTH: usize = 1024;

/// Maximum number of simultaneously open pages per [`ProtocolSession`].
pub const MAX_ACTIVE_PAGES: usize = 1024;

/// Maximum UTF-8 byte length of a `WebSocket` URL (`ws://` or `wss://`).
pub const MAX_WS_URL_BYTES: usize = 64 * 1024;

/// Maximum byte length of a single `WebSocket` message payload (4 MiB).
pub const MAX_WS_DATA_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of subprotocols requested in `WsConnect`.
pub const MAX_WS_PROTOCOLS: usize = 16;

/// Maximum UTF-8 byte length of a `WebSocket` subprotocol or extensions header value.
pub const MAX_WS_HEADER_BYTES: usize = 1024;

/// Maximum UTF-8 byte length of a `WebSocket` close reason string.
pub const MAX_WS_REASON_BYTES: usize = 1024;

/// Bit prefix for Remote 2D Canvas GPU slots (`CANVAS_2D_IMAGE_ID_BASE | canvas_id`).
pub const CANVAS_2D_IMAGE_ID_BASE: u64 = 0x2000_0000_0000_0000;

/// Bit prefix for Remote 3D / WebGL / WebGPU GPU slots (`GPU_3D_IMAGE_ID_BASE | surface_id`).
pub const GPU_3D_IMAGE_ID_BASE: u64 = 0x4000_0000_0000_0000;

/// Bit prefix for host-decoded media video slots (`VIDEO_IMAGE_ID_BASE | player_id`).
pub const VIDEO_IMAGE_ID_BASE: u64 = 0x8000_0000_0000_0000;

/// Upper-nibble mask separating disjoint GPU texture slot namespaces.
pub const GPU_SLOT_NAMESPACE_MASK: u64 = 0xF000_0000_0000_0000;

/// Maximum width or height in pixels of a Remote 2D Canvas (`8192`).
pub const MAX_CANVAS_2D_DIM: u32 = 8_192;

/// Maximum backing byte size of a single Remote 2D Canvas (`64 MiB`).
pub const MAX_CANVAS_2D_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of simultaneously active Remote 2D Canvases per page (`2048`).
pub const MAX_CANVASES_PER_PAGE: usize = 2048;

/// Maximum number of retained compositing layers active on a single page (`4096`).
pub const MAX_LAYERS_PER_PAGE: usize = 4096;

/// Maximum number of [`LayerMutation`] items permitted in a single `CommitLayerTree` (`2048`).
pub const MAX_LAYER_MUTATIONS_PER_COMMIT: usize = 2048;

/// Maximum number of direct children permitted on one layer or in `root_layers` (`4096`).
pub const MAX_LAYER_CHILDREN: usize = 4096;

/// Maximum Gaussian blur or backdrop-blur sigma permitted on a retained layer (`256.0`).
pub const MAX_LAYER_BLUR_SIGMA: f32 = 256.0;

/// Maximum number of compositor-accelerated CSS animations per retained layer (`16`).
pub const MAX_ANIMATIONS_PER_LAYER: usize = 16;

/// Maximum number of keyframes per compositor-accelerated layer animation (`64`).
pub const MAX_KEYFRAMES_PER_ANIMATION: usize = 64;

/// Computes the disjoint GPU image slot identifier (`0x2000_0000_0000_0000 | canvas_id`)
/// for a Remote 2D Canvas.
pub const fn canvas_2d_image_id(canvas_id: u64) -> u64 {
    CANVAS_2D_IMAGE_ID_BASE | (canvas_id & !GPU_SLOT_NAMESPACE_MASK)
}

/// Semantic and explicit-bounds validation enforced on every IPC message prior to dispatch.
pub trait Validate {
    /// Validates all fields and protocol invariants of `self`.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] when any bound, identifier, or numeric invariant fails.
    fn validate(&self) -> Result<(), error::ValidationError>;
}

pub use draw::{
    BlendMode, CircularArc, ColorF32, ColorSpace, CompositeOperator, CornerRadii, DrawOp, FillRule,
    GradientSpread, GradientStop, ImageSampling, PathElement, PositionedGlyph, RectF64,
    SceneReplay, SceneReplaySummary, StrokeCap, StrokeJoin, StrokeStyle, Transform2d,
    VariationSetting, VideoPlaneFormat, validate_draw_ops,
};
pub use error::{IpcError, LeaseError, SessionError, ValidationError};
pub use framing::{
    AsyncFrameReader, AsyncFrameWriter, FrameReader, FrameWriter, IpcEnvelope,
    decode_envelope_with_limit, encode_envelope_with_limit, read_frame, read_frame_async,
    read_frame_async_with_limit, read_frame_with_limit, write_frame, write_frame_async,
    write_frame_async_with_limit, write_frame_with_limit,
};
pub use layers::{
    LayerAnimation, LayerAnimationDirection, LayerAnimationFillMode, LayerAnimationKeyframe,
    LayerAnimationValue, LayerContentKind, LayerMutation, LayerProperties, LayerTimingFunction,
    ScrollRoot, validate_layer_tree_acyclic,
};
pub use lease::{LeaseKind, LeaseMetadata, LeaseTable, LeaseToken};
pub use messages::{
    CursorKind, EngineToHost, HostToEngine, ImagePixelFormat, MODIFIER_ALT, MODIFIER_CAPS_LOCK,
    MODIFIER_CONTROL, MODIFIER_META, MODIFIER_REPEAT, MODIFIER_SHIFT, MODIFIER_VALID_MASK,
    MediaControlAction, PointerButtonKind, ShmSliceRef,
};
pub use packed_draw::{
    decode_packed_draw_ops, encode_packed_draw_ops, for_each_packed_draw_op,
    validate_packed_draw_ops, validate_packed_draw_ops_with_resources,
};
pub use phase2::{
    Gpu3dApiKind, Gpu3dCommand, Gpu3dCreateContext, Gpu3dDestroyContext, Gpu3dErrorCode,
    Gpu3dPresentFrame, Gpu3dReply, Gpu3dSubmitCommands, IdbClearStore, IdbDeleteRecord,
    IdbGetRecord, IdbListKeys, IdbOpenDb, IdbPutRecord, IdbReply, LocalStorageReply,
    LocalStorageRequest, OriginStorageSnapshot, PHASE2_PROTOCOL_VERSION, PersistedIdbDatabase,
    Phase2EngineToHost, Phase2Envelope, Phase2HostToEngine, Phase2IpcError, Phase2RevocationReport,
    Phase2SessionError, Phase2SessionTracker, Phase2Validate, Phase2ValidationError,
    RtcAddIceCandidate, RtcClosePeer, RtcCreatePeer, RtcDataChannelPayload, RtcErrorCode, RtcEvent,
    RtcIceConnectionState, RtcIceServerConfig, RtcIceTransportPolicy, RtcSdpType,
    RtcSendDataChannel, RtcSetLocalDescription, RtcSetRemoteDescription, RtcSignalingState,
    STORAGE_SNAPSHOT_VERSION, StorageErrorCode, StorageOriginKey, SwErrorCode, SwFetchDisposition,
    SwFetchIntercept, SwLifecycleState, SwLookup, SwPostMessage, SwRegister, SwRegistrationRecord,
    SwReply, SwUnregister, SwUpdateViaCache, decode_origin_snapshot, decode_phase2_envelope,
    encode_origin_snapshot, encode_phase2_envelope, read_phase2_frame, transition_local_sdp,
    transition_remote_sdp, validate_ice_candidate_payload, validate_sdp_payload,
    write_phase2_frame,
};
pub use session::{
    Canvas2DSessionState, CrashRevocationReport, PageSessionState, ProtocolSession, SessionState,
};
