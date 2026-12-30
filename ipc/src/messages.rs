//! Typed IPC messages exchanged between the safe Rust host and the
//! sandboxed `WebCore` engine daemon.

use serde::{Deserialize, Serialize};

use crate::draw::{
    ColorSpace, DrawOp, check_finite_f32, check_finite_f64, check_unit_f32, validate_draw_ops,
};
use crate::error::ValidationError;
use crate::layers::{LayerMutation, ScrollRoot, validate_commit_layer_tree_payload};
use crate::{
    FAVICON_SIDE, GPU_SLOT_NAMESPACE_MASK, MAX_CANVAS_2D_BYTES, MAX_CANVAS_2D_DIM,
    MAX_DRAW_OPS_PER_FRAME, MAX_ERROR_BYTES, MAX_HEADER_NAME_BYTES, MAX_HEADER_VALUE_BYTES,
    MAX_HEADERS, MAX_KEY_BYTES, MAX_MESSAGE_BYTES, MAX_SCALE, MAX_SHM_LEASE_BYTES,
    MAX_TEXT_INPUT_BYTES, MAX_TITLE_BYTES, MAX_URL_BYTES, MAX_VIEWPORT_DIM, MAX_WS_DATA_BYTES,
    MAX_WS_HEADER_BYTES, MAX_WS_PROTOCOLS, MAX_WS_REASON_BYTES, MAX_WS_URL_BYTES, MAX_ZOOM,
    MIN_ZOOM, PROTOCOL_VERSION, Validate,
};

/// Keyboard modifier bit: Shift.
pub const MODIFIER_SHIFT: u8 = 1 << 0;
/// Keyboard modifier bit: Control.
pub const MODIFIER_CONTROL: u8 = 1 << 1;
/// Keyboard modifier bit: Alt / Option.
pub const MODIFIER_ALT: u8 = 1 << 2;
/// Keyboard modifier bit: Meta / Command / Super.
pub const MODIFIER_META: u8 = 1 << 3;
/// Keyboard modifier bit: Caps Lock active.
pub const MODIFIER_CAPS_LOCK: u8 = 1 << 4;
/// Keyboard modifier bit: auto-repeat key event.
pub const MODIFIER_REPEAT: u8 = 1 << 5;
/// Bitmask of all documented keyboard modifier flags.
pub const MODIFIER_VALID_MASK: u8 = MODIFIER_SHIFT
    | MODIFIER_CONTROL
    | MODIFIER_ALT
    | MODIFIER_META
    | MODIFIER_CAPS_LOCK
    | MODIFIER_REPEAT;

/// Mouse or pointer button kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PointerButtonKind {
    /// Primary (usually left) button.
    Primary,
    /// Middle (wheel click) button.
    Middle,
    /// Secondary (usually right) button.
    Secondary,
    /// Browser history back button.
    Back,
    /// Browser history forward button.
    Forward,
}

/// Cursor icon requested by `WebCore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CursorKind {
    /// Platform default arrow cursor.
    #[default]
    Default,
    /// Interactive pointer (hand).
    Pointer,
    /// Horizontal text I-beam.
    Text,
    /// Vertical text I-beam.
    VerticalText,
    /// Crosshair selection cursor.
    Crosshair,
    /// Four-way move cursor.
    Move,
    /// Prohibited / not-allowed cursor.
    NotAllowed,
    /// Busy wait cursor.
    Wait,
    /// Background activity progress cursor.
    Progress,
    /// Contextual help cursor.
    Help,
    /// Open hand grab cursor.
    Grab,
    /// Closed hand grabbing cursor.
    Grabbing,
    /// Zoom-in magnifier.
    ZoomIn,
    /// Zoom-out magnifier.
    ZoomOut,
    /// North edge resize.
    ResizeN,
    /// South edge resize.
    ResizeS,
    /// East edge resize.
    ResizeE,
    /// West edge resize.
    ResizeW,
    /// Northeast corner resize.
    ResizeNe,
    /// Northwest corner resize.
    ResizeNw,
    /// Southeast corner resize.
    ResizeSe,
    /// Southwest corner resize.
    ResizeSw,
    /// Horizontal resize.
    ResizeEw,
    /// Vertical resize.
    ResizeNs,
    /// Diagonal NE-SW resize.
    ResizeNesw,
    /// Diagonal NW-SE resize.
    ResizeNwse,
    /// Table column resize.
    ColResize,
    /// Table row resize.
    RowResize,
    /// Omnidirectional scroll cursor.
    AllScroll,
    /// Copy drag operation.
    Copy,
    /// Alias / link drag operation.
    Alias,
    /// Context menu indicator.
    ContextMenu,
    /// Spreadsheet cell selection cursor.
    Cell,
    /// Hidden cursor (`cursor: none`).
    None,
}

/// Pixel format for registered raster images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ImagePixelFormat {
    /// Premultiplied 8-bit RGBA (4 bytes per pixel).
    Rgba8,
    /// Straight-alpha 8-bit RGBA (4 bytes per pixel).
    Rgba8Unpremultiplied,
    /// Premultiplied 8-bit BGRA (4 bytes per pixel).
    Bgra8,
    /// Opaque 8-bit BGRX (4 bytes per pixel).
    Bgrx8,
    /// Packed 10-bit RGB + 2-bit alpha (4 bytes per pixel).
    Rgb10,
    /// Packed 10-bit RGB with alpha (4 bytes per pixel).
    Rgb10A8,
    /// Half-precision floating-point RGBA (8 bytes per pixel).
    Rgba16F,
}

impl ImagePixelFormat {
    /// Returns the number of bytes per pixel for this format.
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8
            | Self::Rgba8Unpremultiplied
            | Self::Bgra8
            | Self::Bgrx8
            | Self::Rgb10
            | Self::Rgb10A8 => 4,
            Self::Rgba16F => 8,
        }
    }
}

/// Reference to a bounded byte slice inside a leased shared-memory buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShmSliceRef {
    /// Identifier of the shared-memory lease (`> 0`).
    pub lease_id: u64,
    /// Byte offset from the start of the lease.
    pub offset: u64,
    /// Byte length of the referenced slice (`1..=MAX_SHM_LEASE_BYTES`).
    pub len: u64,
}

impl ShmSliceRef {
    /// Validates non-zero lease ID, non-zero length, overflow-free end offset,
    /// and compliance with [`MAX_SHM_LEASE_BYTES`].
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidShmSlice`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), ValidationError> {
        let max_bytes = MAX_SHM_LEASE_BYTES as u64;
        if self.lease_id == 0 || self.len == 0 || self.len > max_bytes {
            return Err(ValidationError::InvalidShmSlice {
                lease_id: self.lease_id,
                offset: self.offset,
                len: self.len,
            });
        }
        match self.offset.checked_add(self.len) {
            Some(end) if end <= max_bytes => Ok(()),
            _ => Err(ValidationError::InvalidShmSlice {
                lease_id: self.lease_id,
                offset: self.offset,
                len: self.len,
            }),
        }
    }

    /// Returns the exclusive end offset (`offset + len`) if it does not overflow.
    pub const fn checked_end(&self) -> Option<u64> {
        self.offset.checked_add(self.len)
    }
}

/// Playback control action dispatched from Process 2 (`WebCore`) to Process 1 (`MediaBroker`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action")]
pub enum MediaControlAction {
    /// Starts or resumes playback.
    Play,
    /// Pauses playback.
    Pause,
    /// Resets the player session to an empty idle state.
    Reset,
    /// Seeks to `seconds` on the media timeline.
    Seek {
        /// Player-local request identifier, never reused by the sender.
        request_id: std::num::NonZeroU64,
        /// Target timeline timestamp in seconds (`>= 0.0`, finite).
        seconds: f64,
    },
    /// Sets playback rate multiplier.
    SetRate {
        /// Playback rate multiplier (`0.0..=16.0`, finite).
        rate: f64,
    },
    /// Sets output audio volume (`0.0..=1.0`).
    SetVolume {
        /// Volume multiplier in `0.0..=1.0`.
        volume: f64,
    },
    /// Sets output audio mute state.
    SetMuted {
        /// `true` to mute audio output.
        muted: bool,
    },
}

impl MediaControlAction {
    /// Validates numeric fields of a media control action.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] if a floating-point field is non-finite or out of range.
    pub fn validate(&self) -> Result<(), ValidationError> {
        match *self {
            Self::Play | Self::Pause | Self::Reset | Self::SetMuted { .. } => Ok(()),
            Self::Seek { seconds, .. } => {
                check_finite_f64(seconds, "media.seek.seconds")?;
                if std::time::Duration::try_from_secs_f64(seconds).is_err() {
                    return Err(ValidationError::InvalidFloat {
                        field: "media.seek.seconds",
                        value: seconds,
                    });
                }
                Ok(())
            }
            Self::SetRate { rate } => {
                check_finite_f64(rate, "media.set_rate.rate")?;
                if !(0.0..=16.0).contains(&rate) {
                    return Err(ValidationError::InvalidFloat {
                        field: "media.set_rate.rate",
                        value: rate,
                    });
                }
                Ok(())
            }
            Self::SetVolume { volume } => {
                check_finite_f64(volume, "media.set_volume.volume")?;
                if !(0.0..=1.0).contains(&volume) {
                    return Err(ValidationError::InvalidFloat {
                        field: "media.set_volume.volume",
                        value: volume,
                    });
                }
                Ok(())
            }
        }
    }
}

/// Commands sent from Process 1 (safe Rust host) to Process 2 (sandboxed `WebCore` engine).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum HostToEngine {
    /// Initial protocol handshake announcing supported version and frame budget.
    Hello {
        /// Protocol version (`PROTOCOL_VERSION`).
        protocol_version: u32,
        /// Maximum `MessagePack` frame payload size in bytes (`1..=MAX_MESSAGE_BYTES`).
        max_message_bytes: u32,
    },
    /// Creates a new logical page/view inside the engine.
    CreatePage {
        /// Host-assigned non-zero page identifier.
        page_id: u64,
        /// Initial logical viewport width in pixels (`1..=MAX_VIEWPORT_DIM`).
        width: u32,
        /// Initial logical viewport height in pixels (`1..=MAX_VIEWPORT_DIM`).
        height: u32,
        /// Device scale factor (`0.0 < scale <= MAX_SCALE`).
        scale: f32,
    },
    /// Navigates the page's main frame to `url`.
    Navigate {
        /// Target page identifier.
        page_id: u64,
        /// Destination URL (`1..=MAX_URL_BYTES`).
        url: String,
    },
    /// Loads inline HTML directly into the page's main frame with a base URL.
    LoadHtml {
        /// Target page identifier.
        page_id: u64,
        /// UTF-8 HTML markup.
        html: String,
        /// Base URL for relative subresources (`<= MAX_URL_BYTES`).
        base_url: String,
    },
    /// Reloads the current page.
    Reload {
        /// Target page identifier.
        page_id: u64,
    },
    /// Aborts any in-progress load on the page.
    Stop {
        /// Target page identifier.
        page_id: u64,
    },
    /// Navigates one entry backward in session history.
    GoBack {
        /// Target page identifier.
        page_id: u64,
    },
    /// Navigates one entry forward in session history.
    GoForward {
        /// Target page identifier.
        page_id: u64,
    },
    /// Resizes the page viewport and/or updates its scale factor.
    Resize {
        /// Target page identifier.
        page_id: u64,
        /// New logical viewport width (`1..=MAX_VIEWPORT_DIM`).
        width: u32,
        /// New logical viewport height (`1..=MAX_VIEWPORT_DIM`).
        height: u32,
        /// New device scale factor (`0.0 < scale <= MAX_SCALE`).
        scale: f32,
    },
    /// Dispatches a pointer motion event in logical page coordinates.
    PointerMove {
        /// Target page identifier.
        page_id: u64,
        /// Horizontal coordinate.
        x: f64,
        /// Vertical coordinate.
        y: f64,
    },
    /// Dispatches a pointer button press or release event.
    PointerButton {
        /// Target page identifier.
        page_id: u64,
        /// Horizontal coordinate.
        x: f64,
        /// Vertical coordinate.
        y: f64,
        /// Pointer button kind.
        button: PointerButtonKind,
        /// `true` for button press, `false` for release.
        pressed: bool,
        /// Click multiplicity (1 = single, 2 = double, 3 = triple).
        click_count: u8,
    },
    /// Dispatches a scroll wheel / trackpad gesture delta.
    Wheel {
        /// Target page identifier.
        page_id: u64,
        /// Pointer horizontal coordinate.
        x: f64,
        /// Pointer vertical coordinate.
        y: f64,
        /// Horizontal scroll delta.
        delta_x: f32,
        /// Vertical scroll delta.
        delta_y: f32,
        /// `true` for pixel-precise trackpad deltas; `false` for discrete mouse wheel ticks.
        #[serde(default)]
        precise: bool,
        /// Gesture contact phase (`0=None, 1=Began, 2=Changed, 3=Ended, 4=Cancelled`).
        #[serde(default)]
        phase: u8,
        /// Platform momentum inertia phase (`0=None, 1=Began, 2=Changed, 3=Ended, 4=Cancelled`).
        #[serde(default)]
        momentum_phase: u8,
    },
    /// Dispatches a keyboard key down or key up event.
    Key {
        /// Target page identifier.
        page_id: u64,
        /// DOM `KeyboardEvent.key` string.
        key: String,
        /// DOM `KeyboardEvent.code` string.
        code: String,
        /// `true` for keydown, `false` for keyup.
        pressed: bool,
        /// Modifier bitmask (`MODIFIER_*`).
        modifiers: u8,
    },
    /// Commits direct UTF-8 text input.
    TextInput {
        /// Target page identifier.
        page_id: u64,
        /// Input text.
        text: String,
    },
    /// Updates an active IME composition string.
    CompositionUpdate {
        /// Target page identifier.
        page_id: u64,
        /// Intermediate composition text.
        text: String,
    },
    /// Commits an active IME composition string.
    CompositionCommit {
        /// Target page identifier.
        page_id: u64,
        /// Final committed composition text.
        text: String,
    },
    /// Evaluates JavaScript in the page's main world and returns [`EngineToHost::JsResult`].
    EvalJs {
        /// Target page identifier.
        page_id: u64,
        /// Host-assigned non-zero request correlation identifier.
        request_id: u64,
        /// JavaScript source text.
        script: String,
    },
    /// Searches page text for `query` and reports [`EngineToHost::FindResult`].
    FindInPage {
        /// Target page identifier.
        page_id: u64,
        /// Search query string (empty clears highlights).
        query: String,
        /// Search direction (`true` = next/forward, `false` = previous/backward).
        forward: bool,
        /// Whether matching is case-sensitive.
        case_sensitive: bool,
    },
    /// Sets the page zoom multiplier (`MIN_ZOOM..=MAX_ZOOM`).
    SetZoom {
        /// Target page identifier.
        page_id: u64,
        /// Page zoom factor.
        zoom: f32,
    },
    /// Delivers a display `VSync` refresh tick from Process 1's presentation link.
    VsyncTick {
        /// Target page identifier.
        page_id: u64,
        /// Nominal display refresh rate in Hz (`1..=240`).
        nominal_fps: u32,
    },
    /// Delivers HTTP response status, final URL, headers, and MIME type for an in-flight fetch.
    FetchResponseHead {
        /// Fetch request correlation identifier.
        request_id: u64,
        /// HTTP status code (`100..=599`).
        status: u16,
        /// Final resolved URL after redirects.
        final_url: String,
        /// Response headers as `(name, value)` pairs.
        headers: Vec<(String, String)>,
        /// Resolved MIME type.
        mime_type: String,
    },
    /// Delivers a response body chunk for an in-flight fetch.
    FetchResponseChunk {
        /// Fetch request correlation identifier.
        request_id: u64,
        /// Raw body bytes (encoded as `MessagePack` `bin`).
        #[serde(with = "crate::wire_bytes")]
        data: Vec<u8>,
    },
    /// Signals successful completion of an in-flight fetch body stream.
    FetchResponseComplete {
        /// Fetch request correlation identifier.
        request_id: u64,
    },
    /// Signals failure of an in-flight fetch.
    FetchResponseFailed {
        /// Fetch request correlation identifier.
        request_id: u64,
        /// Diagnostic error message.
        error: String,
    },
    /// Delivers RGBA8 pixel readback data for a prior [`EngineToHost::CanvasReadbackRequest`].
    CanvasReadbackReply {
        /// Readback request correlation identifier.
        request_id: u64,
        /// Readback width in pixels.
        width: u32,
        /// Readback height in pixels.
        height: u32,
        /// Tightly packed RGBA8 pixel data (`width * height * 4` bytes).
        #[serde(with = "crate::wire_bytes")]
        rgba: Vec<u8>,
    },
    /// Delivers pixel readback data (or a diagnostic error) for a prior
    /// [`EngineToHost::Canvas2DReadbackRequest`].
    Canvas2DReadbackReply {
        /// Owning page identifier.
        page_id: u64,
        /// Matching non-zero readback request correlation identifier.
        request_id: u64,
        /// `true` if GPU readback succeeded, `false` on error.
        ok: bool,
        /// Readback width in pixels (`0` when `!ok`).
        width: u32,
        /// Readback height in pixels (`0` when `!ok`).
        height: u32,
        /// Tightly packed pixel payload encoded as `MessagePack` `bin` (empty when `!ok`).
        #[serde(with = "crate::wire_bytes")]
        pixels: Vec<u8>,
        /// Diagnostic error string (non-empty when `!ok`).
        error: String,
    },
    /// Announces host-side `WaterKit` media codec capabilities right after handshake.
    MediaCapabilities {
        /// Hardware H.264 decode availability.
        h264_hw: bool,
        /// Hardware H.265 decode availability.
        h265_hw: bool,
        /// AV1 decode availability.
        av1: bool,
        /// AAC audio decode and playback availability.
        aac: bool,
    },
    /// Delivers the result of an MSE `MediaAppendBytes` request to resolve `SourceBuffer::append`.
    MediaAppendAck {
        /// Target media player identifier.
        player_id: u64,
        /// Target track/source-buffer identifier.
        track_id: u32,
        /// Matching non-zero append correlation identifier.
        request_id: u64,
        /// `true` if parsing/appending succeeded.
        ok: bool,
        /// `true` if the MSE source buffer quota was exceeded.
        quota_exceeded: bool,
        /// `true` once container initialization segment metadata has been parsed.
        initialized: bool,
        /// `true` if a video track is present.
        has_video: bool,
        /// `true` if an audio track is present.
        has_audio: bool,
        /// Decoded video width in pixels (0 if unknown).
        width: u32,
        /// Decoded video height in pixels (0 if unknown).
        height: u32,
        /// Media duration in seconds (`0.0` when unknown/infinite).
        duration_s: f64,
        /// WebCore-compatible `ReadyState` (`0..=4`).
        ready_state: u8,
        /// Track buffered `(start_s, end_s)` intervals.
        buffered: Vec<(f64, f64)>,
        /// Diagnostic error message when `!ok`.
        error_message: String,
    },
    /// Delivers asynchronous playback state, timeline, and zero-copy Process-1 video frame ID.
    MediaStateUpdate {
        /// Target media player identifier.
        player_id: u64,
        /// Current playback timeline position in seconds.
        current_time_s: f64,
        /// Known media duration in seconds (`0.0` when unknown/infinite).
        duration_s: f64,
        /// Video width in pixels.
        width: u32,
        /// Video height in pixels.
        height: u32,
        /// WebCore-compatible `ReadyState` (`0..=4`).
        ready_state: u8,
        /// `true` when playback is paused.
        paused: bool,
        /// `true` when playback has reached end-of-stream.
        ended: bool,
        /// `true` if a video track is present.
        has_video: bool,
        /// `true` if an audio track is present.
        has_audio: bool,
        /// Terminal seek reply, or zero on an ordinary state update.
        /// A nonempty error message rejects the matching request.
        completed_seek_id: u64,
        /// Monotonic decoded video frame sequence number.
        frame_sequence: u64,
        /// Pre-registered Process-1 Cherenkov image ID (`0` before first frame).
        video_image_id: u64,
        /// Aggregate buffered `(start_s, end_s)` intervals.
        buffered: Vec<(f64, f64)>,
        /// Diagnostic error message if decoding failed.
        error_message: String,
    },
    /// Releases a single lease previously transferred from the engine to the host.
    ReleaseLease {
        /// Lease identifier to release exactly once.
        lease_id: u64,
    },
    /// Delivers a Phase 2 host reply or asynchronous event (`IndexedDB`, `localStorage`,
    /// `ServiceWorker`, `Gpu3d`, or `WebRTC`) to Process 2.
    Phase2 {
        /// Validated Phase 2 host-to-engine payload.
        payload: Box<crate::phase2::Phase2HostToEngine>,
    },
    /// Notifies Process 2 that a brokered `WebSocket` handshake succeeded.
    WsOpened {
        /// Non-zero `WebSocket` identifier.
        ws_id: u64,
        /// Negotiated `Sec-WebSocket-Protocol` value (empty if none).
        protocol: String,
        /// Negotiated `Sec-WebSocket-Extensions` value (empty if none).
        extensions: String,
    },
    /// Delivers one inbound `WebSocket` text or binary message to Process 2.
    WsMessage {
        /// Non-zero `WebSocket` identifier.
        ws_id: u64,
        /// `true` for binary frames, `false` for UTF-8 text frames.
        binary: bool,
        /// Message payload bytes (encoded as `MessagePack` `bin`).
        #[serde(with = "crate::wire_bytes")]
        data: Vec<u8>,
    },
    /// Reports a `WebSocket` handshake or transport error to Process 2.
    WsError {
        /// Non-zero `WebSocket` identifier.
        ws_id: u64,
        /// Human-readable ASCII diagnostic.
        message: String,
    },
    /// Notifies Process 2 that a brokered `WebSocket` has closed.
    WsClosed {
        /// Non-zero `WebSocket` identifier.
        ws_id: u64,
        /// `true` when closed via RFC 6455 close handshake (`code != 1006`).
        clean: bool,
        /// RFC 6455 close status code.
        code: u16,
        /// UTF-8 close reason string.
        reason: String,
    },
    /// Closes an active page and revokes page-scoped resources.
    ClosePage {
        /// Page identifier to close.
        page_id: u64,
    },
    /// Requests orderly shutdown of the engine daemon.
    Shutdown,
}

impl HostToEngine {
    /// Returns the static variant name for structured diagnostics and state errors.
    pub const fn variant_name(&self) -> &'static str {
        match self {
            Self::Hello { .. } => "Hello",
            Self::CreatePage { .. } => "CreatePage",
            Self::Navigate { .. } => "Navigate",
            Self::LoadHtml { .. } => "LoadHtml",
            Self::Reload { .. } => "Reload",
            Self::Stop { .. } => "Stop",
            Self::GoBack { .. } => "GoBack",
            Self::GoForward { .. } => "GoForward",
            Self::Resize { .. } => "Resize",
            Self::PointerMove { .. } => "PointerMove",
            Self::PointerButton { .. } => "PointerButton",
            Self::Wheel { .. } => "Wheel",
            Self::Key { .. } => "Key",
            Self::TextInput { .. } => "TextInput",
            Self::CompositionUpdate { .. } => "CompositionUpdate",
            Self::CompositionCommit { .. } => "CompositionCommit",
            Self::EvalJs { .. } => "EvalJs",
            Self::FindInPage { .. } => "FindInPage",
            Self::SetZoom { .. } => "SetZoom",
            Self::VsyncTick { .. } => "VsyncTick",
            Self::FetchResponseHead { .. } => "FetchResponseHead",
            Self::FetchResponseChunk { .. } => "FetchResponseChunk",
            Self::FetchResponseComplete { .. } => "FetchResponseComplete",
            Self::FetchResponseFailed { .. } => "FetchResponseFailed",
            Self::CanvasReadbackReply { .. } => "CanvasReadbackReply",
            Self::Canvas2DReadbackReply { .. } => "Canvas2DReadbackReply",
            Self::MediaCapabilities { .. } => "MediaCapabilities",
            Self::MediaAppendAck { .. } => "MediaAppendAck",
            Self::MediaStateUpdate { .. } => "MediaStateUpdate",
            Self::ReleaseLease { .. } => "ReleaseLease",
            Self::Phase2 { .. } => "Phase2",
            Self::WsOpened { .. } => "WsOpened",
            Self::WsMessage { .. } => "WsMessage",
            Self::WsError { .. } => "WsError",
            Self::WsClosed { .. } => "WsClosed",
            Self::ClosePage { .. } => "ClosePage",
            Self::Shutdown => "Shutdown",
        }
    }
}

impl Validate for HostToEngine {
    #[allow(clippy::too_many_lines)]
    fn validate(&self) -> Result<(), ValidationError> {
        match self {
            Self::Hello {
                protocol_version,
                max_message_bytes,
            } => validate_hello(*protocol_version, *max_message_bytes),
            Self::CreatePage {
                page_id,
                width,
                height,
                scale,
            }
            | Self::Resize {
                page_id,
                width,
                height,
                scale,
            } => {
                check_non_zero_id(*page_id, "page_id")?;
                validate_viewport(*width, *height, *scale, "viewport")
            }
            Self::Navigate { page_id, url } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_non_empty_bounded_str(url, "url", MAX_URL_BYTES)
            }
            Self::LoadHtml {
                page_id,
                html,
                base_url,
            } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_bounded_len(html.len(), "html", MAX_MESSAGE_BYTES)?;
                check_bounded_len(base_url.len(), "base_url", MAX_URL_BYTES)
            }
            Self::Reload { page_id }
            | Self::Stop { page_id }
            | Self::GoBack { page_id }
            | Self::GoForward { page_id }
            | Self::ClosePage { page_id } => check_non_zero_id(*page_id, "page_id"),
            Self::PointerMove { .. }
            | Self::PointerButton { .. }
            | Self::Wheel { .. }
            | Self::Key { .. }
            | Self::TextInput { .. }
            | Self::CompositionUpdate { .. }
            | Self::CompositionCommit { .. } => self.validate_input(),
            Self::EvalJs {
                page_id,
                request_id,
                script,
            } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_non_zero_id(*request_id, "request_id")?;
                check_non_empty_bounded_str(script, "script", MAX_MESSAGE_BYTES)
            }
            Self::FindInPage { page_id, query, .. } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_bounded_len(query.len(), "query", MAX_URL_BYTES)
            }
            Self::SetZoom { page_id, zoom } => {
                check_non_zero_id(*page_id, "page_id")?;
                if !zoom.is_finite() || !(MIN_ZOOM..=MAX_ZOOM).contains(zoom) {
                    return Err(ValidationError::InvalidFloat {
                        field: "zoom",
                        value: f64::from(*zoom),
                    });
                }
                Ok(())
            }
            Self::VsyncTick {
                page_id,
                nominal_fps,
            } => {
                check_non_zero_id(*page_id, "page_id")?;
                if *nominal_fps == 0 || *nominal_fps > 240 {
                    return Err(ValidationError::OutOfRange {
                        field: "nominal_fps",
                        value: u64::from(*nominal_fps),
                        min: 1,
                        max: 240,
                    });
                }
                Ok(())
            }
            Self::FetchResponseHead { .. }
            | Self::FetchResponseChunk { .. }
            | Self::FetchResponseComplete { .. }
            | Self::FetchResponseFailed { .. }
            | Self::CanvasReadbackReply { .. }
            | Self::Canvas2DReadbackReply { .. } => self.validate_host_reply(),
            Self::MediaCapabilities { .. }
            | Self::MediaAppendAck { .. }
            | Self::MediaStateUpdate { .. } => self.validate_media_reply(),
            Self::ReleaseLease { lease_id } => check_non_zero_id(*lease_id, "lease_id"),
            Self::Phase2 { payload } => {
                crate::phase2::Phase2Validate::validate(payload.as_ref()).map_err(Into::into)
            }
            Self::WsOpened { .. }
            | Self::WsMessage { .. }
            | Self::WsError { .. }
            | Self::WsClosed { .. } => self.validate_ws_host_message(),
            Self::Shutdown => Ok(()),
        }
    }
}

impl HostToEngine {
    fn validate_input(&self) -> Result<(), ValidationError> {
        match self {
            Self::PointerMove { page_id, x, y } | Self::PointerButton { page_id, x, y, .. } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_finite_f64(*x, "pointer.x")?;
                check_finite_f64(*y, "pointer.y")
            }
            Self::Wheel {
                page_id,
                x,
                y,
                delta_x,
                delta_y,
                phase,
                momentum_phase,
                ..
            } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_finite_f64(*x, "wheel.x")?;
                check_finite_f64(*y, "wheel.y")?;
                check_finite_f32(*delta_x, "wheel.delta_x")?;
                check_finite_f32(*delta_y, "wheel.delta_y")?;
                if *phase > 4 {
                    return Err(ValidationError::OutOfRange {
                        field: "wheel.phase",
                        value: u64::from(*phase),
                        min: 0,
                        max: 4,
                    });
                }
                if *momentum_phase > 4 {
                    return Err(ValidationError::OutOfRange {
                        field: "wheel.momentum_phase",
                        value: u64::from(*momentum_phase),
                        min: 0,
                        max: 4,
                    });
                }
                Ok(())
            }
            Self::Key {
                page_id,
                key,
                code,
                modifiers,
                ..
            } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_bounded_len(key.len(), "key", MAX_KEY_BYTES)?;
                check_bounded_len(code.len(), "code", MAX_KEY_BYTES)?;
                let unknown_bits = *modifiers & !MODIFIER_VALID_MASK;
                if unknown_bits != 0 {
                    return Err(ValidationError::InvalidBitmask {
                        field: "modifiers",
                        bits: unknown_bits,
                    });
                }
                Ok(())
            }
            Self::TextInput { page_id, text }
            | Self::CompositionUpdate { page_id, text }
            | Self::CompositionCommit { page_id, text } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_bounded_len(text.len(), "text", MAX_TEXT_INPUT_BYTES)
            }
            _ => unreachable!("validate_input only called for input variants"),
        }
    }

    fn validate_host_reply(&self) -> Result<(), ValidationError> {
        match self {
            Self::FetchResponseHead {
                request_id,
                status,
                final_url,
                headers,
                mime_type,
            } => {
                check_non_zero_id(*request_id, "request_id")?;
                if !(100..=599).contains(status) {
                    return Err(ValidationError::OutOfRange {
                        field: "status",
                        value: u64::from(*status),
                        min: 100,
                        max: 599,
                    });
                }
                check_bounded_len(final_url.len(), "final_url", MAX_URL_BYTES)?;
                validate_headers(headers)?;
                check_bounded_len(mime_type.len(), "mime_type", 512)
            }
            Self::FetchResponseChunk { request_id, data } => {
                check_non_zero_id(*request_id, "request_id")?;
                check_bounded_len(data.len(), "data", MAX_MESSAGE_BYTES)
            }
            Self::FetchResponseComplete { request_id } => {
                check_non_zero_id(*request_id, "request_id")
            }
            Self::FetchResponseFailed { request_id, error } => {
                check_non_zero_id(*request_id, "request_id")?;
                check_bounded_len(error.len(), "error", MAX_ERROR_BYTES)
            }
            Self::CanvasReadbackReply {
                request_id,
                width,
                height,
                rgba,
            } => validate_readback_reply(*request_id, *width, *height, rgba),
            Self::Canvas2DReadbackReply {
                page_id,
                request_id,
                ok,
                width,
                height,
                pixels,
                error,
            } => validate_canvas2d_readback_reply(
                *page_id,
                *request_id,
                *ok,
                *width,
                *height,
                pixels,
                error,
            ),
            _ => unreachable!("validate_host_reply only called for reply variants"),
        }
    }

    fn validate_media_reply(&self) -> Result<(), ValidationError> {
        match self {
            Self::MediaCapabilities { .. } => Ok(()),
            Self::MediaAppendAck {
                player_id,
                request_id,
                duration_s,
                ready_state,
                buffered,
                error_message,
                ..
            } => validate_media_append_ack(
                *player_id,
                *request_id,
                *duration_s,
                *ready_state,
                buffered,
                error_message,
            ),
            Self::MediaStateUpdate {
                completed_seek_id,
                has_video,
                frame_sequence,
                video_image_id,
                width,
                height,
                player_id,
                current_time_s,
                duration_s,
                ready_state,
                buffered,
                error_message,
                ..
            } => {
                if *completed_seek_id != 0 && *has_video && error_message.is_empty() {
                    check_non_zero_id(*frame_sequence, "frame_sequence")?;
                    check_non_zero_id(*video_image_id, "video_image_id")?;
                    check_non_zero_id(u64::from(*width), "width")?;
                    check_non_zero_id(u64::from(*height), "height")?;
                }
                validate_media_state_update(
                    *player_id,
                    *current_time_s,
                    *duration_s,
                    *ready_state,
                    buffered,
                    error_message,
                )
            }
            _ => unreachable!("validate_media_reply only called for media replies"),
        }
    }

    fn validate_ws_host_message(&self) -> Result<(), ValidationError> {
        match self {
            Self::WsOpened {
                ws_id,
                protocol,
                extensions,
            } => {
                check_non_zero_id(*ws_id, "ws_id")?;
                check_bounded_len(protocol.len(), "protocol", MAX_WS_HEADER_BYTES)?;
                check_bounded_len(extensions.len(), "extensions", MAX_WS_HEADER_BYTES)
            }
            Self::WsMessage { ws_id, data, .. } => {
                check_non_zero_id(*ws_id, "ws_id")?;
                check_bounded_len(data.len(), "data", MAX_WS_DATA_BYTES)
            }
            Self::WsError { ws_id, message } => {
                check_non_zero_id(*ws_id, "ws_id")?;
                check_bounded_len(message.len(), "message", MAX_ERROR_BYTES)
            }
            Self::WsClosed { ws_id, reason, .. } => {
                check_non_zero_id(*ws_id, "ws_id")?;
                check_bounded_len(reason.len(), "reason", MAX_WS_REASON_BYTES)
            }
            _ => unreachable!("validate_ws_host_message only called for Ws* variants"),
        }
    }
}

/// Events and requests sent from Process 2 (sandboxed `WebCore` engine) to Process 1 (host).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum EngineToHost {
    /// Engine handshake acknowledgement after receiving [`HostToEngine::Hello`].
    Ready {
        /// Negotiated protocol version (`PROTOCOL_VERSION`).
        protocol_version: u32,
        /// Human-readable engine identifier (e.g. `"monel-webcore"`).
        engine_name: String,
    },
    /// Main-frame navigation began.
    NavigationStarted {
        /// Source page identifier.
        page_id: u64,
        /// Target URL.
        url: String,
    },
    /// Main-frame navigation committed and updated history navigation availability.
    NavigationCommitted {
        /// Source page identifier.
        page_id: u64,
        /// Committed URL.
        url: String,
        /// Whether back history navigation is available.
        can_go_back: bool,
        /// Whether forward history navigation is available.
        can_go_forward: bool,
        /// Whether this URL change keeps the current document alive.
        same_document: bool,
    },
    /// Normalized page load progress update in `0.0..=1.0`.
    LoadProgress {
        /// Source page identifier.
        page_id: u64,
        /// Progress fraction in `0.0..=1.0`.
        progress: f32,
    },
    /// Requests Process 1 to start or stop delivering display `VSync` ticks.
    SetVsyncActive {
        /// Source page identifier.
        page_id: u64,
        /// `true` while `DisplayRefreshMonitor` has active animation / `rAF` clients.
        active: bool,
    },
    /// Document title changed.
    TitleChanged {
        /// Source page identifier.
        page_id: u64,
        /// Updated document title.
        title: String,
    },
    /// Site favicon rasterized for the main frame.
    FaviconChanged {
        /// Source page identifier.
        page_id: u64,
        /// Straight-alpha RGBA8 pixels, exactly `FAVICON_SIDE * FAVICON_SIDE * 4` bytes.
        #[serde(with = "crate::wire_bytes")]
        rgba: Vec<u8>,
    },
    /// Main-frame load finished.
    NavigationFinished {
        /// Source page identifier.
        page_id: u64,
        /// Loaded URL.
        url: String,
    },
    /// Main-frame load failed.
    NavigationFailed {
        /// Source page identifier.
        page_id: u64,
        /// Failed URL.
        url: String,
        /// Error diagnostic string.
        error: String,
    },
    /// Active cursor icon changed for the page.
    CursorChanged {
        /// Source page identifier.
        page_id: u64,
        /// Requested cursor icon.
        cursor: CursorKind,
    },
    /// Engine requested the host to initiate a file download.
    DownloadRequested {
        /// Source page identifier.
        page_id: u64,
        /// Download source URL.
        url: String,
        /// Suggested filename from `Content-Disposition` or URL path.
        suggested_filename: String,
        /// Reported MIME type.
        mime_type: String,
    },
    /// Engine requests the host's Zenwave network stack to perform an HTTP fetch.
    FetchRequest {
        /// Engine-assigned non-zero request correlation identifier.
        request_id: u64,
        /// Originating page identifier.
        page_id: u64,
        /// HTTP method (e.g. `"GET"`, `"POST"`).
        method: String,
        /// Target URL.
        url: String,
        /// Request headers as `(name, value)` pairs.
        headers: Vec<(String, String)>,
        /// Optional request body bytes (encoded as `MessagePack` `bin`).
        #[serde(with = "crate::wire_bytes")]
        body: Vec<u8>,
    },
    /// Engine cancels an in-flight network fetch.
    FetchCancel {
        /// Request correlation identifier to cancel.
        request_id: u64,
    },
    /// Registers an SFNT font face once for subsequent `DrawOp::DrawGlyphs` calls.
    RegisterFont {
        /// Engine-assigned non-zero font identifier.
        font_id: u64,
        /// Content hash for deduplication.
        content_hash: u64,
        /// Collection face index (0 for single-face fonts).
        face_index: u32,
        /// Inline SFNT bytes when `shm_lease` is `None`.
        #[serde(with = "crate::wire_bytes")]
        sfnt_bytes: Vec<u8>,
        /// Shared-memory slice reference when `sfnt_bytes` is empty.
        shm_lease: Option<ShmSliceRef>,
    },
    /// Registers a decoded raster image once for subsequent `DrawOp::DrawImage` calls.
    RegisterImage {
        /// Engine-assigned non-zero image identifier.
        image_id: u64,
        /// Physical image width in pixels (`1..=MAX_VIEWPORT_DIM`).
        width: u32,
        /// Physical image height in pixels (`1..=MAX_VIEWPORT_DIM`).
        height: u32,
        /// Pixel format of the buffer.
        format: ImagePixelFormat,
        /// Whether alpha is premultiplied.
        premultiplied: bool,
        /// Inline pixel bytes when `shm_lease` is `None`.
        #[serde(with = "crate::wire_bytes")]
        pixels: Vec<u8>,
        /// Shared-memory slice reference when `pixels` is empty.
        shm_lease: Option<ShmSliceRef>,
    },
    /// Commits a complete validated display list for a page frame.
    CommitFrame {
        /// Target page identifier.
        page_id: u64,
        /// Strictly increasing per-page frame generation (`> 0`).
        generation: u64,
        /// Logical viewport width in pixels (`1..=MAX_VIEWPORT_DIM`).
        width: u32,
        /// Logical viewport height in pixels (`1..=MAX_VIEWPORT_DIM`).
        height: u32,
        /// Device scale factor (`0.0 < scale <= MAX_SCALE`).
        scale: f32,
        /// Display-list operations (`<= MAX_DRAW_OPS_PER_FRAME`).
        ops: Vec<DrawOp>,
        /// Optional frame-buffer lease released via [`HostToEngine::ReleaseLease`].
        lease_id: Option<u64>,
    },
    /// Commits a complete validated display list encoded in Monel's compact
    /// little-endian binary format ([`crate::packed_draw`]).
    CommitFramePacked {
        /// Target page identifier.
        page_id: u64,
        /// Strictly increasing per-page frame generation (`> 0`).
        generation: u64,
        /// Logical viewport width in pixels (`1..=MAX_VIEWPORT_DIM`).
        width: u32,
        /// Logical viewport height in pixels (`1..=MAX_VIEWPORT_DIM`).
        height: u32,
        /// Device scale factor (`0.0 < scale <= MAX_SCALE`).
        scale: f32,
        /// Compact little-endian binary draw-op buffer (`<= MAX_MESSAGE_BYTES`).
        #[serde(with = "crate::wire_bytes")]
        packed_ops: Vec<u8>,
        /// Optional frame-buffer lease released via [`HostToEngine::ReleaseLease`].
        lease_id: Option<u64>,
    },
    /// Requests a GPU pixel readback rectangle from the host renderer.
    CanvasReadbackRequest {
        /// Engine-assigned non-zero request correlation identifier.
        request_id: u64,
        /// Source page identifier.
        page_id: u64,
        /// Left pixel offset.
        x: u32,
        /// Top pixel offset.
        y: u32,
        /// Region width in pixels.
        width: u32,
        /// Region height in pixels.
        height: u32,
    },
    /// Creates a persistent GPU-backed Remote 2D Canvas in Process 1
    /// (bound to disjoint slot `CANVAS_2D_IMAGE_ID_BASE | canvas_id`).
    CreateCanvas2D {
        /// Owning page identifier.
        page_id: u64,
        /// Engine-assigned non-zero canvas identifier (upper namespace nibble must be 0).
        canvas_id: u64,
        /// Canvas width in pixels (`1..=MAX_CANVAS_2D_DIM`).
        width: u32,
        /// Canvas height in pixels (`1..=MAX_CANVAS_2D_DIM`).
        height: u32,
        /// Backing pixel format.
        format: ImagePixelFormat,
        /// Backing color space.
        color_space: ColorSpace,
    },
    /// Appends or resets GPU-rendered 2D Canvas draw operations encoded in Monel's
    /// compact binary format (`packed_draw`).
    Canvas2DCommitOps {
        /// Owning page identifier.
        page_id: u64,
        /// Target Remote 2D Canvas identifier.
        canvas_id: u64,
        /// Strictly increasing per-canvas commit generation (`> 0`).
        generation: u64,
        /// `false` preserves prior canvas pixels (incremental); `true` clears first.
        reset: bool,
        /// Compact little-endian binary draw-op buffer (`<= MAX_MESSAGE_BYTES`).
        #[serde(with = "crate::wire_bytes")]
        packed_ops: Vec<u8>,
        /// Exact number of draw operations encoded in `packed_ops`.
        op_count: u32,
    },
    /// Uploads a raw pixel sub-rectangle into a Remote 2D Canvas (`putImageData`).
    Canvas2DPutPixels {
        /// Owning page identifier.
        page_id: u64,
        /// Target Remote 2D Canvas identifier.
        canvas_id: u64,
        /// Destination left pixel offset.
        x: u32,
        /// Destination top pixel offset.
        y: u32,
        /// Sub-rectangle width in pixels (`1..=MAX_CANVAS_2D_DIM`).
        width: u32,
        /// Sub-rectangle height in pixels (`1..=MAX_CANVAS_2D_DIM`).
        height: u32,
        /// Pixel format of `pixels`.
        format: ImagePixelFormat,
        /// Whether pixel alpha is premultiplied.
        premultiplied: bool,
        /// Tightly packed pixel bytes (`width * height * bpp`, encoded as `MessagePack` `bin`).
        #[serde(with = "crate::wire_bytes")]
        pixels: Vec<u8>,
    },
    /// Requests synchronous GPU pixel readback from a Remote 2D Canvas (`getImageData` / `toDataURL`).
    Canvas2DReadbackRequest {
        /// Owning page identifier.
        page_id: u64,
        /// Engine-assigned non-zero request correlation identifier.
        request_id: u64,
        /// Target Remote 2D Canvas identifier.
        canvas_id: u64,
        /// Source left pixel offset.
        x: u32,
        /// Source top pixel offset.
        y: u32,
        /// Region width in pixels (`1..=MAX_CANVAS_2D_DIM`).
        width: u32,
        /// Region height in pixels (`1..=MAX_CANVAS_2D_DIM`).
        height: u32,
        /// Requested output pixel format.
        format: ImagePixelFormat,
        /// Whether to unpremultiply alpha before returning pixels.
        unpremultiplied: bool,
    },
    /// Destroys a Remote 2D Canvas and frees its GPU backing texture in Process 1.
    DestroyCanvas2D {
        /// Owning page identifier.
        page_id: u64,
        /// Remote 2D Canvas identifier to destroy.
        canvas_id: u64,
    },
    /// Atomically commits mutations to a page's retained compositing layer tree.
    CommitLayerTree {
        /// Owning page identifier.
        page_id: u64,
        /// Strictly increasing per-page frame generation (`> 0`).
        generation: u64,
        /// Logical viewport width in pixels (`1..=MAX_VIEWPORT_DIM`).
        viewport_width: u32,
        /// Logical viewport height in pixels (`1..=MAX_VIEWPORT_DIM`).
        viewport_height: u32,
        /// Device scale factor (`0.0 < scale <= MAX_SCALE`).
        scale: f32,
        /// Highest host->engine `Wheel` envelope sequence the engine consumed
        /// before emitting this commit (`0` when none). Must be non-decreasing
        /// across commits, never exceed a wheel sequence the host sent, and
        /// never exceed `processed_seq`.
        wheel_ack: u64,
        /// Highest host->engine envelope sequence the engine had fully
        /// processed when it emitted this commit (`0` when none). Lets the
        /// host ignore scroll grants committed before a lifecycle barrier
        /// (navigation, resize, zoom). Must be non-decreasing across commits
        /// and never exceed a host envelope sequence.
        processed_seq: u64,
        /// Independently movable root scroll layer, present when the engine
        /// determines the current page state is eligible for host-side
        /// asynchronous scrolling (`None` when ineligible).
        scroll_root: Option<ScrollRoot>,
        /// Ordered root layer identifiers (`<= MAX_LAYER_CHILDREN`).
        root_layers: Vec<u64>,
        /// Atomic layer mutations applied in order (`<= MAX_LAYER_MUTATIONS_PER_COMMIT`).
        mutations: Vec<LayerMutation>,
    },
    /// Delivers the result of a prior [`HostToEngine::EvalJs`] request.
    JsResult {
        /// Matching request correlation identifier.
        request_id: u64,
        /// `true` if evaluation succeeded, `false` if an exception was thrown.
        ok: bool,
        /// JSON-serialized return value or exception string.
        value: String,
    },
    /// Reports match count and active match index for [`HostToEngine::FindInPage`].
    FindResult {
        /// Source page identifier.
        page_id: u64,
        /// Total number of matches in the document.
        match_count: u32,
        /// Zero-based index of the active highlighted match (`0` when `match_count == 0`).
        active_index: u32,
    },
    /// Engine requested opening a new tab/window (e.g. `target="_blank"` or `window.open`).
    OpenNewTab {
        /// Source page identifier.
        page_id: u64,
        /// Destination URL.
        url: String,
    },
    /// Engine reported text-editing IME caret state and viewport-local rect.
    ImeCaretChanged {
        /// Source page identifier.
        page_id: u64,
        /// `true` when an editable text control or `contenteditable` node has focus.
        editing: bool,
        /// Caret left offset in logical viewport points.
        x: f32,
        /// Caret top offset in logical viewport points.
        y: f32,
        /// Caret width in logical viewport points.
        width: f32,
        /// Caret height in logical viewport points.
        height: f32,
    },
    /// Creates a Process-1 `WaterKit` media player session for a page.
    MediaCreate {
        /// Engine-assigned non-zero player identifier.
        player_id: u64,
        /// Owning page identifier.
        page_id: u64,
        /// `true` for MSE (`MediaSource`), `false` for progressive URL playback.
        is_media_source: bool,
    },
    /// Destroys a Process-1 media player session and revokes its video frame image.
    MediaDestroy {
        /// Player identifier to destroy.
        player_id: u64,
    },
    /// Appends raw MP4/CMAF bytes to a media player track.
    MediaAppendBytes {
        /// Target player identifier.
        player_id: u64,
        /// Track/source-buffer identifier (`0` for progressive).
        track_id: u32,
        /// Non-zero correlation ID requesting `MediaAppendAck`, or `0` for streaming chunk.
        request_id: u64,
        /// Raw container or segment bytes.
        #[serde(with = "crate::wire_bytes")]
        data: Vec<u8>,
    },
    /// Sets MSE `SourceBuffer.timestampOffset` for `track_id`.
    MediaSetTimestampOffset {
        /// Target player identifier.
        player_id: u64,
        /// Target track identifier.
        track_id: u32,
        /// Timestamp offset in seconds.
        offset_s: f64,
    },
    /// Sets `MediaSource.duration`.
    MediaSetDuration {
        /// Target player identifier.
        player_id: u64,
        /// Duration in seconds (`0.0` when unknown/infinite).
        duration_s: f64,
    },
    /// Removes buffered coded frames in `[start_s, end_s)` from `track_id`.
    MediaRemoveRange {
        /// Target player identifier.
        player_id: u64,
        /// Target track identifier.
        track_id: u32,
        /// Range start in seconds.
        start_s: f64,
        /// Range end in seconds.
        end_s: f64,
    },
    /// Aborts any partial MSE segment append on `track_id`.
    MediaAbortBuffer {
        /// Target player identifier.
        player_id: u64,
        /// Target track identifier.
        track_id: u32,
    },
    /// Signals end-of-stream on `player_id`.
    MediaEndOfStream {
        /// Target player identifier.
        player_id: u64,
    },
    /// Dispatches a playback control action (`Play`, `Pause`, `Seek`, `SetRate`, `SetVolume`, `SetMuted`, `Reset`).
    MediaControl {
        /// Target player identifier.
        player_id: u64,
        /// Control action payload.
        action: MediaControlAction,
    },
    /// Sends a Phase 2 request (`IndexedDB`, `localStorage`, `ServiceWorker`, `Gpu3d`,
    /// or `WebRTC`) from Process 2 to Process 1 for brokered execution.
    Phase2 {
        /// Validated Phase 2 engine-to-host payload.
        payload: Box<crate::phase2::Phase2EngineToHost>,
    },
    /// Opens a Process-1 brokered `WebSocket` connection (`ws://` or `wss://`).
    WsConnect {
        /// Engine-assigned non-zero `WebSocket` identifier.
        ws_id: u64,
        /// Owning page identifier.
        page_id: u64,
        /// Target `ws://` or `wss://` URL (`<= MAX_WS_URL_BYTES`).
        url: String,
        /// Requested `Sec-WebSocket-Protocol` entries (`<= MAX_WS_PROTOCOLS`).
        protocols: Vec<String>,
    },
    /// Sends one text or binary message over an active brokered `WebSocket`.
    WsSend {
        /// Target non-zero `WebSocket` identifier.
        ws_id: u64,
        /// `true` for binary frames, `false` for UTF-8 text frames.
        binary: bool,
        /// Message payload bytes (`<= MAX_WS_DATA_BYTES`).
        #[serde(with = "crate::wire_bytes")]
        data: Vec<u8>,
    },
    /// Closes an active brokered `WebSocket`.
    WsClose {
        /// Target non-zero `WebSocket` identifier.
        ws_id: u64,
        /// RFC 6455 close status code (`0` means omit close payload).
        code: u16,
        /// Optional UTF-8 close reason (`<= MAX_WS_REASON_BYTES`).
        reason: String,
    },
    /// Engine-side diagnostic or fatal protocol error.
    Error {
        /// Machine-readable error code.
        code: u32,
        /// Human-readable ASCII diagnostic message.
        message: String,
    },
}

impl EngineToHost {
    /// Returns the static variant name for structured diagnostics and state errors.
    pub const fn variant_name(&self) -> &'static str {
        match self {
            Self::Ready { .. } => "Ready",
            Self::NavigationStarted { .. } => "NavigationStarted",
            Self::NavigationCommitted { .. } => "NavigationCommitted",
            Self::LoadProgress { .. } => "LoadProgress",
            Self::SetVsyncActive { .. } => "SetVsyncActive",
            Self::TitleChanged { .. } => "TitleChanged",
            Self::FaviconChanged { .. } => "FaviconChanged",
            Self::NavigationFinished { .. } => "NavigationFinished",
            Self::NavigationFailed { .. } => "NavigationFailed",
            Self::CursorChanged { .. } => "CursorChanged",
            Self::DownloadRequested { .. } => "DownloadRequested",
            Self::FetchRequest { .. } => "FetchRequest",
            Self::FetchCancel { .. } => "FetchCancel",
            Self::RegisterFont { .. } => "RegisterFont",
            Self::RegisterImage { .. } => "RegisterImage",
            Self::CommitFrame { .. } => "CommitFrame",
            Self::CommitFramePacked { .. } => "CommitFramePacked",
            Self::CanvasReadbackRequest { .. } => "CanvasReadbackRequest",
            Self::CreateCanvas2D { .. } => "CreateCanvas2D",
            Self::Canvas2DCommitOps { .. } => "Canvas2DCommitOps",
            Self::Canvas2DPutPixels { .. } => "Canvas2DPutPixels",
            Self::Canvas2DReadbackRequest { .. } => "Canvas2DReadbackRequest",
            Self::DestroyCanvas2D { .. } => "DestroyCanvas2D",
            Self::CommitLayerTree { .. } => "CommitLayerTree",
            Self::JsResult { .. } => "JsResult",
            Self::FindResult { .. } => "FindResult",
            Self::OpenNewTab { .. } => "OpenNewTab",
            Self::ImeCaretChanged { .. } => "ImeCaretChanged",
            Self::MediaCreate { .. } => "MediaCreate",
            Self::MediaDestroy { .. } => "MediaDestroy",
            Self::MediaAppendBytes { .. } => "MediaAppendBytes",
            Self::MediaSetTimestampOffset { .. } => "MediaSetTimestampOffset",
            Self::MediaSetDuration { .. } => "MediaSetDuration",
            Self::MediaRemoveRange { .. } => "MediaRemoveRange",
            Self::MediaAbortBuffer { .. } => "MediaAbortBuffer",
            Self::MediaEndOfStream { .. } => "MediaEndOfStream",
            Self::MediaControl { .. } => "MediaControl",
            Self::Phase2 { .. } => "Phase2",
            Self::WsConnect { .. } => "WsConnect",
            Self::WsSend { .. } => "WsSend",
            Self::WsClose { .. } => "WsClose",
            Self::Error { .. } => "Error",
        }
    }
}

impl Validate for EngineToHost {
    #[allow(clippy::too_many_lines)]
    fn validate(&self) -> Result<(), ValidationError> {
        match self {
            Self::Ready {
                protocol_version,
                engine_name,
            } => validate_ready(*protocol_version, engine_name),
            Self::NavigationStarted { .. }
            | Self::NavigationCommitted { .. }
            | Self::NavigationFinished { .. }
            | Self::OpenNewTab { .. }
            | Self::ImeCaretChanged { .. }
            | Self::LoadProgress { .. }
            | Self::SetVsyncActive { .. }
            | Self::TitleChanged { .. }
            | Self::NavigationFailed { .. }
            | Self::CursorChanged { .. }
            | Self::DownloadRequested { .. } => self.validate_navigation_and_ui_message(),
            Self::FaviconChanged { page_id, rgba } => {
                check_non_zero_id(*page_id, "page_id")?;
                let expected = (FAVICON_SIDE * FAVICON_SIDE * 4) as usize;
                if rgba.len() != expected {
                    return Err(ValidationError::ByteLengthMismatch {
                        field: "rgba",
                        expected,
                        actual: rgba.len(),
                    });
                }
                Ok(())
            }
            Self::FetchRequest {
                request_id,
                page_id,
                method,
                url,
                headers,
                body,
            } => validate_fetch_request(*request_id, *page_id, method, url, headers, body),
            Self::FetchCancel { request_id } => check_non_zero_id(*request_id, "request_id"),
            Self::RegisterFont {
                font_id,
                sfnt_bytes,
                shm_lease,
                ..
            } => validate_register_font(*font_id, sfnt_bytes, *shm_lease),
            Self::RegisterImage {
                image_id,
                width,
                height,
                format,
                pixels,
                shm_lease,
                ..
            } => validate_register_image(*image_id, *width, *height, *format, pixels, *shm_lease),
            Self::CommitFrame { .. }
            | Self::CommitFramePacked { .. }
            | Self::CommitLayerTree { .. } => self.validate_commit_frame_message(),
            Self::CreateCanvas2D { .. }
            | Self::Canvas2DCommitOps { .. }
            | Self::Canvas2DPutPixels { .. }
            | Self::Canvas2DReadbackRequest { .. }
            | Self::DestroyCanvas2D { .. } => self.validate_canvas2d_message(),
            Self::CanvasReadbackRequest {
                request_id,
                page_id,
                x,
                y,
                width,
                height,
            } => validate_readback_request(*request_id, *page_id, *x, *y, *width, *height),
            Self::JsResult {
                request_id, value, ..
            } => {
                check_non_zero_id(*request_id, "request_id")?;
                check_bounded_len(value.len(), "value", MAX_MESSAGE_BYTES)
            }
            Self::FindResult {
                page_id,
                match_count,
                active_index,
            } => validate_find_result(*page_id, *match_count, *active_index),
            Self::MediaCreate { .. }
            | Self::MediaDestroy { .. }
            | Self::MediaAppendBytes { .. }
            | Self::MediaSetTimestampOffset { .. }
            | Self::MediaSetDuration { .. }
            | Self::MediaRemoveRange { .. }
            | Self::MediaAbortBuffer { .. }
            | Self::MediaEndOfStream { .. }
            | Self::MediaControl { .. } => self.validate_media_message(),
            Self::Phase2 { payload } => {
                crate::phase2::Phase2Validate::validate(payload.as_ref()).map_err(Into::into)
            }
            Self::WsConnect { .. } | Self::WsSend { .. } | Self::WsClose { .. } => {
                self.validate_ws_engine_message()
            }
            Self::Error { message, .. } => {
                check_bounded_len(message.len(), "message", MAX_ERROR_BYTES)
            }
        }
    }
}

impl EngineToHost {
    fn validate_commit_frame_message(&self) -> Result<(), ValidationError> {
        match self {
            Self::CommitFrame {
                page_id,
                generation,
                width,
                height,
                scale,
                ops,
                lease_id,
            } => validate_commit_frame(
                *page_id,
                *generation,
                *width,
                *height,
                *scale,
                ops,
                *lease_id,
            ),
            Self::CommitFramePacked {
                page_id,
                generation,
                width,
                height,
                scale,
                packed_ops,
                lease_id,
            } => validate_commit_frame_packed(
                *page_id,
                *generation,
                *width,
                *height,
                *scale,
                packed_ops,
                *lease_id,
            ),
            Self::CommitLayerTree {
                page_id,
                generation,
                viewport_width,
                viewport_height,
                scale,
                wheel_ack: _,
                processed_seq: _,
                scroll_root,
                root_layers,
                mutations,
            } => {
                validate_commit_layer_tree_header(
                    *page_id,
                    *generation,
                    *viewport_width,
                    *viewport_height,
                    *scale,
                )?;
                if let Some(scroll_root) = scroll_root {
                    scroll_root.validate()?;
                }
                validate_commit_layer_tree_payload(root_layers, mutations)
            }
            _ => unreachable!(
                "validate_commit_frame_message only called for CommitFrame* and CommitLayerTree"
            ),
        }
    }

    fn validate_canvas2d_message(&self) -> Result<(), ValidationError> {
        match self {
            Self::CreateCanvas2D {
                page_id,
                canvas_id,
                width,
                height,
                format,
                ..
            } => validate_create_canvas2d(*page_id, *canvas_id, *width, *height, *format),
            Self::Canvas2DCommitOps {
                page_id,
                canvas_id,
                generation,
                packed_ops,
                op_count,
                ..
            } => validate_canvas2d_commit_ops(
                *page_id,
                *canvas_id,
                *generation,
                packed_ops,
                *op_count,
            ),
            Self::Canvas2DPutPixels {
                page_id,
                canvas_id,
                x,
                y,
                width,
                height,
                format,
                pixels,
                ..
            } => validate_canvas2d_put_pixels(
                *page_id, *canvas_id, *x, *y, *width, *height, *format, pixels,
            ),
            Self::Canvas2DReadbackRequest {
                page_id,
                request_id,
                canvas_id,
                x,
                y,
                width,
                height,
                format,
                ..
            } => validate_canvas2d_readback_request(
                *page_id,
                *request_id,
                *canvas_id,
                *x,
                *y,
                *width,
                *height,
                *format,
            ),
            Self::DestroyCanvas2D { page_id, canvas_id } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_canvas_id(*canvas_id)
            }
            _ => unreachable!("validate_canvas2d_message only called for Canvas2D variants"),
        }
    }

    fn validate_navigation_and_ui_message(&self) -> Result<(), ValidationError> {
        match self {
            Self::NavigationStarted { page_id, url }
            | Self::NavigationCommitted { page_id, url, .. }
            | Self::NavigationFinished { page_id, url }
            | Self::OpenNewTab { page_id, url } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_bounded_len(url.len(), "url", MAX_URL_BYTES)
            }
            Self::ImeCaretChanged {
                page_id,
                x,
                y,
                width,
                height,
                ..
            } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_finite_f32(*x, "x")?;
                check_finite_f32(*y, "y")?;
                check_finite_f32(*width, "width")?;
                check_finite_f32(*height, "height")
            }
            Self::LoadProgress { page_id, progress } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_unit_f32(*progress, "progress")
            }
            Self::TitleChanged { page_id, title } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_bounded_len(title.len(), "title", MAX_TITLE_BYTES)
            }
            Self::NavigationFailed {
                page_id,
                url,
                error,
            } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_bounded_len(url.len(), "url", MAX_URL_BYTES)?;
                check_bounded_len(error.len(), "error", MAX_ERROR_BYTES)
            }
            Self::CursorChanged { page_id, .. } | Self::SetVsyncActive { page_id, .. } => {
                check_non_zero_id(*page_id, "page_id")
            }
            Self::DownloadRequested {
                page_id,
                url,
                suggested_filename,
                mime_type,
            } => validate_download_requested(*page_id, url, suggested_filename, mime_type),
            _ => unreachable!(
                "validate_navigation_and_ui_message only called for navigation/UI variants"
            ),
        }
    }

    fn validate_media_message(&self) -> Result<(), ValidationError> {
        match self {
            Self::MediaCreate {
                player_id, page_id, ..
            } => {
                check_non_zero_id(*player_id, "player_id")?;
                check_non_zero_id(*page_id, "page_id")
            }
            Self::MediaDestroy { player_id }
            | Self::MediaAbortBuffer { player_id, .. }
            | Self::MediaEndOfStream { player_id } => check_non_zero_id(*player_id, "player_id"),
            Self::MediaAppendBytes {
                player_id, data, ..
            } => {
                check_non_zero_id(*player_id, "player_id")?;
                check_bounded_len(data.len(), "data", MAX_MESSAGE_BYTES)
            }
            Self::MediaSetTimestampOffset {
                player_id,
                offset_s,
                ..
            } => {
                check_non_zero_id(*player_id, "player_id")?;
                check_finite_f64(*offset_s, "offset_s")
            }
            Self::MediaSetDuration {
                player_id,
                duration_s,
            } => {
                check_non_zero_id(*player_id, "player_id")?;
                check_finite_f64(*duration_s, "duration_s")
            }
            Self::MediaRemoveRange {
                player_id,
                start_s,
                end_s,
                ..
            } => {
                check_non_zero_id(*player_id, "player_id")?;
                check_finite_f64(*start_s, "start_s")?;
                check_finite_f64(*end_s, "end_s")
            }
            Self::MediaControl { player_id, action } => {
                check_non_zero_id(*player_id, "player_id")?;
                action.validate()
            }
            _ => unreachable!("validate_media_message only called for Media* variants"),
        }
    }

    fn validate_ws_engine_message(&self) -> Result<(), ValidationError> {
        match self {
            Self::WsConnect {
                ws_id,
                page_id,
                url,
                protocols,
            } => {
                check_non_zero_id(*ws_id, "ws_id")?;
                check_non_zero_id(*page_id, "page_id")?;
                check_non_empty_bounded_str(url, "url", MAX_WS_URL_BYTES)?;
                let valid_scheme = url
                    .get(..5)
                    .is_some_and(|p| p.eq_ignore_ascii_case("ws://"))
                    || url
                        .get(..6)
                        .is_some_and(|p| p.eq_ignore_ascii_case("wss://"));
                if !valid_scheme {
                    return Err(ValidationError::InvalidValue {
                        field: "url",
                        reason: "WebSocket URL must use ws:// or wss:// scheme",
                    });
                }
                if protocols.len() > MAX_WS_PROTOCOLS {
                    return Err(ValidationError::LengthExceeded {
                        field: "protocols",
                        len: protocols.len(),
                        max: MAX_WS_PROTOCOLS,
                    });
                }
                for protocol in protocols {
                    check_non_empty_bounded_str(protocol, "protocols[]", MAX_WS_HEADER_BYTES)?;
                    if protocol.bytes().any(|b| b.is_ascii_control()) {
                        return Err(ValidationError::InvalidValue {
                            field: "protocols[]",
                            reason: "WebSocket subprotocol must not contain control characters",
                        });
                    }
                }
                Ok(())
            }
            Self::WsSend { ws_id, data, .. } => {
                check_non_zero_id(*ws_id, "ws_id")?;
                check_bounded_len(data.len(), "data", MAX_WS_DATA_BYTES)
            }
            Self::WsClose { ws_id, reason, .. } => {
                check_non_zero_id(*ws_id, "ws_id")?;
                check_bounded_len(reason.len(), "reason", MAX_WS_REASON_BYTES)
            }
            _ => unreachable!("validate_ws_engine_message only called for Ws* variants"),
        }
    }
}

fn validate_ready(protocol_version: u32, engine_name: &str) -> Result<(), ValidationError> {
    if protocol_version != PROTOCOL_VERSION {
        return Err(ValidationError::UnsupportedVersion {
            expected: PROTOCOL_VERSION,
            actual: protocol_version,
        });
    }
    check_non_empty_bounded_str(engine_name, "engine_name", 256)
}

fn validate_download_requested(
    page_id: u64,
    url: &str,
    suggested_filename: &str,
    mime_type: &str,
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    check_non_empty_bounded_str(url, "url", MAX_URL_BYTES)?;
    check_bounded_len(suggested_filename.len(), "suggested_filename", 1024)?;
    check_bounded_len(mime_type.len(), "mime_type", 512)
}

fn validate_fetch_request(
    request_id: u64,
    page_id: u64,
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: &[u8],
) -> Result<(), ValidationError> {
    check_non_zero_id(request_id, "request_id")?;
    check_non_zero_id(page_id, "page_id")?;
    check_non_empty_bounded_str(method, "method", 64)?;
    check_non_empty_bounded_str(url, "url", MAX_URL_BYTES)?;
    validate_headers(headers)?;
    check_bounded_len(body.len(), "body", MAX_MESSAGE_BYTES)
}

pub(crate) fn validate_commit_frame_header(
    page_id: u64,
    generation: u64,
    width: u32,
    height: u32,
    scale: f32,
    lease_id: Option<u64>,
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    check_non_zero_id(generation, "generation")?;
    validate_viewport(width, height, scale, "commit_frame")?;
    if let Some(id) = lease_id {
        check_non_zero_id(id, "lease_id")?;
    }
    Ok(())
}

fn validate_commit_frame(
    page_id: u64,
    generation: u64,
    width: u32,
    height: u32,
    scale: f32,
    ops: &[DrawOp],
    lease_id: Option<u64>,
) -> Result<(), ValidationError> {
    validate_commit_frame_header(page_id, generation, width, height, scale, lease_id)?;
    validate_draw_ops(ops)?;
    Ok(())
}

fn validate_commit_frame_packed(
    page_id: u64,
    generation: u64,
    width: u32,
    height: u32,
    scale: f32,
    packed_ops: &[u8],
    lease_id: Option<u64>,
) -> Result<(), ValidationError> {
    validate_commit_frame_header(page_id, generation, width, height, scale, lease_id)?;
    check_bounded_len(packed_ops.len(), "packed_ops", MAX_MESSAGE_BYTES)?;
    let _ = crate::packed_draw::validate_packed_draw_ops(packed_ops)?;
    Ok(())
}

pub(crate) fn validate_commit_layer_tree_header(
    page_id: u64,
    generation: u64,
    viewport_width: u32,
    viewport_height: u32,
    scale: f32,
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    check_non_zero_id(generation, "generation")?;
    validate_viewport(viewport_width, viewport_height, scale, "commit_layer_tree")
}

pub(crate) fn validate_canvas2d_commit_ops_header(
    page_id: u64,
    canvas_id: u64,
    generation: u64,
    packed_ops: &[u8],
    op_count: u32,
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    check_canvas_id(canvas_id)?;
    check_non_zero_id(generation, "generation")?;
    if (op_count as usize) > MAX_DRAW_OPS_PER_FRAME {
        return Err(ValidationError::TooManyDrawOps {
            count: op_count as usize,
            max: MAX_DRAW_OPS_PER_FRAME,
        });
    }
    check_bounded_len(packed_ops.len(), "packed_ops", MAX_MESSAGE_BYTES)
}

fn check_canvas_id(canvas_id: u64) -> Result<(), ValidationError> {
    check_non_zero_id(canvas_id, "canvas_id")?;
    if (canvas_id & GPU_SLOT_NAMESPACE_MASK) != 0 {
        return Err(ValidationError::InvalidValue {
            field: "canvas_id",
            reason: "canvas_id must not set reserved GPU slot namespace bits",
        });
    }
    Ok(())
}

fn validate_canvas2d_dimensions(
    width: u32,
    height: u32,
    field: &'static str,
) -> Result<(), ValidationError> {
    if width == 0 || height == 0 || width > MAX_CANVAS_2D_DIM || height > MAX_CANVAS_2D_DIM {
        return Err(ValidationError::InvalidDimensions {
            field,
            width,
            height,
            max: MAX_CANVAS_2D_DIM,
        });
    }
    Ok(())
}

fn validate_create_canvas2d(
    page_id: u64,
    canvas_id: u64,
    width: u32,
    height: u32,
    format: ImagePixelFormat,
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    check_canvas_id(canvas_id)?;
    validate_canvas2d_dimensions(width, height, "canvas2d")?;
    let total_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(format.bytes_per_pixel()))
        .ok_or(ValidationError::InvalidDimensions {
            field: "canvas2d",
            width,
            height,
            max: MAX_CANVAS_2D_DIM,
        })?;
    if total_bytes > MAX_CANVAS_2D_BYTES {
        return Err(ValidationError::LengthExceeded {
            field: "canvas2d.bytes",
            len: total_bytes,
            max: MAX_CANVAS_2D_BYTES,
        });
    }
    Ok(())
}

fn validate_canvas2d_commit_ops(
    page_id: u64,
    canvas_id: u64,
    generation: u64,
    packed_ops: &[u8],
    op_count: u32,
) -> Result<(), ValidationError> {
    validate_canvas2d_commit_ops_header(page_id, canvas_id, generation, packed_ops, op_count)?;
    let summary = crate::packed_draw::validate_packed_draw_ops(packed_ops)?;
    if summary.op_count != op_count as usize {
        return Err(ValidationError::InvalidValue {
            field: "op_count",
            reason: "declared op_count does not match packed_ops entry count",
        });
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "validates every field of Canvas2DPutPixels without duplicating structs"
)]
fn validate_canvas2d_put_pixels(
    page_id: u64,
    canvas_id: u64,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    format: ImagePixelFormat,
    pixels: &[u8],
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    check_canvas_id(canvas_id)?;
    validate_canvas2d_region(x, y, width, height, "canvas2d_put_pixels")?;
    check_bounded_len(pixels.len(), "pixels", MAX_MESSAGE_BYTES)?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(format.bytes_per_pixel()))
        .ok_or(ValidationError::InvalidDimensions {
            field: "canvas2d_put_pixels",
            width,
            height,
            max: MAX_CANVAS_2D_DIM,
        })?;
    if pixels.len() != expected {
        return Err(ValidationError::ByteLengthMismatch {
            field: "pixels",
            expected,
            actual: pixels.len(),
        });
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "validates every field of Canvas2DReadbackRequest without duplicating structs"
)]
fn validate_canvas2d_readback_request(
    page_id: u64,
    request_id: u64,
    canvas_id: u64,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    format: ImagePixelFormat,
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    check_non_zero_id(request_id, "request_id")?;
    check_canvas_id(canvas_id)?;
    validate_canvas2d_region(x, y, width, height, "canvas2d_readback")?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(format.bytes_per_pixel()))
        .ok_or(ValidationError::InvalidDimensions {
            field: "canvas2d_readback",
            width,
            height,
            max: MAX_CANVAS_2D_DIM,
        })?;
    check_bounded_len(expected, "canvas2d_readback.bytes", MAX_CANVAS_2D_BYTES)
}

fn validate_canvas2d_readback_reply(
    page_id: u64,
    request_id: u64,
    ok: bool,
    width: u32,
    height: u32,
    pixels: &[u8],
    error: &str,
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    check_non_zero_id(request_id, "request_id")?;
    check_bounded_len(error.len(), "error", MAX_ERROR_BYTES)?;
    check_bounded_len(pixels.len(), "pixels", MAX_MESSAGE_BYTES)?;
    if ok {
        validate_canvas2d_dimensions(width, height, "canvas2d_readback")?;
        let px_count = (width as usize).checked_mul(height as usize).ok_or(
            ValidationError::InvalidDimensions {
                field: "canvas2d_readback",
                width,
                height,
                max: MAX_CANVAS_2D_DIM,
            },
        )?;
        let expected_4 = px_count.checked_mul(4);
        let expected_8 = px_count.checked_mul(8);
        if Some(pixels.len()) != expected_4 && Some(pixels.len()) != expected_8 {
            return Err(ValidationError::ByteLengthMismatch {
                field: "pixels",
                expected: expected_4.unwrap_or(usize::MAX),
                actual: pixels.len(),
            });
        }
        Ok(())
    } else {
        if !pixels.is_empty() {
            return Err(ValidationError::InvalidValue {
                field: "pixels",
                reason: "failed Canvas2DReadbackReply must not carry pixel bytes",
            });
        }
        if error.is_empty() {
            return Err(ValidationError::EmptyField { field: "error" });
        }
        Ok(())
    }
}

fn validate_canvas2d_region(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    field: &'static str,
) -> Result<(), ValidationError> {
    validate_canvas2d_dimensions(width, height, field)?;
    let max_end = u64::from(MAX_CANVAS_2D_DIM);
    let end_x = u64::from(x) + u64::from(width);
    let end_y = u64::from(y) + u64::from(height);
    if end_x > max_end {
        return Err(ValidationError::OutOfRange {
            field: "canvas2d.x + width",
            value: end_x,
            min: 1,
            max: max_end,
        });
    }
    if end_y > max_end {
        return Err(ValidationError::OutOfRange {
            field: "canvas2d.y + height",
            value: end_y,
            min: 1,
            max: max_end,
        });
    }
    Ok(())
}

fn validate_hello(protocol_version: u32, max_message_bytes: u32) -> Result<(), ValidationError> {
    if protocol_version != PROTOCOL_VERSION {
        return Err(ValidationError::UnsupportedVersion {
            expected: PROTOCOL_VERSION,
            actual: protocol_version,
        });
    }
    if max_message_bytes == 0 || (max_message_bytes as usize) > MAX_MESSAGE_BYTES {
        return Err(ValidationError::OutOfRange {
            field: "max_message_bytes",
            value: u64::from(max_message_bytes),
            min: 1,
            max: MAX_MESSAGE_BYTES as u64,
        });
    }
    Ok(())
}

fn validate_readback_reply(
    request_id: u64,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), ValidationError> {
    check_non_zero_id(request_id, "request_id")?;
    validate_dimensions(width, height, "canvas_readback")?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(ValidationError::InvalidDimensions {
            field: "canvas_readback",
            width,
            height,
            max: MAX_VIEWPORT_DIM,
        })?;
    if rgba.len() != expected {
        return Err(ValidationError::ByteLengthMismatch {
            field: "rgba",
            expected,
            actual: rgba.len(),
        });
    }
    Ok(())
}

fn validate_readback_request(
    request_id: u64,
    page_id: u64,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Result<(), ValidationError> {
    check_non_zero_id(request_id, "request_id")?;
    check_non_zero_id(page_id, "page_id")?;
    validate_dimensions(width, height, "canvas_readback")?;
    let max_end = u64::from(MAX_VIEWPORT_DIM);
    let end_x = u64::from(x) + u64::from(width);
    let end_y = u64::from(y) + u64::from(height);
    if end_x > max_end {
        return Err(ValidationError::OutOfRange {
            field: "canvas_readback.x + width",
            value: end_x,
            min: 1,
            max: max_end,
        });
    }
    if end_y > max_end {
        return Err(ValidationError::OutOfRange {
            field: "canvas_readback.y + height",
            value: end_y,
            min: 1,
            max: max_end,
        });
    }
    Ok(())
}

fn validate_find_result(
    page_id: u64,
    match_count: u32,
    active_index: u32,
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    if match_count == 0 {
        if active_index != 0 {
            return Err(ValidationError::OutOfRange {
                field: "active_index",
                value: u64::from(active_index),
                min: 0,
                max: 0,
            });
        }
    } else if active_index >= match_count {
        return Err(ValidationError::OutOfRange {
            field: "active_index",
            value: u64::from(active_index),
            min: 0,
            max: u64::from(match_count - 1),
        });
    }
    Ok(())
}

fn validate_media_append_ack(
    player_id: u64,
    request_id: u64,
    duration_s: f64,
    ready_state: u8,
    buffered: &[(f64, f64)],
    error_message: &str,
) -> Result<(), ValidationError> {
    check_non_zero_id(player_id, "player_id")?;
    check_non_zero_id(request_id, "request_id")?;
    check_finite_f64(duration_s, "duration_s")?;
    if ready_state > 4 {
        return Err(ValidationError::OutOfRange {
            field: "ready_state",
            value: u64::from(ready_state),
            min: 0,
            max: 4,
        });
    }
    validate_buffered_ranges(buffered)?;
    check_bounded_len(error_message.len(), "error_message", MAX_ERROR_BYTES)
}

fn validate_media_state_update(
    player_id: u64,
    current_time_s: f64,
    duration_s: f64,
    ready_state: u8,
    buffered: &[(f64, f64)],
    error_message: &str,
) -> Result<(), ValidationError> {
    check_non_zero_id(player_id, "player_id")?;
    check_finite_f64(current_time_s, "current_time_s")?;
    check_finite_f64(duration_s, "duration_s")?;
    if ready_state > 4 {
        return Err(ValidationError::OutOfRange {
            field: "ready_state",
            value: u64::from(ready_state),
            min: 0,
            max: 4,
        });
    }
    validate_buffered_ranges(buffered)?;
    check_bounded_len(error_message.len(), "error_message", MAX_ERROR_BYTES)
}

fn validate_buffered_ranges(ranges: &[(f64, f64)]) -> Result<(), ValidationError> {
    check_bounded_len(ranges.len(), "buffered", 256)?;
    for &(start, end) in ranges {
        check_finite_f64(start, "buffered.start")?;
        check_finite_f64(end, "buffered.end")?;
    }
    Ok(())
}

fn validate_register_font(
    font_id: u64,
    sfnt_bytes: &[u8],
    shm_lease: Option<ShmSliceRef>,
) -> Result<(), ValidationError> {
    check_non_zero_id(font_id, "font_id")?;
    match (sfnt_bytes.is_empty(), shm_lease) {
        (false, None) => check_bounded_len(sfnt_bytes.len(), "sfnt_bytes", MAX_MESSAGE_BYTES),
        (true, Some(slice)) => slice.validate(),
        (true, None) | (false, Some(_)) => Err(ValidationError::AmbiguousBlobTransport {
            field: "RegisterFont",
        }),
    }
}

fn validate_register_image(
    image_id: u64,
    width: u32,
    height: u32,
    format: ImagePixelFormat,
    pixels: &[u8],
    shm_lease: Option<ShmSliceRef>,
) -> Result<(), ValidationError> {
    check_non_zero_id(image_id, "image_id")?;
    validate_dimensions(width, height, "register_image")?;
    let expected_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(format.bytes_per_pixel()))
        .ok_or(ValidationError::InvalidDimensions {
            field: "register_image",
            width,
            height,
            max: MAX_VIEWPORT_DIM,
        })?;
    match (pixels.is_empty(), shm_lease) {
        (false, None) => {
            if pixels.len() != expected_bytes {
                return Err(ValidationError::ByteLengthMismatch {
                    field: "pixels",
                    expected: expected_bytes,
                    actual: pixels.len(),
                });
            }
            Ok(())
        }
        (true, Some(slice)) => {
            slice.validate()?;
            let expected_u64 = expected_bytes as u64;
            if slice.len != expected_u64 {
                return Err(ValidationError::ByteLengthMismatch {
                    field: "shm_lease.len",
                    expected: expected_bytes,
                    actual: usize::try_from(slice.len).unwrap_or(usize::MAX),
                });
            }
            Ok(())
        }
        (true, None) | (false, Some(_)) => Err(ValidationError::AmbiguousBlobTransport {
            field: "RegisterImage",
        }),
    }
}

fn validate_dimensions(
    width: u32,
    height: u32,
    field: &'static str,
) -> Result<(), ValidationError> {
    if width == 0 || height == 0 || width > MAX_VIEWPORT_DIM || height > MAX_VIEWPORT_DIM {
        return Err(ValidationError::InvalidDimensions {
            field,
            width,
            height,
            max: MAX_VIEWPORT_DIM,
        });
    }
    Ok(())
}

fn validate_viewport(
    width: u32,
    height: u32,
    scale: f32,
    field: &'static str,
) -> Result<(), ValidationError> {
    validate_dimensions(width, height, field)?;
    if !scale.is_finite() || scale <= 0.0 || scale > MAX_SCALE {
        return Err(ValidationError::InvalidFloat {
            field: "scale",
            value: f64::from(scale),
        });
    }
    Ok(())
}

fn validate_headers(headers: &[(String, String)]) -> Result<(), ValidationError> {
    if headers.len() > MAX_HEADERS {
        return Err(ValidationError::LengthExceeded {
            field: "headers",
            len: headers.len(),
            max: MAX_HEADERS,
        });
    }
    for (name, value) in headers {
        check_non_empty_bounded_str(name, "header.name", MAX_HEADER_NAME_BYTES)?;
        check_bounded_len(value.len(), "header.value", MAX_HEADER_VALUE_BYTES)?;
    }
    Ok(())
}

fn check_non_zero_id(value: u64, field: &'static str) -> Result<(), ValidationError> {
    if value == 0 {
        return Err(ValidationError::ZeroIdentifier { field });
    }
    Ok(())
}

fn check_bounded_len(len: usize, field: &'static str, max: usize) -> Result<(), ValidationError> {
    if len > max {
        return Err(ValidationError::LengthExceeded { field, len, max });
    }
    Ok(())
}

fn check_non_empty_bounded_str(
    value: &str,
    field: &'static str,
    max: usize,
) -> Result<(), ValidationError> {
    if value.is_empty() {
        return Err(ValidationError::EmptyField { field });
    }
    check_bounded_len(value.len(), field, max)
}
