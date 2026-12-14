//! Typed IPC messages exchanged between the safe Rust host and the
//! sandboxed `WebCore` engine daemon.

use serde::{Deserialize, Serialize};

use crate::draw::{DrawOp, check_finite_f32, check_finite_f64, check_unit_f32, validate_draw_ops};
use crate::error::ValidationError;
use crate::{
    MAX_ERROR_BYTES, MAX_HEADER_NAME_BYTES, MAX_HEADER_VALUE_BYTES, MAX_HEADERS, MAX_KEY_BYTES,
    MAX_MESSAGE_BYTES, MAX_SCALE, MAX_SHM_LEASE_BYTES, MAX_TEXT_INPUT_BYTES, MAX_TITLE_BYTES,
    MAX_URL_BYTES, MAX_VIEWPORT_DIM, MAX_ZOOM, MIN_ZOOM, PROTOCOL_VERSION, Validate,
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
    /// Releases a single lease previously transferred from the engine to the host.
    ReleaseLease {
        /// Lease identifier to release exactly once.
        lease_id: u64,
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
            Self::FetchResponseHead { .. } => "FetchResponseHead",
            Self::FetchResponseChunk { .. } => "FetchResponseChunk",
            Self::FetchResponseComplete { .. } => "FetchResponseComplete",
            Self::FetchResponseFailed { .. } => "FetchResponseFailed",
            Self::CanvasReadbackReply { .. } => "CanvasReadbackReply",
            Self::ReleaseLease { .. } => "ReleaseLease",
            Self::ClosePage { .. } => "ClosePage",
            Self::Shutdown => "Shutdown",
        }
    }
}

impl Validate for HostToEngine {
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
            Self::FetchResponseHead { .. }
            | Self::FetchResponseChunk { .. }
            | Self::FetchResponseComplete { .. }
            | Self::FetchResponseFailed { .. }
            | Self::CanvasReadbackReply { .. } => self.validate_host_reply(),
            Self::ReleaseLease { lease_id } => check_non_zero_id(*lease_id, "lease_id"),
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
            } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_finite_f64(*x, "wheel.x")?;
                check_finite_f64(*y, "wheel.y")?;
                check_finite_f32(*delta_x, "wheel.delta_x")?;
                check_finite_f32(*delta_y, "wheel.delta_y")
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
            _ => unreachable!("validate_host_reply only called for reply variants"),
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
    },
    /// Normalized page load progress update in `0.0..=1.0`.
    LoadProgress {
        /// Source page identifier.
        page_id: u64,
        /// Progress fraction in `0.0..=1.0`.
        progress: f32,
    },
    /// Document title changed.
    TitleChanged {
        /// Source page identifier.
        page_id: u64,
        /// Updated document title.
        title: String,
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
            Self::TitleChanged { .. } => "TitleChanged",
            Self::NavigationFinished { .. } => "NavigationFinished",
            Self::NavigationFailed { .. } => "NavigationFailed",
            Self::CursorChanged { .. } => "CursorChanged",
            Self::DownloadRequested { .. } => "DownloadRequested",
            Self::FetchRequest { .. } => "FetchRequest",
            Self::FetchCancel { .. } => "FetchCancel",
            Self::RegisterFont { .. } => "RegisterFont",
            Self::RegisterImage { .. } => "RegisterImage",
            Self::CommitFrame { .. } => "CommitFrame",
            Self::CanvasReadbackRequest { .. } => "CanvasReadbackRequest",
            Self::JsResult { .. } => "JsResult",
            Self::FindResult { .. } => "FindResult",
            Self::Error { .. } => "Error",
        }
    }
}

impl Validate for EngineToHost {
    fn validate(&self) -> Result<(), ValidationError> {
        match self {
            Self::Ready {
                protocol_version,
                engine_name,
            } => validate_ready(*protocol_version, engine_name),
            Self::NavigationStarted { page_id, url }
            | Self::NavigationCommitted { page_id, url, .. }
            | Self::NavigationFinished { page_id, url } => {
                check_non_zero_id(*page_id, "page_id")?;
                check_bounded_len(url.len(), "url", MAX_URL_BYTES)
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
            Self::CursorChanged { page_id, .. } => check_non_zero_id(*page_id, "page_id"),
            Self::DownloadRequested {
                page_id,
                url,
                suggested_filename,
                mime_type,
            } => validate_download_requested(*page_id, url, suggested_filename, mime_type),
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
            Self::Error { message, .. } => {
                check_bounded_len(message.len(), "message", MAX_ERROR_BYTES)
            }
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

fn validate_commit_frame(
    page_id: u64,
    generation: u64,
    width: u32,
    height: u32,
    scale: f32,
    ops: &[DrawOp],
    lease_id: Option<u64>,
) -> Result<(), ValidationError> {
    check_non_zero_id(page_id, "page_id")?;
    check_non_zero_id(generation, "generation")?;
    validate_viewport(width, height, scale, "commit_frame")?;
    if let Some(id) = lease_id {
        check_non_zero_id(id, "lease_id")?;
    }
    validate_draw_ops(ops)?;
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
