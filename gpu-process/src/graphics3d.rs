//! Zero-copy 3D graphics (`WebGL2` / `WebGPU`) swapchains, external surface
//! importers, and Cherenkov `PageCompositor` composition on Monel's single
//! shared `wgpu::Device`.
//!
//! All 3D frame transfers follow the move-only `monel_frame::ExternalFrame`
//! lifecycle (`Rendered -> Acquired -> Submitted -> Released`) so the producer
//! never writes into a slot while Cherenkov is reading it, and every active
//! lease is explicitly released on presentation swap, resize, teardown, or
//! owning `WebContentProcessId` crash recovery.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::{Arc, Mutex};

use cherenkov_gpu::interop::{FrameColor, Primaries, RgbAlpha, SharedDevice, Transfer};
use monel_frame::{
    Acquired as FrameAcquired, ExternalFrame as FrameLease, FrameTransport,
    Rendered as FrameRendered, Submitted as FrameSubmitted,
};
use thiserror::Error;
use tracing::debug;

use crate::compositor::{
    CompositorError, CompositorLayerId, CompositorTransaction, PageCompositor, RevokeProcessReport,
    WebContentProcessId,
};
#[cfg(target_os = "linux")]
use crate::scene::NativeImageDescriptor;
use crate::scene::PixelFormat;

/// Minimum number of color buffers in a [`SwapChain3D`] (double-buffered).
pub const MIN_SWAPCHAIN_BUFFERS: u32 = 2;
/// Maximum number of color buffers in a [`SwapChain3D`] (triple-buffered).
pub const MAX_SWAPCHAIN_BUFFERS: u32 = 3;

/// Domain-scoped identifier for a 3D swapchain or `WebGL2` external surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Surface3DId(NonZeroU64);

impl Surface3DId {
    /// Wraps a non-zero raw surface identifier.
    #[must_use]
    pub const fn new(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Creates a surface identifier from a raw `u64`, returning `None` for zero.
    #[must_use]
    pub const fn from_u64(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(id) => Some(Self(id)),
            None => None,
        }
    }

    /// Returns the raw non-zero numeric identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for Surface3DId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "surface3d:{}", self.0)
    }
}

/// Supported color attachment formats for zero-copy 3D composition into
/// Cherenkov.
///
/// Cherenkov's `ExternalFrame::rgb` decodes `color.transfer` directly, so
/// sRGB-suffixed texture formats are intentionally excluded in favor of
/// explicit [`FrameColor`] metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorFormat3D {
    /// 8-bit normalized RGBA (`wgpu::TextureFormat::Rgba8Unorm`).
    Rgba8Unorm,
    /// 8-bit normalized BGRA (`wgpu::TextureFormat::Bgra8Unorm`).
    Bgra8Unorm,
    /// Half-precision floating-point HDR RGBA (`wgpu::TextureFormat::Rgba16Float`),
    /// supporting Three.js `PMREMGenerator`, IBL, and extended-range highlights.
    Rgba16Float,
}

impl ColorFormat3D {
    /// Returns the underlying `wgpu::TextureFormat`.
    #[must_use]
    pub const fn wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
            Self::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
            Self::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        }
    }

    /// Converts a `wgpu::TextureFormat` into a supported [`ColorFormat3D`].
    ///
    /// # Errors
    /// Returns [`Graphics3DError::UnsupportedExternalTextureFormat`] for any
    /// format not accepted by Cherenkov's external RGB composition path.
    pub const fn from_wgpu(format: wgpu::TextureFormat) -> Result<Self, Graphics3DError> {
        match format {
            wgpu::TextureFormat::Rgba8Unorm => Ok(Self::Rgba8Unorm),
            wgpu::TextureFormat::Bgra8Unorm => Ok(Self::Bgra8Unorm),
            wgpu::TextureFormat::Rgba16Float => Ok(Self::Rgba16Float),
            other => Err(Graphics3DError::UnsupportedExternalTextureFormat(other)),
        }
    }

    /// Converts a Monel bridge [`PixelFormat`] into a supported [`ColorFormat3D`].
    ///
    /// # Errors
    /// Returns [`Graphics3DError::UnsupportedExternalTextureFormat`] when the
    /// pixel format is not supported for zero-copy Cherenkov RGB external
    /// frames.
    pub const fn from_pixel_format(format: PixelFormat) -> Result<Self, Graphics3DError> {
        Self::from_wgpu(format.wgpu_format())
    }

    /// Converts this 3D color format to the corresponding Monel bridge
    /// [`PixelFormat`] for shared native HAL import helpers.
    #[must_use]
    pub const fn pixel_format(self) -> PixelFormat {
        match self {
            Self::Rgba8Unorm => PixelFormat::Rgba8,
            Self::Bgra8Unorm => PixelFormat::Bgra8,
            Self::Rgba16Float => PixelFormat::Rgba16F,
        }
    }

    /// Returns the number of bytes per pixel for a single-sampled color plane.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Rgba8Unorm | Self::Bgra8Unorm => 4,
            Self::Rgba16Float => 8,
        }
    }

    /// Returns `true` when this format preserves extended-range HDR values.
    #[must_use]
    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::Rgba16Float)
    }
}

/// Optional depth/stencil attachment formats supported by [`SwapChain3D`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthStencilFormat3D {
    /// 24-bit (or higher) depth buffer (`wgpu::TextureFormat::Depth24Plus`).
    Depth24Plus,
    /// 32-bit floating-point depth buffer (`wgpu::TextureFormat::Depth32Float`).
    Depth32Float,
    /// 24-bit depth plus 8-bit stencil (`wgpu::TextureFormat::Depth24PlusStencil8`).
    Depth24PlusStencil8,
}

impl DepthStencilFormat3D {
    /// Returns the underlying `wgpu::TextureFormat`.
    #[must_use]
    pub const fn wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Depth24Plus => wgpu::TextureFormat::Depth24Plus,
            Self::Depth32Float => wgpu::TextureFormat::Depth32Float,
            Self::Depth24PlusStencil8 => wgpu::TextureFormat::Depth24PlusStencil8,
        }
    }

    /// Returns `true` when the attachment includes a stencil channel.
    #[must_use]
    pub const fn has_stencil(self) -> bool {
        matches!(self, Self::Depth24PlusStencil8)
    }
}

/// Canonical `FrameColor` presets for 3D swapchains and `WebGL2` external
/// surfaces composing into Cherenkov.
pub struct FrameColor3D;

impl FrameColor3D {
    /// Standard sRGB transfer on BT.709 primaries (`Rgba8Unorm` / `Bgra8Unorm`).
    pub const SRGB: FrameColor = FrameColor::SRGB;

    /// Display P3 primaries with sRGB piecewise transfer for wide-gamut 8-bit
    /// 3D canvases.
    pub const DISPLAY_P3: FrameColor = FrameColor {
        primaries: Primaries::DisplayP3,
        transfer: Transfer::Srgb,
        ..FrameColor::SRGB
    };

    /// Linear-light extended-range Display P3 for `Rgba16Float` HDR rendering.
    pub const LINEAR_DISPLAY_P3: FrameColor = FrameColor::LINEAR_P3;
}

/// Configuration for a shared-device [`SwapChain3D`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface3DConfig {
    /// Surface width in physical pixels.
    pub width: u32,
    /// Surface height in physical pixels.
    pub height: u32,
    /// Color attachment pixel format (`Rgba8Unorm`, `Bgra8Unorm`, or
    /// `Rgba16Float` HDR).
    pub color_format: ColorFormat3D,
    /// Optional depth or depth/stencil attachment format.
    pub depth_stencil: Option<DepthStencilFormat3D>,
    /// Multisample count (`1` for single-sampled, `4` for 4x MSAA with an
    /// automatic single-sampled resolve target).
    pub sample_count: u32,
    /// Color primaries and transfer encoding passed to Cherenkov.
    pub color: FrameColor,
    /// Alpha convention used when composing into Cherenkov.
    pub alpha: RgbAlpha,
    /// Number of swapchain color buffers (`2` for double-buffered, `3` for
    /// triple-buffered).
    pub buffer_count: u32,
}

impl Surface3DConfig {
    /// Creates a double-buffered sRGB `Rgba8Unorm` configuration with
    /// `Depth24Plus` depth testing.
    #[must_use]
    pub const fn sdr_rgba8(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            color_format: ColorFormat3D::Rgba8Unorm,
            depth_stencil: Some(DepthStencilFormat3D::Depth24Plus),
            sample_count: 1,
            color: FrameColor3D::SRGB,
            alpha: RgbAlpha::Premultiplied,
            buffer_count: MIN_SWAPCHAIN_BUFFERS,
        }
    }

    /// Creates a double-buffered sRGB `Bgra8Unorm` configuration with
    /// `Depth24Plus` depth testing.
    #[must_use]
    pub const fn sdr_bgra8(width: u32, height: u32) -> Self {
        Self {
            color_format: ColorFormat3D::Bgra8Unorm,
            ..Self::sdr_rgba8(width, height)
        }
    }

    /// Creates a double-buffered wide-gamut Display P3 `Rgba8Unorm`
    /// configuration with `Depth24Plus` depth testing.
    #[must_use]
    pub const fn display_p3_rgba8(width: u32, height: u32) -> Self {
        Self {
            color: FrameColor3D::DISPLAY_P3,
            ..Self::sdr_rgba8(width, height)
        }
    }

    /// Creates a double-buffered HDR linear Display P3 `Rgba16Float`
    /// configuration with `Depth32Float` depth testing.
    #[must_use]
    pub const fn hdr_rgba16f(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            color_format: ColorFormat3D::Rgba16Float,
            depth_stencil: Some(DepthStencilFormat3D::Depth32Float),
            sample_count: 1,
            color: FrameColor3D::LINEAR_DISPLAY_P3,
            alpha: RgbAlpha::Premultiplied,
            buffer_count: MIN_SWAPCHAIN_BUFFERS,
        }
    }

    /// Overrides the color format.
    #[must_use]
    pub const fn with_color_format(mut self, color_format: ColorFormat3D) -> Self {
        self.color_format = color_format;
        self
    }

    /// Overrides the optional depth/stencil attachment format.
    #[must_use]
    pub const fn with_depth_stencil(mut self, depth_stencil: Option<DepthStencilFormat3D>) -> Self {
        self.depth_stencil = depth_stencil;
        self
    }

    /// Overrides the MSAA sample count (`1` or `4`).
    #[must_use]
    pub const fn with_sample_count(mut self, sample_count: u32) -> Self {
        self.sample_count = sample_count;
        self
    }

    /// Enables 4x MSAA with an automatic single-sampled resolve target.
    #[must_use]
    pub const fn with_msaa_4x(mut self) -> Self {
        self.sample_count = 4;
        self
    }

    /// Overrides the `FrameColor` encoding passed to Cherenkov.
    #[must_use]
    pub const fn with_color(mut self, color: FrameColor) -> Self {
        self.color = color;
        self
    }

    /// Overrides the alpha composition convention.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: RgbAlpha) -> Self {
        self.alpha = alpha;
        self
    }

    /// Overrides the swapchain ring-buffer length (`2` or `3`).
    #[must_use]
    pub const fn with_buffer_count(mut self, buffer_count: u32) -> Self {
        self.buffer_count = buffer_count;
        self
    }

    /// Validates all surface dimensions, sample count, buffer count, and color
    /// metadata against the active GPU device's maximum 2D texture extent.
    ///
    /// # Errors
    /// Returns a precise [`Graphics3DError`] when any configuration invariant
    /// is violated.
    pub fn validate(&self, max_texture_dimension_2d: u32) -> Result<(), Graphics3DError> {
        validate_surface_dimensions(self.width, self.height, max_texture_dimension_2d)?;
        if !matches!(self.sample_count, 1 | 4) {
            return Err(Graphics3DError::UnsupportedSampleCount(self.sample_count));
        }
        if !(MIN_SWAPCHAIN_BUFFERS..=MAX_SWAPCHAIN_BUFFERS).contains(&self.buffer_count) {
            return Err(Graphics3DError::UnsupportedBufferCount(self.buffer_count));
        }
        validate_frame_color(self.color)?;
        Ok(())
    }
}

/// Errors produced by 3D swapchains, external surface imports, and Cherenkov
/// presentation.
#[derive(Debug, Error)]
pub enum Graphics3DError {
    /// Requested width or height was zero or exceeded the GPU's 2D texture
    /// limit.
    #[error(
        "invalid 3D surface dimensions {width}x{height} (valid range: 1..={max_dimension} per axis)"
    )]
    InvalidDimensions {
        /// Requested width in pixels.
        width: u32,
        /// Requested height in pixels.
        height: u32,
        /// Device `max_texture_dimension_2d` limit.
        max_dimension: u32,
    },
    /// Requested MSAA sample count is not supported (must be `1` or `4`).
    #[error("unsupported 3D surface sample count {0} (expected 1 or 4)")]
    UnsupportedSampleCount(u32),
    /// Requested swapchain buffer count is out of bounds (`2` or `3`).
    #[error("unsupported 3D swapchain buffer count {0} (expected 2 or 3)")]
    UnsupportedBufferCount(u32),
    /// Frame color metadata contained non-finite or non-positive luminance
    /// levels.
    #[error("invalid 3D frame color metadata: {0}")]
    InvalidFrameColor(&'static str),
    /// External texture format cannot be composed zero-copy by Cherenkov.
    #[error(
        "unsupported external 3D texture format {0:?} (expected Rgba8Unorm, Bgra8Unorm, or Rgba16Float)"
    )]
    UnsupportedExternalTextureFormat(wgpu::TextureFormat),
    /// External texture violated geometry, sample-count, or usage invariants.
    #[error("invalid external 3D texture: {0}")]
    InvalidExternalTexture(&'static str),
    /// Native external handle import failed validation or backend import.
    #[error("invalid native 3D surface handle: {0}")]
    InvalidNativeHandle(String),
    /// Every buffer slot in the swapchain is currently acquired, submitted, or
    /// pinned for presentation.
    #[error(
        "swapchain {surface_id} has no available back buffer (all {buffer_count} slots are in use)"
    )]
    NoAvailableBackBuffer {
        /// Owning swapchain identifier.
        surface_id: Surface3DId,
        /// Configured swapchain slot count.
        buffer_count: usize,
    },
    /// A depth/stencil-enabled swapchain already has an acquired back buffer
    /// actively using its shared depth/stencil attachment.
    #[error(
        "swapchain {surface_id} depth/stencil attachment is already acquired by an in-flight back buffer"
    )]
    DepthAttachmentInUse {
        /// Owning swapchain identifier.
        surface_id: Surface3DId,
    },
    /// A frame lease was passed to a different surface than the one that
    /// minted it.
    #[error("frame lease belongs to {actual}, expected {expected}")]
    SurfaceMismatch {
        /// Expected owning surface.
        expected: Surface3DId,
        /// Surface recorded on the lease.
        actual: Surface3DId,
    },
    /// A frame lease originated from a generation superseded by `resize`.
    #[error(
        "stale frame lease for {surface_id}: lease generation {lease_generation} != current {current_generation}"
    )]
    StaleFrameLease {
        /// Owning surface identifier.
        surface_id: Surface3DId,
        /// Generation encoded in the stale lease.
        lease_generation: u64,
        /// Active swapchain generation.
        current_generation: u64,
    },
    /// A surface registry attempted to register a duplicate [`Surface3DId`].
    #[error("3D surface {0} is already registered")]
    SurfaceAlreadyExists(Surface3DId),
    /// Cherenkov `PageCompositor` rejected the frame attachment or revocation.
    #[error("compositor error: {0}")]
    Compositor(#[from] CompositorError),
}

/// Monotonic GPU queue ordering token tracked across `monel_frame` state
/// transitions on Monel's single shared `wgpu::Device`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueueSyncToken(pub u64);

/// Lease identity carried inside `monel_frame::ExternalFrame` for a
/// [`SwapChain3D`] frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrameLease3D {
    /// Owning swapchain surface identifier.
    pub surface_id: Surface3DId,
    /// Ring-buffer slot index within the swapchain.
    pub slot_index: usize,
    /// Swapchain resize generation when this slot was allocated.
    pub generation: u64,
    /// Monotonic frame serial number assigned by the swapchain.
    pub frame_serial: u64,
}

/// `monel_frame::FrameTransport` implementation for zero-copy `SwapChain3D`
/// frames sharing Monel's single `wgpu::Device`.
#[derive(Debug)]
pub struct SharedDeviceFrameTransport;

impl FrameTransport for SharedDeviceFrameTransport {
    type Resource = FrameLease3D;
    type AcquireSync = QueueSyncToken;
    type SubmissionSync = QueueSyncToken;
    type ReleaseSync = QueueSyncToken;
}

/// Lease identity carried inside `monel_frame::ExternalFrame` for a
/// [`WebGlExternalSurface`] imported frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExternalFrameLease {
    /// Owning `WebGL2` external surface identifier.
    pub surface_id: Surface3DId,
    /// Monotonic import serial number.
    pub frame_serial: u64,
    /// Imported texture dimensions `(width, height)`.
    pub size: (u32, u32),
    /// Imported color format.
    pub format: ColorFormat3D,
}

/// `monel_frame::FrameTransport` implementation for externally rendered
/// `WebGL2` / `ANGLE` surfaces imported into Monel's shared `wgpu::Device`.
#[derive(Debug)]
pub struct WebGlExternalTransport;

impl FrameTransport for WebGlExternalTransport {
    type Resource = ExternalFrameLease;
    type AcquireSync = QueueSyncToken;
    type SubmissionSync = QueueSyncToken;
    type ReleaseSync = QueueSyncToken;
}

/// Proof that a previously presented swapchain frame completed its full
/// `monel_frame` lifecycle (`Rendered -> Acquired -> Submitted -> Released`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleasedFrame3D {
    /// Lease that was released back to the swapchain ring buffer.
    pub lease: FrameLease3D,
    /// Synchronization token recorded when the frame was released.
    pub release_sync: QueueSyncToken,
}

/// Result returned by [`SwapChain3D::present_to_compositor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentReceipt3D {
    /// Lease currently bound to the compositor layer.
    pub presented_lease: FrameLease3D,
    /// Synchronization token recorded when submitting to `PageCompositor`.
    pub submission_sync: QueueSyncToken,
    /// Previous presented frame that was transitioned to `Released` and
    /// recycled into the ring buffer, if any.
    pub released_previous: Option<ReleasedFrame3D>,
}

/// Result returned by [`WebGlExternalSurface::present_to_compositor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalPresentReceipt {
    /// Lease currently bound to the compositor layer.
    pub presented_lease: ExternalFrameLease,
    /// Synchronization token recorded when submitting to `PageCompositor`.
    pub submission_sync: QueueSyncToken,
    /// Previous external frame lease released when superseded, if any.
    pub released_previous: Option<ExternalFrameLease>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Available,
    Acquired { frame_serial: u64 },
    Submitted { frame_serial: u64 },
    Presented { frame_serial: u64 },
}

#[derive(Debug)]
struct SwapChainSlotTracker {
    generation: u64,
    next_cursor: usize,
    next_frame_serial: u64,
    next_sync_token: u64,
    states: Vec<SlotState>,
}

impl SwapChainSlotTracker {
    fn new(buffer_count: usize) -> Self {
        Self {
            generation: 1,
            next_cursor: 0,
            next_frame_serial: 1,
            next_sync_token: 1,
            states: vec![SlotState::Available; buffer_count],
        }
    }

    fn alloc_sync_token(&mut self) -> QueueSyncToken {
        let token = QueueSyncToken(self.next_sync_token);
        self.next_sync_token = self.next_sync_token.wrapping_add(1).max(1);
        token
    }

    fn acquire_slot(
        &mut self,
        surface_id: Surface3DId,
        has_depth_stencil: bool,
    ) -> Result<FrameLease3D, Graphics3DError> {
        if has_depth_stencil
            && self
                .states
                .iter()
                .any(|state| matches!(state, SlotState::Acquired { .. }))
        {
            return Err(Graphics3DError::DepthAttachmentInUse { surface_id });
        }
        let count = self.states.len();
        for offset in 0..count {
            let slot_index = (self.next_cursor + offset) % count;
            if self.states[slot_index] == SlotState::Available {
                let frame_serial = self.next_frame_serial;
                self.next_frame_serial = self.next_frame_serial.wrapping_add(1).max(1);
                self.states[slot_index] = SlotState::Acquired { frame_serial };
                self.next_cursor = (slot_index + 1) % count;
                return Ok(FrameLease3D {
                    surface_id,
                    slot_index,
                    generation: self.generation,
                    frame_serial,
                });
            }
        }
        Err(Graphics3DError::NoAvailableBackBuffer {
            surface_id,
            buffer_count: count,
        })
    }

    fn mark_available_if_current(&mut self, lease: FrameLease3D) {
        if lease.generation == self.generation
            && let Some(slot) = self.states.get_mut(lease.slot_index)
        {
            *slot = SlotState::Available;
        }
    }
}

struct SwapChainSlot {
    present_texture: wgpu::Texture,
    present_view: wgpu::TextureView,
    _msaa_texture: Option<wgpu::Texture>,
    msaa_view: Option<wgpu::TextureView>,
}

struct DepthStencilBuffer {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

struct PresentedSlot {
    frame: FrameLease<SharedDeviceFrameTransport, FrameSubmitted<QueueSyncToken>>,
    _texture: wgpu::Texture,
}

/// Move-only back buffer acquired from [`SwapChain3D::acquire_back_buffer`].
///
/// The producer renders 3D passes into [`Self::color_attachment`] (and optional
/// [`Self::depth_stencil_attachment`]), submits GPU work to the shared queue,
/// and passes this value by move to [`SwapChain3D::submit_frame`]. Dropping an
/// unsubmitted `BackBuffer3D` safely returns its slot to the swapchain.
pub struct BackBuffer3D {
    lease: FrameLease3D,
    size: (u32, u32),
    color_format: ColorFormat3D,
    sample_count: u32,
    present_texture: wgpu::Texture,
    present_view: wgpu::TextureView,
    msaa_view: Option<wgpu::TextureView>,
    depth_stencil_view: Option<wgpu::TextureView>,
    tracker: Arc<Mutex<SwapChainSlotTracker>>,
    consumed: bool,
}

impl fmt::Debug for BackBuffer3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BackBuffer3D")
            .field("lease", &self.lease)
            .field("size", &self.size)
            .field("color_format", &self.color_format)
            .field("sample_count", &self.sample_count)
            .finish_non_exhaustive()
    }
}

impl BackBuffer3D {
    /// Returns the typed lease metadata for this back buffer.
    #[must_use]
    pub const fn lease(&self) -> FrameLease3D {
        self.lease
    }

    /// Returns the back buffer dimensions `(width, height)` in pixels.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Returns the color format of this back buffer.
    #[must_use]
    pub const fn color_format(&self) -> ColorFormat3D {
        self.color_format
    }

    /// Returns the sample count (`1` or `4`).
    #[must_use]
    pub const fn sample_count(&self) -> u32 {
        self.sample_count
    }

    /// Returns the active render-pass color view (the 4x MSAA attachment when
    /// MSAA is enabled, or the single-sampled present texture view otherwise).
    #[must_use]
    pub const fn color_view(&self) -> &wgpu::TextureView {
        match self.msaa_view.as_ref() {
            Some(msaa) => msaa,
            None => &self.present_view,
        }
    }

    /// Returns the single-sampled resolve target view when 4x MSAA is active,
    /// or `None` for single-sampled surfaces.
    #[must_use]
    pub const fn resolve_target(&self) -> Option<&wgpu::TextureView> {
        if self.msaa_view.is_some() {
            Some(&self.present_view)
        } else {
            None
        }
    }

    /// Returns the depth/stencil attachment view if configured.
    #[must_use]
    pub const fn depth_stencil_view(&self) -> Option<&wgpu::TextureView> {
        self.depth_stencil_view.as_ref()
    }

    /// Returns the single-sampled presentation texture that will be handed
    /// zero-copy to `PageCompositor`.
    #[must_use]
    pub const fn present_texture(&self) -> &wgpu::Texture {
        &self.present_texture
    }

    /// Builds a `wgpu::RenderPassColorAttachment` automatically wired with
    /// `view` and `resolve_target` for either 1x or 4x MSAA.
    #[must_use]
    pub const fn color_attachment(
        &self,
        ops: wgpu::Operations<wgpu::Color>,
    ) -> wgpu::RenderPassColorAttachment<'_> {
        wgpu::RenderPassColorAttachment {
            view: self.color_view(),
            depth_slice: None,
            resolve_target: self.resolve_target(),
            ops,
        }
    }

    /// Builds a `wgpu::RenderPassDepthStencilAttachment` when depth/stencil is
    /// configured on the owning swapchain.
    #[must_use]
    pub const fn depth_stencil_attachment(
        &self,
        depth_ops: Option<wgpu::Operations<f32>>,
        stencil_ops: Option<wgpu::Operations<u32>>,
    ) -> Option<wgpu::RenderPassDepthStencilAttachment<'_>> {
        match self.depth_stencil_view.as_ref() {
            Some(view) => Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops,
                stencil_ops,
            }),
            None => None,
        }
    }
}

impl Drop for BackBuffer3D {
    fn drop(&mut self) {
        if !self.consumed {
            let mut tracker = self
                .tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            tracker.mark_available_if_current(self.lease);
        }
    }
}

/// Move-only rendered 3D frame holding an active `monel_frame` `Acquired`
/// lease ready for zero-copy composition into [`PageCompositor`].
///
/// Created by [`SwapChain3D::submit_frame`] and consumed by
/// [`SwapChain3D::present_to_compositor`]. Dropping an unpresented
/// `SubmittedFrame3D` completes its `monel_frame` release transition and returns
/// the swapchain slot to `Available`.
pub struct SubmittedFrame3D {
    lease: FrameLease3D,
    size: (u32, u32),
    color_format: ColorFormat3D,
    alpha: RgbAlpha,
    color: FrameColor,
    texture: wgpu::Texture,
    frame: Option<FrameLease<SharedDeviceFrameTransport, FrameAcquired<QueueSyncToken>>>,
    tracker: Arc<Mutex<SwapChainSlotTracker>>,
}

impl fmt::Debug for SubmittedFrame3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubmittedFrame3D")
            .field("lease", &self.lease)
            .field("size", &self.size)
            .field("color_format", &self.color_format)
            .field("alpha", &self.alpha)
            .finish_non_exhaustive()
    }
}

impl SubmittedFrame3D {
    /// Returns the typed frame lease identity.
    #[must_use]
    pub const fn lease(&self) -> FrameLease3D {
        self.lease
    }

    /// Returns the single-sampled resolved color `wgpu::Texture`.
    #[must_use]
    pub const fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Returns the frame dimensions `(width, height)` in pixels.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Returns the color format.
    #[must_use]
    pub const fn color_format(&self) -> ColorFormat3D {
        self.color_format
    }

    /// Returns the alpha convention passed to Cherenkov.
    #[must_use]
    pub const fn alpha(&self) -> RgbAlpha {
        self.alpha
    }

    /// Returns the `FrameColor` encoding passed to Cherenkov.
    #[must_use]
    pub const fn color(&self) -> FrameColor {
        self.color
    }
}

impl Drop for SubmittedFrame3D {
    fn drop(&mut self) {
        if let Some(acquired) = self.frame.take() {
            let mut tracker = self
                .tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sync = tracker.alloc_sync_token();
            let (released_lease, _) = acquired.submit(sync).release(sync).into_released_parts();
            tracker.mark_available_if_current(released_lease);
        }
    }
}

/// Double- or triple-buffered 3D swapchain allocated on Monel's single shared
/// `wgpu::Device` (`SharedDevice`) for zero-copy composition into Cherenkov.
pub struct SwapChain3D {
    id: Surface3DId,
    owner_process: WebContentProcessId,
    shared_device: SharedDevice,
    config: Surface3DConfig,
    slots: Vec<SwapChainSlot>,
    depth_stencil: Option<DepthStencilBuffer>,
    tracker: Arc<Mutex<SwapChainSlotTracker>>,
    presented: Option<PresentedSlot>,
}

impl fmt::Debug for SwapChain3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SwapChain3D")
            .field("id", &self.id)
            .field("owner_process", &self.owner_process)
            .field("config", &self.config)
            .field("generation", &self.generation())
            .finish_non_exhaustive()
    }
}

impl SwapChain3D {
    /// Allocates a new shared-device 3D swapchain with the requested color,
    /// optional depth/stencil, MSAA, and buffering configuration.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] when `config` violates dimension, sample
    /// count, buffer count, or color-space invariants.
    pub fn new(
        id: Surface3DId,
        owner_process: WebContentProcessId,
        shared_device: SharedDevice,
        config: Surface3DConfig,
    ) -> Result<Self, Graphics3DError> {
        let max_dim = shared_device.device.limits().max_texture_dimension_2d;
        config.validate(max_dim)?;

        let (slots, depth_stencil) =
            allocate_swapchain_attachments(&shared_device.device, id, config);
        let buffer_count = slots.len();

        Ok(Self {
            id,
            owner_process,
            shared_device,
            config,
            slots,
            depth_stencil,
            tracker: Arc::new(Mutex::new(SwapChainSlotTracker::new(buffer_count))),
            presented: None,
        })
    }

    /// Returns this swapchain's domain identifier.
    #[must_use]
    pub const fn id(&self) -> Surface3DId {
        self.id
    }

    /// Returns the owning `WebContent` auxiliary process identifier.
    #[must_use]
    pub const fn owner_process(&self) -> WebContentProcessId {
        self.owner_process
    }

    /// Returns the active [`Surface3DConfig`].
    #[must_use]
    pub const fn config(&self) -> Surface3DConfig {
        self.config
    }

    /// Returns the current surface dimensions `(width, height)` in pixels.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Returns the current resize generation counter.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .generation
    }

    /// Returns the configured ring-buffer slot count (`2` or `3`).
    #[must_use]
    pub fn buffer_count(&self) -> usize {
        self.slots.len()
    }

    /// Returns how many ring-buffer slots are currently `Available`.
    #[must_use]
    pub fn available_buffer_count(&self) -> usize {
        self.tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .states
            .iter()
            .filter(|state| **state == SlotState::Available)
            .count()
    }

    /// Returns the underlying `SharedDevice`.
    #[must_use]
    pub const fn shared_device(&self) -> &SharedDevice {
        &self.shared_device
    }

    /// Acquires the next available back buffer from the ring buffer.
    ///
    /// When depth/stencil testing is configured, all ring slots share one
    /// [`DepthStencilBuffer`], so only one [`BackBuffer3D`] may be actively
    /// acquired for command encoding at a time; submit or drop the active back
    /// buffer before acquiring the next ring slot.
    ///
    /// # Errors
    /// Returns [`Graphics3DError::DepthAttachmentInUse`] if a depth-enabled
    /// back buffer is already acquired, or
    /// [`Graphics3DError::NoAvailableBackBuffer`] when all ring slots are in
    /// use.
    pub fn acquire_back_buffer(&mut self) -> Result<BackBuffer3D, Graphics3DError> {
        let has_depth_stencil = self.depth_stencil.is_some();
        let lease = {
            let mut tracker = self
                .tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            tracker.acquire_slot(self.id, has_depth_stencil)?
        };
        let slot = &self.slots[lease.slot_index];
        Ok(BackBuffer3D {
            lease,
            size: (self.config.width, self.config.height),
            color_format: self.config.color_format,
            sample_count: self.config.sample_count,
            present_texture: slot.present_texture.clone(),
            present_view: slot.present_view.clone(),
            msaa_view: slot.msaa_view.clone(),
            depth_stencil_view: self.depth_stencil.as_ref().map(|ds| ds.view.clone()),
            tracker: Arc::clone(&self.tracker),
            consumed: false,
        })
    }

    /// Consumes a rendered [`BackBuffer3D`] and transitions its `monel_frame`
    /// lease from `Rendered` to `Acquired`, producing a move-only
    /// [`SubmittedFrame3D`].
    ///
    /// # Errors
    /// Returns [`Graphics3DError::SurfaceMismatch`] if `back_buffer` came from
    /// another swapchain or [`Graphics3DError::StaleFrameLease`] if the
    /// swapchain was resized after `back_buffer` was acquired.
    pub fn submit_frame(
        &mut self,
        mut back_buffer: BackBuffer3D,
    ) -> Result<SubmittedFrame3D, Graphics3DError> {
        let lease = back_buffer.lease;
        if lease.surface_id != self.id {
            return Err(Graphics3DError::SurfaceMismatch {
                expected: self.id,
                actual: lease.surface_id,
            });
        }
        let acquire_sync = {
            let mut tracker = self
                .tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if lease.generation != tracker.generation {
                return Err(Graphics3DError::StaleFrameLease {
                    surface_id: self.id,
                    lease_generation: lease.generation,
                    current_generation: tracker.generation,
                });
            }
            tracker.states[lease.slot_index] = SlotState::Submitted {
                frame_serial: lease.frame_serial,
            };
            tracker.alloc_sync_token()
        };

        back_buffer.consumed = true;
        let rendered: FrameLease<SharedDeviceFrameTransport, FrameRendered> =
            FrameLease::rendered(lease);
        let acquired = rendered.acquire(acquire_sync);

        Ok(SubmittedFrame3D {
            lease,
            size: back_buffer.size,
            color_format: back_buffer.color_format,
            alpha: self.config.alpha,
            color: self.config.color,
            texture: back_buffer.present_texture.clone(),
            frame: Some(acquired),
            tracker: Arc::clone(&self.tracker),
        })
    }

    /// Pushes a [`SubmittedFrame3D`]'s single-sampled `wgpu::Texture`
    /// zero-copy into `compositor` on `layer_id` via
    /// `CompositorTransaction::attach_external_rgb_frame`.
    ///
    /// On success, the newly presented frame enters the `monel_frame`
    /// `Submitted` state while the previously presented frame (if any) is
    /// transitioned to `Released` and its ring-buffer slot is returned to
    /// `Available`.
    ///
    /// # Errors
    /// Returns [`Graphics3DError::SurfaceMismatch`],
    /// [`Graphics3DError::StaleFrameLease`], or [`Graphics3DError::Compositor`]
    /// if the compositor rejects the transaction.
    pub fn present_to_compositor(
        &mut self,
        mut submitted: SubmittedFrame3D,
        compositor: &PageCompositor,
        layer_id: CompositorLayerId,
    ) -> Result<PresentReceipt3D, Graphics3DError> {
        let lease = submitted.lease;
        if lease.surface_id != self.id {
            return Err(Graphics3DError::SurfaceMismatch {
                expected: self.id,
                actual: lease.surface_id,
            });
        }
        let submission_sync = {
            let mut tracker = self
                .tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if lease.generation != tracker.generation {
                return Err(Graphics3DError::StaleFrameLease {
                    surface_id: self.id,
                    lease_generation: lease.generation,
                    current_generation: tracker.generation,
                });
            }
            tracker.alloc_sync_token()
        };

        let mut tx = CompositorTransaction::new();
        tx.attach_external_rgb_frame(
            layer_id,
            submitted.texture.clone(),
            submitted.alpha,
            submitted.color,
        );
        compositor.commit(tx)?;

        let Some(acquired) = submitted.frame.take() else {
            return Err(Graphics3DError::StaleFrameLease {
                surface_id: self.id,
                lease_generation: lease.generation,
                current_generation: self.generation(),
            });
        };
        let submitted_lease = acquired.submit(submission_sync);

        let previous = self.presented.replace(PresentedSlot {
            frame: submitted_lease,
            _texture: submitted.texture.clone(),
        });

        let released_previous = {
            let mut tracker = self
                .tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            tracker.states[lease.slot_index] = SlotState::Presented {
                frame_serial: lease.frame_serial,
            };
            previous.map(|prev| {
                let release_sync = tracker.alloc_sync_token();
                let (prev_lease, returned_sync) =
                    prev.frame.release(release_sync).into_released_parts();
                tracker.mark_available_if_current(prev_lease);
                ReleasedFrame3D {
                    lease: prev_lease,
                    release_sync: returned_sync,
                }
            })
        };

        Ok(PresentReceipt3D {
            presented_lease: lease,
            submission_sync,
            released_previous,
        })
    }

    /// Cleanly reallocates all color, MSAA, and depth/stencil attachments for
    /// the new `(width, height)` dimensions without leaving dangling texture
    /// references.
    ///
    /// Any previously presented frame is transitioned through `monel_frame`
    /// `Submitted -> Released`, and the swapchain generation counter is
    /// incremented so outstanding pre-resize [`BackBuffer3D`] or
    /// [`SubmittedFrame3D`] leases are deterministically rejected as stale.
    ///
    /// # Errors
    /// Returns [`Graphics3DError::InvalidDimensions`] when `width` or `height`
    /// is zero or exceeds `max_texture_dimension_2d`.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<u64, Graphics3DError> {
        let max_dim = self.shared_device.device.limits().max_texture_dimension_2d;
        validate_surface_dimensions(width, height, max_dim)?;

        if self.config.width == width && self.config.height == height {
            return Ok(self.generation());
        }

        let mut next_config = self.config;
        next_config.width = width;
        next_config.height = height;
        let (new_slots, new_depth_stencil) =
            allocate_swapchain_attachments(&self.shared_device.device, self.id, next_config);

        self.release_presented_frame();
        self.slots = new_slots;
        self.depth_stencil = new_depth_stencil;
        self.config = next_config;

        let new_generation = {
            let mut tracker = self
                .tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            tracker.generation = tracker.generation.wrapping_add(1).max(1);
            tracker.next_cursor = 0;
            tracker.states.fill(SlotState::Available);
            tracker.generation
        };

        debug!(
            surface_id = %self.id,
            owner_process = %self.owner_process,
            width,
            height,
            generation = new_generation,
            "resized SwapChain3D attachments"
        );
        Ok(new_generation)
    }

    fn release_presented_frame(&mut self) {
        if let Some(prev) = self.presented.take() {
            let mut tracker = self
                .tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let release_sync = tracker.alloc_sync_token();
            let (prev_lease, _) = prev.frame.release(release_sync).into_released_parts();
            tracker.mark_available_if_current(prev_lease);
        }
    }
}

impl Drop for SwapChain3D {
    fn drop(&mut self) {
        self.release_presented_frame();
    }
}

/// Compile-time typed external 3D texture handle consumed once to import a
/// `WebGL2` / `ANGLE` or shared-device surface into Monel's [`SharedDevice`]
/// without a CPU copy.
pub trait ExternalSurfaceHandle: Send {
    /// Pixel format of the external surface.
    fn color_format(&self) -> ColorFormat3D;
    /// Alpha composition convention of the external surface.
    fn alpha(&self) -> RgbAlpha;
    /// Color primaries and transfer encoding of the external surface.
    fn color(&self) -> FrameColor;
    /// Dimensions `(width, height)` in physical pixels.
    fn size(&self) -> (u32, u32);
    /// Consumes this move-only handle and imports a zero-copy sampled
    /// `wgpu::Texture` on `shared_device`.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] when the handle fails validation or the
    /// native graphics backend rejects the import.
    fn import_texture(self, shared_device: &SharedDevice)
    -> Result<wgpu::Texture, Graphics3DError>;
}

/// Cross-platform move-only handle wrapping a `wgpu::Texture` already resident
/// on Monel's [`SharedDevice`] (e.g., `WebGPU` or `ANGLE`-on-`wgpu`).
#[derive(Debug)]
pub struct SharedTextureSurfaceHandle {
    texture: wgpu::Texture,
    format: ColorFormat3D,
    size: (u32, u32),
    alpha: RgbAlpha,
    color: FrameColor,
}

impl SharedTextureSurfaceHandle {
    /// Validates and wraps an existing single-sampled 2D `wgpu::Texture`.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] when the texture has an unsupported format,
    /// invalid geometry, is multisampled, or lacks `TEXTURE_BINDING` usage.
    pub fn new(
        texture: wgpu::Texture,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<Self, Graphics3DError> {
        validate_frame_color(color)?;
        let format = ColorFormat3D::from_wgpu(texture.format())?;
        let extent = texture.size();
        if texture.dimension() != wgpu::TextureDimension::D2
            || extent.depth_or_array_layers != 1
            || texture.mip_level_count() != 1
        {
            return Err(Graphics3DError::InvalidExternalTexture(
                "external 3D texture must be a single-layer, single-mip 2D texture",
            ));
        }
        if texture.sample_count() != 1 {
            return Err(Graphics3DError::InvalidExternalTexture(
                "external 3D texture must be single-sampled (resolve MSAA before import)",
            ));
        }
        if extent.width == 0 || extent.height == 0 {
            return Err(Graphics3DError::InvalidExternalTexture(
                "external 3D texture dimensions must be non-zero",
            ));
        }
        if !texture
            .usage()
            .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        {
            return Err(Graphics3DError::InvalidExternalTexture(
                "external 3D texture must include TextureUsages::TEXTURE_BINDING",
            ));
        }
        Ok(Self {
            texture,
            format,
            size: (extent.width, extent.height),
            alpha,
            color,
        })
    }
}

impl ExternalSurfaceHandle for SharedTextureSurfaceHandle {
    fn color_format(&self) -> ColorFormat3D {
        self.format
    }

    fn alpha(&self) -> RgbAlpha {
        self.alpha
    }

    fn color(&self) -> FrameColor {
        self.color
    }

    fn size(&self) -> (u32, u32) {
        self.size
    }

    fn import_texture(
        self,
        shared_device: &SharedDevice,
    ) -> Result<wgpu::Texture, Graphics3DError> {
        let max_dim = shared_device.device.limits().max_texture_dimension_2d;
        validate_surface_dimensions(self.size.0, self.size.1, max_dim)?;
        Ok(self.texture)
    }
}

/// Move-only Linux `DMA-BUF` external 3D surface handle for `WebGL2` / `ANGLE`
/// zero-copy import onto Monel's shared Vulkan `wgpu::Device`.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct LinuxDmaBufSurfaceHandle {
    fd: std::os::fd::OwnedFd,
    width: NonZeroU32,
    height: NonZeroU32,
    format: ColorFormat3D,
    modifier: u64,
    stride: u64,
    offset: u64,
    alpha: RgbAlpha,
    color: FrameColor,
}

#[cfg(target_os = "linux")]
impl LinuxDmaBufSurfaceHandle {
    /// Wraps an owned `DMA-BUF` file descriptor and explicit DRM plane layout.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] if dimensions are zero, `stride` is smaller
    /// than one tightly packed row, or `color` is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        fd: std::os::fd::OwnedFd,
        width: u32,
        height: u32,
        format: ColorFormat3D,
        modifier: u64,
        stride: u64,
        offset: u64,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<Self, Graphics3DError> {
        validate_frame_color(color)?;
        let width_nz = NonZeroU32::new(width).ok_or(Graphics3DError::InvalidDimensions {
            width,
            height,
            max_dimension: u32::MAX,
        })?;
        let height_nz = NonZeroU32::new(height).ok_or(Graphics3DError::InvalidDimensions {
            width,
            height,
            max_dimension: u32::MAX,
        })?;
        let min_stride = u64::from(width)
            .checked_mul(u64::from(format.bytes_per_pixel()))
            .ok_or_else(|| {
                Graphics3DError::InvalidNativeHandle("DMA-BUF minimum stride overflow".to_owned())
            })?;
        if stride < min_stride {
            return Err(Graphics3DError::InvalidNativeHandle(format!(
                "DMA-BUF stride {stride} is smaller than minimum row pitch {min_stride}"
            )));
        }
        Ok(Self {
            fd,
            width: width_nz,
            height: height_nz,
            format,
            modifier,
            stride,
            offset,
            alpha,
            color,
        })
    }

    /// Consumes an [`crate::runtime::AllocatedDmaBuf`] into a move-only
    /// [`LinuxDmaBufSurfaceHandle`].
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] when the allocation's pixel format or
    /// layout cannot be imported as a Cherenkov RGB external frame.
    pub fn from_allocated(
        allocated: crate::runtime::AllocatedDmaBuf,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<Self, Graphics3DError> {
        let format = ColorFormat3D::from_pixel_format(allocated.format)?;
        Self::new(
            allocated.fd,
            allocated.width.get(),
            allocated.height.get(),
            format,
            allocated.modifier,
            allocated.stride,
            allocated.offset,
            alpha,
            color,
        )
    }

    /// Retains an independent `DMA-BUF` file descriptor from a bridge
    /// [`NativeImageDescriptor`].
    ///
    /// # Safety
    /// `descriptor` must carry a live, valid Linux `DMA-BUF` file descriptor
    /// matching its width, height, format, modifier, stride, and offset.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] if the descriptor has an invalid fd,
    /// unsupported format, or fails `dup(CLOEXEC)`.
    pub unsafe fn from_native_image_descriptor(
        descriptor: NativeImageDescriptor,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<Self, Graphics3DError> {
        use std::os::fd::{BorrowedFd, RawFd};

        let raw = RawFd::try_from(descriptor.raw_handle()).map_err(|_| {
            Graphics3DError::InvalidNativeHandle(
                "DMA-BUF handle is outside the valid RawFd range".to_owned(),
            )
        })?;
        if raw < 0 {
            return Err(Graphics3DError::InvalidNativeHandle(format!(
                "DMA-BUF handle must be non-negative, got {raw}"
            )));
        }
        let borrowed = unsafe { BorrowedFd::borrow_raw(raw) };
        let owned_fd = borrowed.try_clone_to_owned().map_err(|err| {
            Graphics3DError::InvalidNativeHandle(format!("failed to duplicate DMA-BUF fd: {err}"))
        })?;
        let format = ColorFormat3D::from_pixel_format(descriptor.format())?;
        let layout = descriptor.dma_buf_layout();
        Self::new(
            owned_fd,
            descriptor.width().get(),
            descriptor.height().get(),
            format,
            layout.modifier(),
            layout.stride(),
            layout.offset(),
            alpha,
            color,
        )
    }
}

#[cfg(target_os = "linux")]
impl ExternalSurfaceHandle for LinuxDmaBufSurfaceHandle {
    fn color_format(&self) -> ColorFormat3D {
        self.format
    }

    fn alpha(&self) -> RgbAlpha {
        self.alpha
    }

    fn color(&self) -> FrameColor {
        self.color
    }

    fn size(&self) -> (u32, u32) {
        (self.width.get(), self.height.get())
    }

    fn import_texture(
        self,
        shared_device: &SharedDevice,
    ) -> Result<wgpu::Texture, Graphics3DError> {
        use std::os::fd::AsFd;

        let max_dim = shared_device.device.limits().max_texture_dimension_2d;
        validate_surface_dimensions(self.width.get(), self.height.get(), max_dim)?;

        // SAFETY: `self.fd` is an owned Linux DMA-BUF file descriptor whose
        // dimensions, format, modifier, stride, and offset were validated in
        // `LinuxDmaBufSurfaceHandle::new`.
        unsafe {
            crate::runtime::import_linux_dma_buf_texture(
                &shared_device.device,
                self.fd.as_fd(),
                self.modifier,
                self.stride,
                self.offset,
                self.width,
                self.height,
                self.format.pixel_format(),
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                wgpu::TextureUses::RESOURCE | wgpu::TextureUses::COPY_SRC,
                "monel-webgl2-dmabuf",
            )
        }
        .map_err(|err| Graphics3DError::InvalidNativeHandle(err.to_string()))
    }
}

/// Move-only macOS `IOSurface` external 3D surface handle for `WebGL2` /
/// `ANGLE` zero-copy Metal import.
#[cfg(target_os = "macos")]
#[derive(Debug)]
pub struct MacOsIoSurfaceHandle {
    surface: objc2_core_foundation::CFRetained<objc2_io_surface::IOSurfaceRef>,
    width: NonZeroU32,
    height: NonZeroU32,
    format: ColorFormat3D,
    alpha: RgbAlpha,
    color: FrameColor,
}

#[cfg(target_os = "macos")]
// SAFETY: `IOSurfaceRef` is a thread-safe kernel-backed CoreFoundation object.
unsafe impl Send for MacOsIoSurfaceHandle {}

#[cfg(target_os = "macos")]
impl MacOsIoSurfaceHandle {
    /// Wraps a retained `IOSurfaceRef` for zero-copy Metal texture import.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] when dimensions are zero or `color` is
    /// invalid.
    pub fn new(
        surface: objc2_core_foundation::CFRetained<objc2_io_surface::IOSurfaceRef>,
        width: u32,
        height: u32,
        format: ColorFormat3D,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<Self, Graphics3DError> {
        validate_frame_color(color)?;
        let width_nz = NonZeroU32::new(width).ok_or(Graphics3DError::InvalidDimensions {
            width,
            height,
            max_dimension: u32::MAX,
        })?;
        let height_nz = NonZeroU32::new(height).ok_or(Graphics3DError::InvalidDimensions {
            width,
            height,
            max_dimension: u32::MAX,
        })?;
        Ok(Self {
            surface,
            width: width_nz,
            height: height_nz,
            format,
            alpha,
            color,
        })
    }
}

#[cfg(target_os = "macos")]
impl ExternalSurfaceHandle for MacOsIoSurfaceHandle {
    fn color_format(&self) -> ColorFormat3D {
        self.format
    }

    fn alpha(&self) -> RgbAlpha {
        self.alpha
    }

    fn color(&self) -> FrameColor {
        self.color
    }

    fn size(&self) -> (u32, u32) {
        (self.width.get(), self.height.get())
    }

    fn import_texture(
        self,
        shared_device: &SharedDevice,
    ) -> Result<wgpu::Texture, Graphics3DError> {
        let max_dim = shared_device.device.limits().max_texture_dimension_2d;
        validate_surface_dimensions(self.width.get(), self.height.get(), max_dim)?;

        // SAFETY: `self.surface` is a retained `IOSurfaceRef`; `import_macos_iosurface`
        // validates actual IOSurface width, height, and pixel format before
        // binding it to Metal.
        unsafe {
            crate::runtime::import_macos_iosurface(
                &shared_device.device,
                &self.surface,
                self.width,
                self.height,
                self.format.pixel_format(),
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                "monel-webgl2-iosurface",
            )
        }
        .map_err(|err| Graphics3DError::InvalidNativeHandle(err.to_string()))
    }
}

/// Move-only Windows `DXGI` / `D3D12` shared resource handle for `WebGL2` /
/// `ANGLE` zero-copy import.
#[cfg(target_os = "windows")]
#[derive(Debug)]
pub struct WindowsDxgiSurfaceHandle {
    handle: std::os::windows::io::OwnedHandle,
    width: NonZeroU32,
    height: NonZeroU32,
    format: ColorFormat3D,
    alpha: RgbAlpha,
    color: FrameColor,
}

#[cfg(target_os = "windows")]
impl WindowsDxgiSurfaceHandle {
    /// Wraps an owned Windows shared `ID3D12Resource` handle.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] when dimensions are zero or `color` is
    /// invalid.
    pub fn new(
        handle: std::os::windows::io::OwnedHandle,
        width: u32,
        height: u32,
        format: ColorFormat3D,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<Self, Graphics3DError> {
        validate_frame_color(color)?;
        let width_nz = NonZeroU32::new(width).ok_or(Graphics3DError::InvalidDimensions {
            width,
            height,
            max_dimension: u32::MAX,
        })?;
        let height_nz = NonZeroU32::new(height).ok_or(Graphics3DError::InvalidDimensions {
            width,
            height,
            max_dimension: u32::MAX,
        })?;
        Ok(Self {
            handle,
            width: width_nz,
            height: height_nz,
            format,
            alpha,
            color,
        })
    }
}

#[cfg(target_os = "windows")]
impl ExternalSurfaceHandle for WindowsDxgiSurfaceHandle {
    fn color_format(&self) -> ColorFormat3D {
        self.format
    }

    fn alpha(&self) -> RgbAlpha {
        self.alpha
    }

    fn color(&self) -> FrameColor {
        self.color
    }

    fn size(&self) -> (u32, u32) {
        (self.width.get(), self.height.get())
    }

    fn import_texture(
        self,
        shared_device: &SharedDevice,
    ) -> Result<wgpu::Texture, Graphics3DError> {
        use std::os::windows::io::AsHandle;

        let max_dim = shared_device.device.limits().max_texture_dimension_2d;
        validate_surface_dimensions(self.width.get(), self.height.get(), max_dim)?;

        // SAFETY: `self.handle` is an owned Windows shared resource handle;
        // `import_windows_dxgi` validates Dimension, Width, Height,
        // DepthOrArraySize == 1, Format, MipLevels == 1, and SampleDesc.Count == 1.
        unsafe {
            crate::runtime::import_windows_dxgi(
                &shared_device.device,
                self.handle.as_handle(),
                self.width,
                self.height,
                self.format.pixel_format(),
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE,
                "monel-webgl2-dx12",
            )
        }
        .map_err(|err| Graphics3DError::InvalidNativeHandle(err.to_string()))
    }
}

/// Move-only Android `AHardwareBuffer` external 3D surface handle for `WebGL2`
/// / `ANGLE` zero-copy Vulkan import.
#[cfg(target_os = "android")]
#[derive(Debug)]
pub struct AndroidHardwareBufferHandle {
    buffer: ndk::hardware_buffer::HardwareBuffer,
    width: NonZeroU32,
    height: NonZeroU32,
    format: ColorFormat3D,
    alpha: RgbAlpha,
    color: FrameColor,
}

#[cfg(target_os = "android")]
impl AndroidHardwareBufferHandle {
    /// Wraps an owned `AHardwareBuffer` for zero-copy Vulkan texture import.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] when dimensions are zero or `color` is
    /// invalid.
    pub fn new(
        buffer: ndk::hardware_buffer::HardwareBuffer,
        width: u32,
        height: u32,
        format: ColorFormat3D,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<Self, Graphics3DError> {
        validate_frame_color(color)?;
        let width_nz = NonZeroU32::new(width).ok_or(Graphics3DError::InvalidDimensions {
            width,
            height,
            max_dimension: u32::MAX,
        })?;
        let height_nz = NonZeroU32::new(height).ok_or(Graphics3DError::InvalidDimensions {
            width,
            height,
            max_dimension: u32::MAX,
        })?;
        Ok(Self {
            buffer,
            width: width_nz,
            height: height_nz,
            format,
            alpha,
            color,
        })
    }
}

#[cfg(target_os = "android")]
impl ExternalSurfaceHandle for AndroidHardwareBufferHandle {
    fn color_format(&self) -> ColorFormat3D {
        self.format
    }

    fn alpha(&self) -> RgbAlpha {
        self.alpha
    }

    fn color(&self) -> FrameColor {
        self.color
    }

    fn size(&self) -> (u32, u32) {
        (self.width.get(), self.height.get())
    }

    fn import_texture(
        self,
        shared_device: &SharedDevice,
    ) -> Result<wgpu::Texture, Graphics3DError> {
        let max_dim = shared_device.device.limits().max_texture_dimension_2d;
        validate_surface_dimensions(self.width.get(), self.height.get(), max_dim)?;

        // SAFETY: `self.buffer` is an owned Android `AHardwareBuffer`;
        // `import_android_hardware_buffer` validates dimensions, layer count,
        // format, usage, and imports via `VK_ANDROID_external_memory_android_hardware_buffer`.
        unsafe {
            crate::runtime::import_android_hardware_buffer(
                &shared_device.device,
                &self.buffer,
                self.width,
                self.height,
                self.format.pixel_format(),
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                "monel-webgl2-ahb",
            )
        }
        .map_err(|err| Graphics3DError::InvalidNativeHandle(err.to_string()))
    }
}

/// Compile-time native external surface handle selected for the target OS.
#[cfg(target_os = "linux")]
pub type PlatformExternalSurfaceHandle = LinuxDmaBufSurfaceHandle;
/// Compile-time native external surface handle selected for the target OS.
#[cfg(target_os = "macos")]
pub type PlatformExternalSurfaceHandle = MacOsIoSurfaceHandle;
/// Compile-time native external surface handle selected for the target OS.
#[cfg(target_os = "windows")]
pub type PlatformExternalSurfaceHandle = WindowsDxgiSurfaceHandle;
/// Compile-time native external surface handle selected for the target OS.
#[cfg(target_os = "android")]
pub type PlatformExternalSurfaceHandle = AndroidHardwareBufferHandle;

/// Move-only imported `WebGL2` / `ANGLE` frame holding an active `monel_frame`
/// `Acquired` lease ready for zero-copy composition into [`PageCompositor`].
pub struct ExternalSurfaceFrame {
    lease: ExternalFrameLease,
    alpha: RgbAlpha,
    color: FrameColor,
    texture: wgpu::Texture,
    frame: Option<FrameLease<WebGlExternalTransport, FrameAcquired<QueueSyncToken>>>,
}

impl fmt::Debug for ExternalSurfaceFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalSurfaceFrame")
            .field("lease", &self.lease)
            .field("alpha", &self.alpha)
            .finish_non_exhaustive()
    }
}

impl ExternalSurfaceFrame {
    /// Returns the typed lease metadata for this imported external frame.
    #[must_use]
    pub const fn lease(&self) -> ExternalFrameLease {
        self.lease
    }

    /// Returns the imported zero-copy `wgpu::Texture`.
    #[must_use]
    pub const fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Returns the frame dimensions `(width, height)` in pixels.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        self.lease.size
    }

    /// Returns the color format.
    #[must_use]
    pub const fn color_format(&self) -> ColorFormat3D {
        self.lease.format
    }
}

impl Drop for ExternalSurfaceFrame {
    fn drop(&mut self) {
        if let Some(acquired) = self.frame.take() {
            let sync = QueueSyncToken(self.lease.frame_serial);
            let _ = acquired.submit(sync).release(sync).into_released_parts();
        }
    }
}

struct PresentedExternalFrame {
    frame: FrameLease<WebGlExternalTransport, FrameSubmitted<QueueSyncToken>>,
    lease: ExternalFrameLease,
    _texture: wgpu::Texture,
}

/// Typed importer for externally rendered `WebGL2` / `ANGLE` surfaces binding
/// directly into Cherenkov's [`PageCompositor`] without CPU readback.
pub struct WebGlExternalSurface {
    id: Surface3DId,
    owner_process: WebContentProcessId,
    shared_device: SharedDevice,
    next_frame_serial: u64,
    next_sync_token: u64,
    presented: Option<PresentedExternalFrame>,
}

impl fmt::Debug for WebGlExternalSurface {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebGlExternalSurface")
            .field("id", &self.id)
            .field("owner_process", &self.owner_process)
            .field("current_size", &self.current_size())
            .finish_non_exhaustive()
    }
}

impl WebGlExternalSurface {
    /// Creates a new `WebGL2` / `ANGLE` external surface importer bound to
    /// `owner_process` on Monel's [`SharedDevice`].
    #[must_use]
    pub const fn new(
        id: Surface3DId,
        owner_process: WebContentProcessId,
        shared_device: SharedDevice,
    ) -> Self {
        Self {
            id,
            owner_process,
            shared_device,
            next_frame_serial: 1,
            next_sync_token: 1,
            presented: None,
        }
    }

    /// Returns this surface's domain identifier.
    #[must_use]
    pub const fn id(&self) -> Surface3DId {
        self.id
    }

    /// Returns the owning `WebContent` auxiliary process identifier.
    #[must_use]
    pub const fn owner_process(&self) -> WebContentProcessId {
        self.owner_process
    }

    /// Returns the dimensions of the currently presented frame, if any.
    #[must_use]
    pub fn current_size(&self) -> Option<(u32, u32)> {
        self.presented.as_ref().map(|p| p.lease.size)
    }

    /// Returns the color format of the currently presented frame, if any.
    #[must_use]
    pub fn current_format(&self) -> Option<ColorFormat3D> {
        self.presented.as_ref().map(|p| p.lease.format)
    }

    /// Returns how many external frames have been imported through this
    /// surface.
    #[must_use]
    pub const fn imported_frame_count(&self) -> u64 {
        self.next_frame_serial - 1
    }

    /// Consumes a compile-time typed [`ExternalSurfaceHandle`] (such as
    /// [`LinuxDmaBufSurfaceHandle`] or [`SharedTextureSurfaceHandle`]) and
    /// imports it as a move-only [`ExternalSurfaceFrame`] on Monel's shared
    /// `wgpu::Device`.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] when handle validation or backend import
    /// fails.
    pub fn import_handle<H: ExternalSurfaceHandle>(
        &mut self,
        handle: H,
    ) -> Result<ExternalSurfaceFrame, Graphics3DError> {
        let format = handle.color_format();
        let alpha = handle.alpha();
        let color = handle.color();
        let size = handle.size();
        validate_frame_color(color)?;

        let texture = handle.import_texture(&self.shared_device)?;
        let frame_serial = self.next_frame_serial;
        self.next_frame_serial = self.next_frame_serial.wrapping_add(1).max(1);
        let acquire_sync = self.alloc_sync_token();

        let lease = ExternalFrameLease {
            surface_id: self.id,
            frame_serial,
            size,
            format,
        };
        let rendered: FrameLease<WebGlExternalTransport, FrameRendered> =
            FrameLease::rendered(lease);
        let acquired = rendered.acquire(acquire_sync);

        Ok(ExternalSurfaceFrame {
            lease,
            alpha,
            color,
            texture,
            frame: Some(acquired),
        })
    }

    /// Convenience helper importing a `wgpu::Texture` already resident on the
    /// shared device.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] if the texture fails validation.
    pub fn import_wgpu_texture(
        &mut self,
        texture: wgpu::Texture,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<ExternalSurfaceFrame, Graphics3DError> {
        let handle = SharedTextureSurfaceHandle::new(texture, alpha, color)?;
        self.import_handle(handle)
    }

    /// Convenience helper importing a Linux `DMA-BUF` described by a
    /// [`NativeImageDescriptor`] directly onto the shared Vulkan device.
    ///
    /// # Safety
    /// `descriptor` must describe a live, valid Linux `DMA-BUF` allocation
    /// created on a compatible GPU adapter.
    ///
    /// # Errors
    /// Returns [`Graphics3DError`] if the descriptor is invalid or Vulkan
    /// rejects the `DMA-BUF` import.
    #[cfg(target_os = "linux")]
    pub unsafe fn import_native_descriptor(
        &mut self,
        descriptor: NativeImageDescriptor,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<ExternalSurfaceFrame, Graphics3DError> {
        let handle = unsafe {
            LinuxDmaBufSurfaceHandle::from_native_image_descriptor(descriptor, alpha, color)?
        };
        self.import_handle(handle)
    }

    /// Binds an imported [`ExternalSurfaceFrame`] zero-copy to `layer_id` in
    /// `compositor` via `CompositorTransaction::attach_external_rgb_frame`.
    ///
    /// # Errors
    /// Returns [`Graphics3DError::SurfaceMismatch`] if `frame` belongs to a
    /// different surface or [`Graphics3DError::Compositor`] if the compositor
    /// rejects the transaction.
    pub fn present_to_compositor(
        &mut self,
        mut frame: ExternalSurfaceFrame,
        compositor: &PageCompositor,
        layer_id: CompositorLayerId,
    ) -> Result<ExternalPresentReceipt, Graphics3DError> {
        let lease = frame.lease;
        if lease.surface_id != self.id {
            return Err(Graphics3DError::SurfaceMismatch {
                expected: self.id,
                actual: lease.surface_id,
            });
        }
        let submission_sync = self.alloc_sync_token();

        let mut tx = CompositorTransaction::new();
        tx.attach_external_rgb_frame(layer_id, frame.texture.clone(), frame.alpha, frame.color);
        compositor.commit(tx)?;

        let Some(acquired) = frame.frame.take() else {
            return Err(Graphics3DError::InvalidExternalTexture(
                "external surface frame lease was already consumed",
            ));
        };
        let submitted = acquired.submit(submission_sync);
        let previous = self.presented.replace(PresentedExternalFrame {
            frame: submitted,
            lease,
            _texture: frame.texture.clone(),
        });
        let released_previous = previous.map(|prev| {
            let release_sync = self.alloc_sync_token();
            let (prev_lease, _) = prev.frame.release(release_sync).into_released_parts();
            prev_lease
        });

        Ok(ExternalPresentReceipt {
            presented_lease: lease,
            submission_sync,
            released_previous,
        })
    }

    /// Explicitly releases the currently presented external frame lease.
    pub fn release_current(&mut self) -> Option<ExternalFrameLease> {
        let prev = self.presented.take()?;
        let release_sync = self.alloc_sync_token();
        let (lease, _) = prev.frame.release(release_sync).into_released_parts();
        Some(lease)
    }

    fn alloc_sync_token(&mut self) -> QueueSyncToken {
        let token = QueueSyncToken(self.next_sync_token);
        self.next_sync_token = self.next_sync_token.wrapping_add(1).max(1);
        token
    }
}

impl Drop for WebGlExternalSurface {
    fn drop(&mut self) {
        let _ = self.release_current();
    }
}

/// Summary returned by [`Graphics3DSurfaceRegistry::revoke_process`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Revoke3DProcessReport {
    /// Crashed or torn-down `WebContent` process identifier.
    pub process: WebContentProcessId,
    /// Number of [`SwapChain3D`] instances dropped cleanly.
    pub dropped_swapchains: usize,
    /// Number of [`WebGlExternalSurface`] instances dropped cleanly.
    pub dropped_webgl_surfaces: usize,
    /// Corresponding `PageCompositor::revoke_process` report when a compositor
    /// was supplied.
    pub compositor_report: Option<RevokeProcessReport>,
}

/// Process-scoped registry of all live [`SwapChain3D`] and
/// [`WebGlExternalSurface`] instances on a [`SharedDevice`].
///
/// Enforces unique [`Surface3DId`] ownership and allows atomic process-crash
/// teardown via [`Self::revoke_process`], dropping every 3D swapchain and
/// external surface belonging to a crashed `WebContentProcessId` without
/// disturbing surviving processes or tearing down the GPU device.
pub struct Graphics3DSurfaceRegistry {
    shared_device: SharedDevice,
    swapchains: HashMap<Surface3DId, SwapChain3D>,
    webgl_surfaces: HashMap<Surface3DId, WebGlExternalSurface>,
}

impl fmt::Debug for Graphics3DSurfaceRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graphics3DSurfaceRegistry")
            .field("swapchain_count", &self.swapchains.len())
            .field("webgl_surface_count", &self.webgl_surfaces.len())
            .finish_non_exhaustive()
    }
}

impl Graphics3DSurfaceRegistry {
    /// Creates an empty 3D surface registry backed by `shared_device`.
    #[must_use]
    pub fn new(shared_device: SharedDevice) -> Self {
        Self {
            shared_device,
            swapchains: HashMap::new(),
            webgl_surfaces: HashMap::new(),
        }
    }

    /// Allocates and registers a new [`SwapChain3D`] owned by `owner_process`.
    ///
    /// # Errors
    /// Returns [`Graphics3DError::SurfaceAlreadyExists`] when `id` is already
    /// registered or any [`SwapChain3D::new`] validation error.
    pub fn create_swapchain(
        &mut self,
        id: Surface3DId,
        owner_process: WebContentProcessId,
        config: Surface3DConfig,
    ) -> Result<&mut SwapChain3D, Graphics3DError> {
        if self.contains(id) {
            return Err(Graphics3DError::SurfaceAlreadyExists(id));
        }
        let swapchain = SwapChain3D::new(id, owner_process, self.shared_device.clone(), config)?;
        match self.swapchains.entry(id) {
            Entry::Vacant(slot) => Ok(slot.insert(swapchain)),
            Entry::Occupied(_) => Err(Graphics3DError::SurfaceAlreadyExists(id)),
        }
    }

    /// Registers an already-created [`SwapChain3D`].
    ///
    /// # Errors
    /// Returns [`Graphics3DError::SurfaceAlreadyExists`] when its identifier
    /// is already tracked by this registry.
    pub fn register_swapchain(&mut self, swapchain: SwapChain3D) -> Result<(), Graphics3DError> {
        let id = swapchain.id();
        if self.contains(id) {
            return Err(Graphics3DError::SurfaceAlreadyExists(id));
        }
        self.swapchains.insert(id, swapchain);
        Ok(())
    }

    /// Creates and registers a new [`WebGlExternalSurface`] owned by
    /// `owner_process`.
    ///
    /// # Errors
    /// Returns [`Graphics3DError::SurfaceAlreadyExists`] when `id` is already
    /// registered.
    pub fn create_webgl_surface(
        &mut self,
        id: Surface3DId,
        owner_process: WebContentProcessId,
    ) -> Result<&mut WebGlExternalSurface, Graphics3DError> {
        if self.contains(id) {
            return Err(Graphics3DError::SurfaceAlreadyExists(id));
        }
        let surface = WebGlExternalSurface::new(id, owner_process, self.shared_device.clone());
        match self.webgl_surfaces.entry(id) {
            Entry::Vacant(slot) => Ok(slot.insert(surface)),
            Entry::Occupied(_) => Err(Graphics3DError::SurfaceAlreadyExists(id)),
        }
    }

    /// Registers an already-created [`WebGlExternalSurface`].
    ///
    /// # Errors
    /// Returns [`Graphics3DError::SurfaceAlreadyExists`] when its identifier
    /// is already tracked by this registry.
    pub fn register_webgl_surface(
        &mut self,
        surface: WebGlExternalSurface,
    ) -> Result<(), Graphics3DError> {
        let id = surface.id();
        if self.contains(id) {
            return Err(Graphics3DError::SurfaceAlreadyExists(id));
        }
        self.webgl_surfaces.insert(id, surface);
        Ok(())
    }

    /// Returns `true` if either a `SwapChain3D` or a `WebGlExternalSurface` is
    /// registered under `id`.
    #[must_use]
    pub fn contains(&self, id: Surface3DId) -> bool {
        self.swapchains.contains_key(&id) || self.webgl_surfaces.contains_key(&id)
    }

    /// Looks up a registered [`SwapChain3D`].
    #[must_use]
    pub fn swapchain(&self, id: Surface3DId) -> Option<&SwapChain3D> {
        self.swapchains.get(&id)
    }

    /// Mutably looks up a registered [`SwapChain3D`].
    #[must_use]
    pub fn swapchain_mut(&mut self, id: Surface3DId) -> Option<&mut SwapChain3D> {
        self.swapchains.get_mut(&id)
    }

    /// Looks up a registered [`WebGlExternalSurface`].
    #[must_use]
    pub fn webgl_surface(&self, id: Surface3DId) -> Option<&WebGlExternalSurface> {
        self.webgl_surfaces.get(&id)
    }

    /// Mutably looks up a registered [`WebGlExternalSurface`].
    #[must_use]
    pub fn webgl_surface_mut(&mut self, id: Surface3DId) -> Option<&mut WebGlExternalSurface> {
        self.webgl_surfaces.get_mut(&id)
    }

    /// Removes and drops a single surface by identifier, returning `true` if
    /// it existed.
    pub fn remove_surface(&mut self, id: Surface3DId) -> bool {
        self.swapchains.remove(&id).is_some() || self.webgl_surfaces.remove(&id).is_some()
    }

    /// Returns the total number of live 3D surfaces across all processes.
    #[must_use]
    pub fn live_surface_count(&self) -> usize {
        self.swapchains.len() + self.webgl_surfaces.len()
    }

    /// Returns the number of live 3D surfaces owned by `owner_process`.
    #[must_use]
    pub fn process_surface_count(&self, owner_process: WebContentProcessId) -> usize {
        let sc = self
            .swapchains
            .values()
            .filter(|s| s.owner_process() == owner_process)
            .count();
        let webgl = self
            .webgl_surfaces
            .values()
            .filter(|s| s.owner_process() == owner_process)
            .count();
        sc + webgl
    }

    /// Drops every [`SwapChain3D`] and [`WebGlExternalSurface`] owned by
    /// `owner_process` (completing every active `monel_frame` release) first,
    /// then optionally revokes that process's layers from `compositor`.
    ///
    /// Local GPU swapchains and external surfaces are always dropped before
    /// forwarding to `compositor` so a disconnected compositor can never leak
    /// crashed-process GPU resources locally.
    ///
    /// # Errors
    /// Returns [`Graphics3DError::Compositor`] if `compositor` is provided and
    /// has already shut down (after local resources have already been dropped).
    pub fn revoke_process(
        &mut self,
        owner_process: WebContentProcessId,
        compositor: Option<&PageCompositor>,
    ) -> Result<Revoke3DProcessReport, Graphics3DError> {
        let swapchain_ids: Vec<Surface3DId> = self
            .swapchains
            .iter()
            .filter_map(|(&id, sc)| (sc.owner_process() == owner_process).then_some(id))
            .collect();
        for id in &swapchain_ids {
            drop(self.swapchains.remove(id));
        }

        let webgl_ids: Vec<Surface3DId> = self
            .webgl_surfaces
            .iter()
            .filter_map(|(&id, surface)| (surface.owner_process() == owner_process).then_some(id))
            .collect();
        for id in &webgl_ids {
            drop(self.webgl_surfaces.remove(id));
        }

        let compositor_report = match compositor {
            Some(comp) => Some(comp.revoke_process(owner_process)?),
            None => None,
        };

        let report = Revoke3DProcessReport {
            process: owner_process,
            dropped_swapchains: swapchain_ids.len(),
            dropped_webgl_surfaces: webgl_ids.len(),
            compositor_report,
        };
        debug!(
            %owner_process,
            dropped_swapchains = report.dropped_swapchains,
            dropped_webgl_surfaces = report.dropped_webgl_surfaces,
            "revoked crashed WebContent process 3D surfaces"
        );
        Ok(report)
    }
}

fn allocate_swapchain_attachments(
    device: &wgpu::Device,
    id: Surface3DId,
    config: Surface3DConfig,
) -> (Vec<SwapChainSlot>, Option<DepthStencilBuffer>) {
    let extent = wgpu::Extent3d {
        width: config.width,
        height: config.height,
        depth_or_array_layers: 1,
    };
    let color_format = config.color_format.wgpu_format();
    let buffer_count =
        usize::try_from(config.buffer_count).expect("validated swapchain buffer count fits usize");
    let mut slots = Vec::with_capacity(buffer_count);

    for index in 0..buffer_count {
        let present_label = format!("monel-3d-{id}-color-{index}");
        let present_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&present_label),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let present_view = present_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let (msaa_texture, msaa_view) = if config.sample_count > 1 {
            let msaa_label = format!("monel-3d-{id}-msaa-{index}");
            let msaa = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&msaa_label),
                size: extent,
                mip_level_count: 1,
                sample_count: config.sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: color_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = msaa.create_view(&wgpu::TextureViewDescriptor::default());
            (Some(msaa), Some(view))
        } else {
            (None, None)
        };

        slots.push(SwapChainSlot {
            present_texture,
            present_view,
            _msaa_texture: msaa_texture,
            msaa_view,
        });
    }

    let depth_stencil = config.depth_stencil.map(|ds_format| {
        let ds_label = format!("monel-3d-{id}-depth");
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&ds_label),
            size: extent,
            mip_level_count: 1,
            sample_count: config.sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: ds_format.wgpu_format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        DepthStencilBuffer {
            _texture: texture,
            view,
        }
    });

    (slots, depth_stencil)
}

const fn validate_surface_dimensions(
    width: u32,
    height: u32,
    max_dimension: u32,
) -> Result<(), Graphics3DError> {
    if width == 0 || height == 0 || width > max_dimension || height > max_dimension {
        return Err(Graphics3DError::InvalidDimensions {
            width,
            height,
            max_dimension,
        });
    }
    Ok(())
}

fn validate_frame_color(color: FrameColor) -> Result<(), Graphics3DError> {
    if !color.reference_white.is_finite() || color.reference_white <= 0.0 {
        return Err(Graphics3DError::InvalidFrameColor(
            "reference_white must be finite and positive",
        ));
    }
    if color.transfer == Transfer::Hlg && (!color.hlg_peak.is_finite() || color.hlg_peak <= 0.0) {
        return Err(Graphics3DError::InvalidFrameColor(
            "hlg_peak must be finite and positive for HLG transfer",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn graphics_3d_types_are_send() {
        assert_send::<SwapChain3D>();
        assert_send::<BackBuffer3D>();
        assert_send::<SubmittedFrame3D>();
        assert_send::<WebGlExternalSurface>();
        assert_send::<ExternalSurfaceFrame>();
        assert_send::<Graphics3DSurfaceRegistry>();
        assert_send::<SharedTextureSurfaceHandle>();
        assert_send::<PlatformExternalSurfaceHandle>();
    }

    #[test]
    fn surface_id_rejects_zero() {
        assert!(Surface3DId::from_u64(0).is_none());
        assert_eq!(Surface3DId::from_u64(99).map(Surface3DId::get), Some(99));
    }

    #[test]
    fn surface_config_validation_rejects_invalid_parameters() {
        let limit = 8192;
        assert!(matches!(
            Surface3DConfig::sdr_rgba8(0, 64).validate(limit),
            Err(Graphics3DError::InvalidDimensions {
                width: 0,
                height: 64,
                max_dimension: 8192
            })
        ));
        assert!(matches!(
            Surface3DConfig::sdr_rgba8(64, 0).validate(limit),
            Err(Graphics3DError::InvalidDimensions {
                width: 64,
                height: 0,
                max_dimension: 8192
            })
        ));
        assert!(matches!(
            Surface3DConfig::sdr_rgba8(8193, 64).validate(limit),
            Err(Graphics3DError::InvalidDimensions {
                width: 8193,
                height: 64,
                max_dimension: 8192
            })
        ));
        assert!(matches!(
            Surface3DConfig::sdr_rgba8(64, 64)
                .with_sample_count(2)
                .validate(limit),
            Err(Graphics3DError::UnsupportedSampleCount(2))
        ));
        assert!(matches!(
            Surface3DConfig::sdr_rgba8(64, 64)
                .with_buffer_count(1)
                .validate(limit),
            Err(Graphics3DError::UnsupportedBufferCount(1))
        ));
        assert!(matches!(
            Surface3DConfig::sdr_rgba8(64, 64)
                .with_buffer_count(4)
                .validate(limit),
            Err(Graphics3DError::UnsupportedBufferCount(4))
        ));
        assert!(
            Surface3DConfig::hdr_rgba16f(256, 256)
                .with_msaa_4x()
                .with_buffer_count(3)
                .validate(limit)
                .is_ok()
        );
    }

    #[test]
    fn frame_color_presets_match_expected_primaries_and_transfers() {
        assert_eq!(FrameColor3D::SRGB.primaries, Primaries::Bt709);
        assert_eq!(FrameColor3D::SRGB.transfer, Transfer::Srgb);
        assert_eq!(FrameColor3D::DISPLAY_P3.primaries, Primaries::DisplayP3);
        assert_eq!(FrameColor3D::DISPLAY_P3.transfer, Transfer::Srgb);
        assert_eq!(
            FrameColor3D::LINEAR_DISPLAY_P3.primaries,
            Primaries::DisplayP3
        );
        assert_eq!(FrameColor3D::LINEAR_DISPLAY_P3.transfer, Transfer::Linear);
    }
}
