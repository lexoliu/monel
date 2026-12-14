//! Retained page compositor built on Cherenkov's persistent `Surface<Gpu>`
//! and `Layer` tree.
//!
//! Unlike per-`ImageBuffer` immediate drawing (`SceneBridge`), `PageCompositor`
//! maintains a retained layer hierarchy across frames so transform, scroll,
//! opacity, clip, filter, backdrop-filter, and zero-copy external video-plane
//! updates execute incrementally through Cherenkov's damage tracker without
//! rebuilding sibling vector `Picture`s.
//!
//! Because Cherenkov's `Engine<Gpu>`, `Surface<Gpu>`, `Layer`, `Filter`,
//! `BackdropGroup`, and `Font` handles are `!Send`, `PageCompositor` pins the
//! engine and surface to a dedicated `monel-page-compositor` OS thread and
//! exposes a `Send + Sync` handle that shuts down and joins cleanly on drop.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::num::NonZeroU64;
use std::sync::{Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cherenkov::kurbo::{Affine, Rect, RoundedRect, Vec2};
use cherenkov::{
    BackdropGroup, BackdropSpec, BlendMode, BlendSpace, Engine, EngineError, Filter, Font, FontId,
    FontSource, FrameRate, FrameSink, FrameStats, FrameTime, GpuProducer, Layer, Next, Picture,
    Readback, RenderError, ResourceError, Surface, SurfaceError, WorkingColor,
};
use cherenkov_gpu::interop::{
    ExternalFrame, FrameColor, InvalidFrame, OutputAlpha, OutputColor, Presenter, RgbAlpha,
    SharedDevice, TextureOutput, TextureTarget, shader_delivery,
};
use cherenkov_gpu::{Gpu, GpuConfig, REQUIRED_BACKEND};
use filtrate::OperatingSpace;
use filtrate::filters::GaussianBlur;
use thiserror::Error;
use tracing::{debug, warn};

const DEFAULT_FILTER_READY_TIMEOUT: Duration = Duration::from_secs(30);

/// Domain-scoped identifier for a retained compositor layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompositorLayerId(NonZeroU64);

impl CompositorLayerId {
    /// Wraps a non-zero raw layer identifier.
    pub const fn new(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Creates an identifier from a raw `u64`, returning `None` for zero.
    pub const fn from_u64(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(id) => Some(Self(id)),
            None => None,
        }
    }

    /// Returns the raw non-zero numeric identifier.
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for CompositorLayerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "layer:{}", self.0)
    }
}

/// Domain-scoped identifier for an isolated `WebContent` auxiliary process.
///
/// Every retained layer belongs to exactly one `WebContentProcessId` so a
/// process crash can revoke all layers and frame producers owned by that
/// process in a single atomic transaction without disturbing other processes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WebContentProcessId(NonZeroU64);

impl WebContentProcessId {
    /// Wraps a non-zero raw process identifier.
    pub const fn new(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Creates an identifier from a raw `u64`, returning `None` for zero.
    pub const fn from_u64(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(id) => Some(Self(id)),
            None => None,
        }
    }

    /// Returns the raw non-zero numeric identifier.
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for WebContentProcessId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "webcontent:{}", self.0)
    }
}

/// Configuration for a retained `PageCompositor` surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompositorConfig {
    /// Initial surface width in physical pixels.
    pub width: u32,
    /// Initial surface height in physical pixels.
    pub height: u32,
    /// Storage and default blending space of the surface (`SrgbEncoded` for
    /// SDR CSS parity, `Linear` for HDR / wide-gamut composition).
    pub blend_space: BlendSpace,
    /// Default presentation output color encoding.
    pub output_color: OutputColor,
    /// Default presentation alpha convention.
    pub output_alpha: OutputAlpha,
    /// Default display HDR headroom (`1.0` for SDR, `> 1.0` up to `10000.0`
    /// for extended-range HDR).
    pub headroom: f32,
    /// Clear color of the root surface.
    pub clear_color: WorkingColor,
    /// Maximum time to wait for asynchronous `filtrate` filter or shader setup
    /// before failing fast.
    pub filter_ready_timeout: Duration,
}

impl CompositorConfig {
    /// Creates an SDR sRGB-encoded surface configuration.
    pub const fn sdr(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            blend_space: BlendSpace::SrgbEncoded,
            output_color: OutputColor::Srgb,
            output_alpha: OutputAlpha::Premultiplied,
            headroom: 1.0,
            clear_color: WorkingColor::TRANSPARENT,
            filter_ready_timeout: DEFAULT_FILTER_READY_TIMEOUT,
        }
    }

    /// Creates an HDR linear-light `Rgba16Float` (Display P3) surface
    /// configuration preserving extended-range values above `1.0`.
    pub const fn hdr_linear_f16(width: u32, height: u32, headroom: f32) -> Self {
        Self {
            width,
            height,
            blend_space: BlendSpace::Linear,
            output_color: OutputColor::LinearDisplayP3,
            output_alpha: OutputAlpha::Premultiplied,
            headroom,
            clear_color: WorkingColor::TRANSPARENT,
            filter_ready_timeout: DEFAULT_FILTER_READY_TIMEOUT,
        }
    }

    /// Creates an HDR 10-bit BT.2100 PQ (`Rgb10a2Unorm`) surface configuration.
    pub const fn hdr_pq_10bit(width: u32, height: u32, headroom: f32) -> Self {
        Self {
            width,
            height,
            blend_space: BlendSpace::Linear,
            output_color: OutputColor::Bt2100Pq,
            output_alpha: OutputAlpha::Opaque,
            headroom,
            clear_color: WorkingColor::TRANSPARENT,
            filter_ready_timeout: DEFAULT_FILTER_READY_TIMEOUT,
        }
    }

    /// Creates a wide-gamut SDR Display P3 surface configuration.
    pub const fn wide_gamut_p3(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            blend_space: BlendSpace::Linear,
            output_color: OutputColor::DisplayP3,
            output_alpha: OutputAlpha::Premultiplied,
            headroom: 1.0,
            clear_color: WorkingColor::TRANSPARENT,
            filter_ready_timeout: DEFAULT_FILTER_READY_TIMEOUT,
        }
    }

    /// Overrides the surface clear color.
    #[must_use]
    pub const fn with_clear_color(mut self, color: WorkingColor) -> Self {
        self.clear_color = color;
        self
    }

    /// Overrides the surface blending and storage space.
    #[must_use]
    pub const fn with_blend_space(mut self, blend_space: BlendSpace) -> Self {
        self.blend_space = blend_space;
        self
    }

    /// Overrides the default presentation output color encoding.
    #[must_use]
    pub const fn with_output_color(mut self, output_color: OutputColor) -> Self {
        self.output_color = output_color;
        self
    }

    /// Overrides the default presentation alpha convention.
    #[must_use]
    pub const fn with_output_alpha(mut self, output_alpha: OutputAlpha) -> Self {
        self.output_alpha = output_alpha;
        self
    }

    /// Overrides the default presentation HDR headroom.
    #[must_use]
    pub const fn with_headroom(mut self, headroom: f32) -> Self {
        self.headroom = headroom;
        self
    }

    /// Overrides the timeout used when waiting for asynchronous filter setup.
    #[must_use]
    pub const fn with_filter_ready_timeout(mut self, timeout: Duration) -> Self {
        self.filter_ready_timeout = timeout;
        self
    }

    fn validate(&self) -> Result<(), CompositorError> {
        validate_dimensions(self.width, self.height)?;
        validate_headroom(self.headroom)?;
        validate_working_color(self.clear_color)?;
        if self.filter_ready_timeout.is_zero() {
            return Err(CompositorError::InvalidParameter(
                "filter_ready_timeout must be non-zero",
            ));
        }
        Ok(())
    }
}

/// Errors produced by `PageCompositor` initialization, transactions, or
/// rendering.
#[derive(Debug, Error)]
pub enum CompositorError {
    /// Surface width or height was zero.
    #[error("invalid compositor surface dimensions: {width}x{height}")]
    InvalidDimensions {
        /// Requested width in pixels.
        width: u32,
        /// Requested height in pixels.
        height: u32,
    },
    /// A numeric or structural parameter violated its domain invariants.
    #[error("invalid compositor parameter: {0}")]
    InvalidParameter(&'static str),
    /// A transaction attempted to create a layer ID that already exists.
    #[error("compositor layer {0} already exists")]
    LayerAlreadyExists(CompositorLayerId),
    /// A transaction referenced a layer ID that does not exist.
    #[error("unknown compositor layer {0}")]
    UnknownLayer(CompositorLayerId),
    /// A `set_children_order` call listed the same child more than once.
    #[error("duplicate child {child} in children list for parent {parent:?}")]
    DuplicateChildInOrder {
        /// Target parent layer (`None` for root).
        parent: Option<CompositorLayerId>,
        /// Repeated child layer ID.
        child: CompositorLayerId,
    },
    /// A layer reparenting operation would introduce a cycle in the layer tree.
    #[error("cycle detected attaching child {child} under parent {parent}")]
    CycleDetected {
        /// Candidate parent layer ID.
        parent: CompositorLayerId,
        /// Candidate child layer ID.
        child: CompositorLayerId,
    },
    /// An external RGB or YUV frame failed Cherenkov validation.
    #[error("invalid external video or image frame: {0}")]
    InvalidExternalFrame(#[from] InvalidFrame),
    /// A presentation target texture did not meet `Presenter` requirements.
    #[error("invalid presentation target texture: {0}")]
    InvalidPresentationTarget(&'static str),
    /// No compatible GPU adapter was available.
    #[error("no compatible GPU adapter available: {0}")]
    AdapterUnavailable(String),
    /// Opening the shared GPU device failed.
    #[error("failed to create shared GPU device: {0}")]
    DeviceCreation(String),
    /// Cherenkov engine initialization or shader delivery failed.
    #[error("cherenkov engine error: {0}")]
    Engine(#[from] EngineError),
    /// Cherenkov surface creation or resize failed.
    #[error("cherenkov surface error: {0}")]
    Surface(#[from] SurfaceError),
    /// Cherenkov rendering or readback failed.
    #[error("cherenkov render error: {0}")]
    Render(#[from] RenderError),
    /// Cherenkov resource registration failed.
    #[error("cherenkov resource error: {0}")]
    Resource(#[from] ResourceError),
    /// A `TextureTarget` did not yield its initial engine texture handle.
    #[error("texture target did not deliver an engine surface texture")]
    MissingSurfaceTexture,
    /// Asynchronous filter or shader setup exceeded the configured timeout.
    #[error("timed out waiting for asynchronous filter or shader setup")]
    FilterSetupTimeout,
    /// Spawning the dedicated compositor worker thread failed.
    #[error("failed to spawn compositor worker thread: {0}")]
    WorkerThreadSpawn(#[from] std::io::Error),
    /// The compositor worker thread has already shut down.
    #[error("compositor worker thread disconnected")]
    WorkerDisconnected,
}

/// Summary returned by [`PageCompositor::revoke_process`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RevokeProcessReport {
    /// Process whose layers were revoked.
    pub process: WebContentProcessId,
    /// Number of retained layers removed.
    pub removed_layers: usize,
    /// Number of external frame producers retired.
    pub retired_frame_producers: usize,
}

/// Result of [`PageCompositor::render_frame`].
#[derive(Clone, Debug)]
pub struct RenderedFrame {
    /// Engine-owned working `Rgba16Float` surface texture on the shared device.
    pub texture: wgpu::Texture,
    /// Cherenkov per-frame rendering and damage statistics.
    pub stats: FrameStats,
    /// Storage space of `texture` (`Linear` or `SrgbEncoded`).
    pub storage_space: BlendSpace,
    /// Surface dimensions in pixels.
    pub size: (u32, u32),
}

#[derive(Debug)]
enum LayerClip {
    None,
    Rect(Rect),
    RoundedRect(RoundedRect),
}

#[derive(Debug)]
enum TransactionOp {
    CreateLayer {
        id: CompositorLayerId,
        owner_process: WebContentProcessId,
        parent_id: Option<CompositorLayerId>,
    },
    RemoveLayer {
        id: CompositorLayerId,
    },
    SetChildrenOrder {
        parent: Option<CompositorLayerId>,
        children: Vec<CompositorLayerId>,
    },
    SetTransform {
        id: CompositorLayerId,
        transform: Affine,
    },
    SetScrollOffset {
        id: CompositorLayerId,
        offset: Vec2,
    },
    SetOpacity {
        id: CompositorLayerId,
        opacity: f32,
    },
    SetBlendMode {
        id: CompositorLayerId,
        blend: BlendMode,
    },
    SetClip {
        id: CompositorLayerId,
        clip: LayerClip,
    },
    SetPicture {
        id: CompositorLayerId,
        picture: Picture,
    },
    ClearContent {
        id: CompositorLayerId,
    },
    SetBlurFilter {
        id: CompositorLayerId,
        sigma: Option<f32>,
    },
    SetBackdropBlur {
        id: CompositorLayerId,
        sigma: Option<f32>,
    },
    AttachExternalRgbFrame {
        id: CompositorLayerId,
        texture: wgpu::Texture,
        alpha: RgbAlpha,
        color: FrameColor,
    },
    AttachExternalYuvFrame {
        id: CompositorLayerId,
        y_tex: wgpu::Texture,
        uv_tex: wgpu::Texture,
        color: FrameColor,
        source_rate: Option<FrameRate>,
    },
    SetClearColor {
        color: WorkingColor,
    },
}

enum ValidatedOp {
    CreateLayer {
        id: CompositorLayerId,
        owner_process: WebContentProcessId,
        parent_id: Option<CompositorLayerId>,
    },
    RemoveLayer {
        id: CompositorLayerId,
    },
    SetChildrenOrder {
        parent: Option<CompositorLayerId>,
        children: Vec<CompositorLayerId>,
    },
    SetTransform {
        id: CompositorLayerId,
        transform: Affine,
    },
    SetScrollOffset {
        id: CompositorLayerId,
        offset: Vec2,
    },
    SetOpacity {
        id: CompositorLayerId,
        opacity: f32,
    },
    SetBlendMode {
        id: CompositorLayerId,
        blend: BlendMode,
    },
    SetClip {
        id: CompositorLayerId,
        clip: LayerClip,
    },
    SetPicture {
        id: CompositorLayerId,
        picture: Picture,
    },
    ClearContent {
        id: CompositorLayerId,
    },
    SetBlurFilter {
        id: CompositorLayerId,
        sigma: Option<f32>,
    },
    SetBackdropBlur {
        id: CompositorLayerId,
        sigma: Option<f32>,
    },
    AttachExternalFrame {
        id: CompositorLayerId,
        frame: ExternalFrame,
        size: (u32, u32),
        source_rate: Option<FrameRate>,
    },
    SetClearColor {
        color: WorkingColor,
    },
}

/// Atomic batch of retained layer-tree mutations committed in a single
/// Cherenkov `Surface::update` transaction.
#[derive(Default, Debug)]
pub struct CompositorTransaction {
    ops: Vec<TransactionOp>,
}

impl CompositorTransaction {
    /// Creates an empty transaction.
    pub const fn new() -> Self {
        Self { ops: Vec::new() }
    }

    /// Returns `true` when no operations have been queued.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Returns the number of queued operations.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Creates a retained layer owned by `owner_process` and attaches it as
    /// the last child of `parent_id` (`None` attaches under the surface root).
    pub fn create_layer(
        &mut self,
        id: CompositorLayerId,
        owner_process: WebContentProcessId,
        parent_id: Option<CompositorLayerId>,
    ) -> &mut Self {
        self.ops.push(TransactionOp::CreateLayer {
            id,
            owner_process,
            parent_id,
        });
        self
    }

    /// Removes a retained layer, detaching it from its parent and detaching
    /// any direct children.
    pub fn remove_layer(&mut self, id: CompositorLayerId) -> &mut Self {
        self.ops.push(TransactionOp::RemoveLayer { id });
        self
    }

    /// Sets the exact ordered child list of `parent` (`None` for root).
    ///
    /// Existing children omitted from `children` are detached. Layers in
    /// `children` that were attached elsewhere are reparented cleanly.
    pub fn set_children_order(
        &mut self,
        parent: Option<CompositorLayerId>,
        children: Vec<CompositorLayerId>,
    ) -> &mut Self {
        self.ops
            .push(TransactionOp::SetChildrenOrder { parent, children });
        self
    }

    /// Sets the local-to-parent affine transform of `id`.
    pub fn set_transform(&mut self, id: CompositorLayerId, transform: Affine) -> &mut Self {
        self.ops.push(TransactionOp::SetTransform { id, transform });
        self
    }

    /// Sets the scroll offset of `id` without rebuilding its content.
    pub fn set_scroll_offset(&mut self, id: CompositorLayerId, offset: Vec2) -> &mut Self {
        self.ops.push(TransactionOp::SetScrollOffset { id, offset });
        self
    }

    /// Sets the opacity of `id` in `0.0..=1.0`.
    pub fn set_opacity(&mut self, id: CompositorLayerId, opacity: f32) -> &mut Self {
        self.ops.push(TransactionOp::SetOpacity { id, opacity });
        self
    }

    /// Sets the blend mode `id` uses to composite onto its parent.
    pub fn set_blend_mode(&mut self, id: CompositorLayerId, blend: BlendMode) -> &mut Self {
        self.ops.push(TransactionOp::SetBlendMode { id, blend });
        self
    }

    /// Sets or clears an axis-aligned rectangular clip on `id`.
    pub fn set_clip_rect(&mut self, id: CompositorLayerId, clip: Option<Rect>) -> &mut Self {
        self.ops.push(TransactionOp::SetClip {
            id,
            clip: clip.map_or(LayerClip::None, LayerClip::Rect),
        });
        self
    }

    /// Sets or clears an analytic rounded-rectangle clip on `id`.
    pub fn set_clip_rounded_rect(
        &mut self,
        id: CompositorLayerId,
        clip: Option<RoundedRect>,
    ) -> &mut Self {
        self.ops.push(TransactionOp::SetClip {
            id,
            clip: clip.map_or(LayerClip::None, LayerClip::RoundedRect),
        });
        self
    }

    /// Replaces `id`'s content with a retained vector `Picture`.
    pub fn set_picture(&mut self, id: CompositorLayerId, picture: Picture) -> &mut Self {
        self.ops.push(TransactionOp::SetPicture { id, picture });
        self
    }

    /// Clears `id`'s content and retires any attached external frame producer.
    pub fn clear_content(&mut self, id: CompositorLayerId) -> &mut Self {
        self.ops.push(TransactionOp::ClearContent { id });
        self
    }

    /// Sets or clears a `filtrate::filters::GaussianBlur` layer filter on `id`.
    pub fn set_blur_filter(&mut self, id: CompositorLayerId, sigma: Option<f32>) -> &mut Self {
        self.ops.push(TransactionOp::SetBlurFilter { id, sigma });
        self
    }

    /// Sets or clears a backdrop blur (`Surface::backdrop_group` +
    /// `LayerEdit::backdrop`) on `id`.
    pub fn set_backdrop_blur(&mut self, id: CompositorLayerId, sigma: Option<f32>) -> &mut Self {
        self.ops.push(TransactionOp::SetBackdropBlur { id, sigma });
        self
    }

    /// Attaches a zero-copy external RGB(A) texture frame to `id` via
    /// `Engine::frame_producer` + `FrameSink::submit`.
    pub fn attach_external_rgb_frame(
        &mut self,
        id: CompositorLayerId,
        texture: wgpu::Texture,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> &mut Self {
        self.ops.push(TransactionOp::AttachExternalRgbFrame {
            id,
            texture,
            alpha,
            color,
        });
        self
    }

    /// Attaches a zero-copy biplanar 4:2:0 YUV (`NV12` or `P010`) video frame
    /// to `id` via `Engine::frame_producer` + `FrameSink::submit`.
    pub fn attach_external_yuv_frame(
        &mut self,
        id: CompositorLayerId,
        y_tex: wgpu::Texture,
        uv_tex: wgpu::Texture,
        color: FrameColor,
        source_rate: Option<FrameRate>,
    ) -> &mut Self {
        self.ops.push(TransactionOp::AttachExternalYuvFrame {
            id,
            y_tex,
            uv_tex,
            color,
            source_rate,
        });
        self
    }

    /// Updates the surface root clear color.
    pub fn set_clear_color(&mut self, color: WorkingColor) -> &mut Self {
        self.ops.push(TransactionOp::SetClearColor { color });
        self
    }
}

struct FrameProducerBinding {
    producer: GpuProducer<Gpu>,
    sink: FrameSink<Gpu>,
    bound_size: (u32, u32),
}

struct LayerEntry {
    owner_process: WebContentProcessId,
    parent: Option<CompositorLayerId>,
    children: Vec<CompositorLayerId>,
    layer: Layer,
    blur_filter: Option<Filter>,
    backdrop_group: Option<BackdropGroup>,
    frame_producer: Option<FrameProducerBinding>,
}

struct CompositorWorker {
    shared_device: SharedDevice,
    engine: Engine<Gpu>,
    surface: Surface<Gpu>,
    presenter: Presenter,
    texture_rx: mpsc::Receiver<wgpu::Texture>,
    current_texture: wgpu::Texture,
    wake_rx: mpsc::Receiver<()>,
    size: (u32, u32),
    blend_space: BlendSpace,
    output_color: OutputColor,
    output_alpha: OutputAlpha,
    headroom: f32,
    filter_ready_timeout: Duration,
    root_children: Vec<CompositorLayerId>,
    layers: HashMap<CompositorLayerId, LayerEntry>,
    fonts: HashMap<u64, Font>,
    retired_filters: Vec<Filter>,
    retired_backdrops: Vec<BackdropGroup>,
    retired_producers: Vec<FrameProducerBinding>,
}

impl CompositorWorker {
    fn new(config: CompositorConfig, shared_device: SharedDevice) -> Result<Self, CompositorError> {
        let engine = Engine::<Gpu>::new(GpuConfig {
            device: Some(shared_device.clone()),
            ..GpuConfig::default()
        })?;

        let delivery = shader_delivery(
            shared_device.adapter.get_info().backend,
            &shared_device.device,
        )?;
        let presenter = Presenter::new(&shared_device.device, delivery);

        let (target, texture_rx) = TextureTarget::new((config.width, config.height));
        let (wake_tx, wake_rx) = mpsc::channel();
        let surface = engine.surface(target, move || {
            let _ = wake_tx.send(());
        })?;
        surface.storage_space(config.blend_space);
        surface.clear_color(config.clear_color);

        let current_texture = texture_rx
            .try_recv()
            .map_err(|_| CompositorError::MissingSurfaceTexture)?;

        Ok(Self {
            shared_device,
            engine,
            surface,
            presenter,
            texture_rx,
            current_texture,
            wake_rx,
            size: (config.width, config.height),
            blend_space: config.blend_space,
            output_color: config.output_color,
            output_alpha: config.output_alpha,
            headroom: config.headroom,
            filter_ready_timeout: config.filter_ready_timeout,
            root_children: Vec::new(),
            layers: HashMap::new(),
            fonts: HashMap::new(),
            retired_filters: Vec::new(),
            retired_backdrops: Vec::new(),
            retired_producers: Vec::new(),
        })
    }

    fn shutdown(self) {
        let Self {
            engine,
            surface,
            layers,
            fonts,
            retired_filters,
            retired_backdrops,
            retired_producers,
            presenter,
            texture_rx,
            current_texture,
            wake_rx,
            shared_device,
            ..
        } = self;

        // Drop all surface- and engine-bound handles before joining engine
        // teardown so Cherenkov releases every GPU resource cleanly.
        drop(retired_producers);
        drop(retired_backdrops);
        drop(retired_filters);
        drop(layers);
        drop(fonts);
        drop(surface);
        drop(texture_rx);
        drop(wake_rx);
        drop(current_texture);
        drop(presenter);
        engine.shutdown_and_join();
        drop(engine);
        drop(shared_device);
    }

    fn drain_texture_updates(&mut self) {
        while let Ok(texture) = self.texture_rx.try_recv() {
            self.current_texture = texture;
        }
    }

    fn clear_retired_resources(&mut self) {
        self.retired_backdrops.clear();
        self.retired_filters.clear();
        self.retired_producers.clear();
    }

    fn register_font(
        &mut self,
        font_id: u64,
        source: FontSource,
    ) -> Result<FontId, CompositorError> {
        let font = self.engine.font(source)?;
        let cherenkov_id = font.id();
        self.fonts.insert(font_id, font);
        Ok(cherenkov_id)
    }

    fn unregister_font(&mut self, font_id: u64) -> bool {
        self.fonts.remove(&font_id).is_some()
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), CompositorError> {
        validate_dimensions(width, height)?;
        if self.size == (width, height) {
            return Ok(());
        }
        self.surface.resize((width, height))?;
        self.size = (width, height);
        self.drain_texture_updates();
        Ok(())
    }

    fn set_color_config(
        &mut self,
        blend_space: BlendSpace,
        output_color: OutputColor,
        output_alpha: OutputAlpha,
        headroom: f32,
    ) -> Result<(), CompositorError> {
        validate_headroom(headroom)?;
        if self.blend_space != blend_space {
            self.surface.storage_space(blend_space);
            self.blend_space = blend_space;
        }
        self.output_color = output_color;
        self.output_alpha = output_alpha;
        self.headroom = headroom;
        Ok(())
    }

    fn commit(&mut self, transaction: CompositorTransaction) -> Result<(), CompositorError> {
        if transaction.ops.is_empty() {
            return Ok(());
        }
        let validated = self.validate_transaction(transaction.ops)?;
        self.apply_validated_ops(validated);
        Ok(())
    }

    fn validate_transaction(
        &self,
        ops: Vec<TransactionOp>,
    ) -> Result<Vec<ValidatedOp>, CompositorError> {
        let mut topology = ShadowTopology::from_worker(self);
        let mut validated = Vec::with_capacity(ops.len());
        for op in ops {
            validated.push(topology.validate_op(op)?);
        }
        Ok(validated)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single atomic Surface::update transaction keeps all retained mutations consistent"
    )]
    fn apply_validated_ops(&mut self, ops: Vec<ValidatedOp>) {
        // Apply root clear color changes before opening the layer transaction
        // so clear_color and layer updates drain in the same frame.
        let mut remaining = Vec::with_capacity(ops.len());
        for op in ops {
            if let ValidatedOp::SetClearColor { color } = op {
                self.surface.clear_color(color);
            } else {
                remaining.push(op);
            }
        }
        if remaining.is_empty() {
            return;
        }

        let engine = &self.engine;
        let surface = &self.surface;
        let blend_space = self.blend_space;
        let root_children = &mut self.root_children;
        let layers = &mut self.layers;
        let retired_filters = &mut self.retired_filters;
        let retired_backdrops = &mut self.retired_backdrops;
        let retired_producers = &mut self.retired_producers;

        surface.update(|tx| {
            for op in remaining {
                match op {
                    ValidatedOp::CreateLayer {
                        id,
                        owner_process,
                        parent_id,
                    } => {
                        let layer = surface.layer();
                        if let Some(parent) = parent_id {
                            if let Some(parent_entry) = layers.get_mut(&parent) {
                                tx[&parent_entry.layer].push(&layer);
                                parent_entry.children.push(id);
                            }
                        } else {
                            tx[surface.root()].push(&layer);
                            root_children.push(id);
                        }
                        layers.insert(
                            id,
                            LayerEntry {
                                owner_process,
                                parent: parent_id,
                                children: Vec::new(),
                                layer,
                                blur_filter: None,
                                backdrop_group: None,
                                frame_producer: None,
                            },
                        );
                    }
                    ValidatedOp::RemoveLayer { id } => {
                        if let Some(mut removed) = layers.remove(&id) {
                            match removed.parent {
                                Some(parent_id) => {
                                    if let Some(parent_entry) = layers.get_mut(&parent_id) {
                                        tx[&parent_entry.layer].remove(&removed.layer);
                                        parent_entry.children.retain(|&c| c != id);
                                    }
                                }
                                None => {
                                    if root_children.contains(&id) {
                                        tx[surface.root()].remove(&removed.layer);
                                        root_children.retain(|&c| c != id);
                                    }
                                }
                            }
                            for child_id in removed.children.drain(..) {
                                if let Some(child_entry) = layers.get_mut(&child_id) {
                                    tx[&removed.layer].remove(&child_entry.layer);
                                    child_entry.parent = None;
                                }
                            }
                            tx[&removed.layer]
                                .clear_backdrop()
                                .clear_filter()
                                .clear_clip()
                                .clear_content();
                            if let Some(filter) = removed.blur_filter.take() {
                                retired_filters.push(filter);
                            }
                            if let Some(group) = removed.backdrop_group.take() {
                                retired_backdrops.push(group);
                            }
                            if let Some(binding) = removed.frame_producer.take() {
                                retired_producers.push(binding);
                            }
                        }
                    }
                    ValidatedOp::SetChildrenOrder { parent, children } => {
                        let desired_set: HashSet<CompositorLayerId> =
                            children.iter().copied().collect();
                        let previous_children = match parent {
                            Some(parent_id) => layers
                                .get(&parent_id)
                                .map_or_default(|entry| entry.children.clone()),
                            None => root_children.clone(),
                        };

                        for &old_child in &previous_children {
                            if !desired_set.contains(&old_child)
                                && let Some(child_entry) = layers.get(&old_child)
                            {
                                match parent {
                                    Some(parent_id) => {
                                        if let Some(parent_entry) = layers.get(&parent_id) {
                                            tx[&parent_entry.layer].remove(&child_entry.layer);
                                        }
                                    }
                                    None => {
                                        tx[surface.root()].remove(&child_entry.layer);
                                    }
                                }
                            }
                        }
                        for old_child in previous_children {
                            if !desired_set.contains(&old_child)
                                && let Some(child_entry) = layers.get_mut(&old_child)
                            {
                                child_entry.parent = None;
                            }
                        }

                        for &child_id in &children {
                            let old_parent = layers.get(&child_id).and_then(|e| e.parent);
                            if old_parent != parent {
                                match old_parent {
                                    Some(old_parent_id) => {
                                        if let Some(old_parent_entry) =
                                            layers.get_mut(&old_parent_id)
                                        {
                                            old_parent_entry.children.retain(|&c| c != child_id);
                                        }
                                    }
                                    None => {
                                        root_children.retain(|&c| c != child_id);
                                    }
                                }
                            }
                        }

                        for (index, &child_id) in children.iter().enumerate() {
                            if let Some(child_entry) = layers.get(&child_id) {
                                match parent {
                                    Some(parent_id) => {
                                        if let Some(parent_entry) = layers.get(&parent_id) {
                                            tx[&parent_entry.layer]
                                                .insert(index, &child_entry.layer);
                                        }
                                    }
                                    None => {
                                        tx[surface.root()].insert(index, &child_entry.layer);
                                    }
                                }
                            }
                        }

                        for &child_id in &children {
                            if let Some(child_entry) = layers.get_mut(&child_id) {
                                child_entry.parent = parent;
                            }
                        }

                        match parent {
                            Some(parent_id) => {
                                if let Some(parent_entry) = layers.get_mut(&parent_id) {
                                    parent_entry.children = children;
                                }
                            }
                            None => {
                                *root_children = children;
                            }
                        }
                    }
                    ValidatedOp::SetTransform { id, transform } => {
                        if let Some(entry) = layers.get(&id) {
                            tx[&entry.layer].transform(transform);
                        }
                    }
                    ValidatedOp::SetScrollOffset { id, offset } => {
                        if let Some(entry) = layers.get(&id) {
                            tx[&entry.layer].scroll_offset(offset);
                        }
                    }
                    ValidatedOp::SetOpacity { id, opacity } => {
                        if let Some(entry) = layers.get(&id) {
                            tx[&entry.layer].opacity(opacity);
                        }
                    }
                    ValidatedOp::SetBlendMode { id, blend } => {
                        if let Some(entry) = layers.get(&id) {
                            tx[&entry.layer].blend(blend);
                        }
                    }
                    ValidatedOp::SetClip { id, clip } => {
                        if let Some(entry) = layers.get(&id) {
                            match clip {
                                LayerClip::None => {
                                    tx[&entry.layer].clear_clip();
                                }
                                LayerClip::Rect(rect) => {
                                    tx[&entry.layer].clip(rect);
                                }
                                LayerClip::RoundedRect(rounded) => {
                                    tx[&entry.layer].clip(rounded);
                                }
                            }
                        }
                    }
                    ValidatedOp::SetPicture { id, picture } => {
                        if let Some(entry) = layers.get_mut(&id) {
                            if let Some(binding) = entry.frame_producer.take() {
                                retired_producers.push(binding);
                            }
                            tx[&entry.layer].content(picture);
                        }
                    }
                    ValidatedOp::ClearContent { id } => {
                        if let Some(entry) = layers.get_mut(&id) {
                            if let Some(binding) = entry.frame_producer.take() {
                                retired_producers.push(binding);
                            }
                            tx[&entry.layer].clear_content();
                        }
                    }
                    ValidatedOp::SetBlurFilter { id, sigma } => {
                        if let Some(entry) = layers.get_mut(&id) {
                            if let Some(old_filter) = entry.blur_filter.take() {
                                retired_filters.push(old_filter);
                            }
                            match sigma {
                                Some(value) if value > 0.0 => {
                                    let blur = gaussian_blur_for_space(value, blend_space);
                                    let filter = engine.filter(blur);
                                    tx[&entry.layer].filter(filter.id());
                                    entry.blur_filter = Some(filter);
                                }
                                _ => {
                                    tx[&entry.layer].clear_filter();
                                }
                            }
                        }
                    }
                    ValidatedOp::SetBackdropBlur { id, sigma } => {
                        if let Some(entry) = layers.get_mut(&id) {
                            if let Some(old_group) = entry.backdrop_group.take() {
                                retired_backdrops.push(old_group);
                            }
                            match sigma {
                                Some(value) => {
                                    let spec = BackdropSpec::FULL.blend_space(blend_space);
                                    let group = if value > 0.0 {
                                        let blur = gaussian_blur_for_space(value, blend_space);
                                        surface.backdrop_group(blur, spec)
                                    } else {
                                        surface.backdrop_group_unfiltered(spec)
                                    };
                                    tx[&entry.layer].backdrop(group.sample());
                                    entry.backdrop_group = Some(group);
                                }
                                None => {
                                    tx[&entry.layer].clear_backdrop();
                                }
                            }
                        }
                    }
                    ValidatedOp::AttachExternalFrame {
                        id,
                        frame,
                        size,
                        source_rate,
                    } => {
                        if let Some(entry) = layers.get_mut(&id) {
                            if let Some(binding) = entry.frame_producer.as_mut() {
                                binding.sink.set_source_rate(source_rate);
                                binding.sink.submit(frame);
                                if binding.bound_size != size {
                                    tx[&entry.layer].content(binding.producer.at(size));
                                    binding.bound_size = size;
                                }
                            } else {
                                let (producer, sink) = engine.frame_producer();
                                sink.set_source_rate(source_rate);
                                sink.submit(frame);
                                tx[&entry.layer].content(producer.at(size));
                                entry.frame_producer = Some(FrameProducerBinding {
                                    producer,
                                    sink,
                                    bound_size: size,
                                });
                            }
                        }
                    }
                    ValidatedOp::SetClearColor { .. } => {}
                }
            }
        });
    }

    fn revoke_process(&mut self, owner_process: WebContentProcessId) -> RevokeProcessReport {
        let doomed: HashSet<CompositorLayerId> = self
            .layers
            .iter()
            .filter_map(|(&id, entry)| (entry.owner_process == owner_process).then_some(id))
            .collect();

        if doomed.is_empty() {
            return RevokeProcessReport {
                process: owner_process,
                removed_layers: 0,
                retired_frame_producers: 0,
            };
        }

        let mut removed_entries = Vec::with_capacity(doomed.len());
        for id in &doomed {
            if let Some(entry) = self.layers.remove(id) {
                removed_entries.push((*id, entry));
            }
        }

        let mut retired_frame_producers = 0usize;
        let surface = &self.surface;
        let root_children = &mut self.root_children;
        let layers = &mut self.layers;
        let retired_filters = &mut self.retired_filters;
        let retired_backdrops = &mut self.retired_backdrops;
        let retired_producers = &mut self.retired_producers;

        surface.update(|tx| {
            for (id, mut entry) in removed_entries {
                match entry.parent {
                    Some(parent_id) => {
                        if let Some(parent_entry) = layers.get_mut(&parent_id) {
                            tx[&parent_entry.layer].remove(&entry.layer);
                            parent_entry.children.retain(|&c| c != id);
                        }
                    }
                    None => {
                        if root_children.contains(&id) {
                            tx[surface.root()].remove(&entry.layer);
                            root_children.retain(|&c| c != id);
                        }
                    }
                }

                // Detach any surviving cross-process child layers so they are
                // not left dangling under a revoked layer.
                for child_id in entry.children.drain(..) {
                    if let Some(child_entry) = layers.get_mut(&child_id) {
                        tx[&entry.layer].remove(&child_entry.layer);
                        child_entry.parent = None;
                    }
                }

                tx[&entry.layer]
                    .clear_backdrop()
                    .clear_filter()
                    .clear_clip()
                    .clear_content();

                if let Some(filter) = entry.blur_filter.take() {
                    retired_filters.push(filter);
                }
                if let Some(group) = entry.backdrop_group.take() {
                    retired_backdrops.push(group);
                }
                if let Some(binding) = entry.frame_producer.take() {
                    retired_producers.push(binding);
                    retired_frame_producers += 1;
                }
            }
        });

        let report = RevokeProcessReport {
            process: owner_process,
            removed_layers: doomed.len(),
            retired_frame_producers,
        };
        debug!(
            %owner_process,
            removed_layers = report.removed_layers,
            retired_frame_producers = report.retired_frame_producers,
            "revoked crashed WebContent process layers from PageCompositor"
        );
        report
    }

    fn render_until_ready(&mut self) -> Result<FrameStats, CompositorError> {
        while self.wake_rx.try_recv().is_ok() {}
        let deadline = Instant::now() + self.filter_ready_timeout;
        let mut next = self.engine.render(FrameTime::now())?;
        let mut stats = self.engine.stats();

        while stats.filters_pending > 0 || stats.shaders_pending > 0 {
            if matches!(next, Next::Idle) {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return Err(CompositorError::FilterSetupTimeout);
                };
                self.wake_rx
                    .recv_timeout(remaining)
                    .map_err(|_| CompositorError::FilterSetupTimeout)?;
            } else if Instant::now() >= deadline {
                return Err(CompositorError::FilterSetupTimeout);
            }
            while self.wake_rx.try_recv().is_ok() {}
            next = self.engine.render(FrameTime::now())?;
            stats = self.engine.stats();
        }

        self.drain_texture_updates();
        self.clear_retired_resources();
        Ok(stats)
    }

    fn render_frame(&mut self) -> Result<RenderedFrame, CompositorError> {
        let stats = self.render_until_ready()?;
        Ok(RenderedFrame {
            texture: self.current_texture.clone(),
            stats,
            storage_space: self.blend_space,
            size: self.size,
        })
    }

    fn present_to_texture(
        &mut self,
        target: &wgpu::Texture,
        output_color: Option<OutputColor>,
        output_alpha: Option<OutputAlpha>,
        headroom: Option<f32>,
    ) -> Result<FrameStats, CompositorError> {
        let color = output_color.unwrap_or(self.output_color);
        let alpha = output_alpha.unwrap_or(self.output_alpha);
        let headroom = headroom.unwrap_or(self.headroom);
        validate_headroom(headroom)?;
        validate_presentation_target(target, color)?;

        let stats = self.render_until_ready()?;
        let source_view = self
            .current_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.presenter.texture_in(
            &self.shared_device.device,
            &self.shared_device.queue,
            (&source_view, self.blend_space),
            TextureOutput {
                texture: target,
                color,
                alpha,
                headroom,
            },
        );
        Ok(stats)
    }

    fn readback_working_pixels(&mut self) -> Result<Readback, CompositorError> {
        let _ = self.render_until_ready()?;
        Ok(self.surface.readback()?)
    }
}

enum WorkerCommand {
    RegisterFont {
        font_id: u64,
        source: FontSource,
        reply: mpsc::Sender<Result<FontId, CompositorError>>,
    },
    UnregisterFont {
        font_id: u64,
        reply: mpsc::Sender<bool>,
    },
    Commit {
        transaction: CompositorTransaction,
        reply: mpsc::Sender<Result<(), CompositorError>>,
    },
    RevokeProcess {
        owner_process: WebContentProcessId,
        reply: mpsc::Sender<RevokeProcessReport>,
    },
    Resize {
        width: u32,
        height: u32,
        reply: mpsc::Sender<Result<(), CompositorError>>,
    },
    SetColorConfig {
        blend_space: BlendSpace,
        output_color: OutputColor,
        output_alpha: OutputAlpha,
        headroom: f32,
        reply: mpsc::Sender<Result<(), CompositorError>>,
    },
    RenderFrame {
        reply: mpsc::Sender<Result<RenderedFrame, CompositorError>>,
    },
    PresentToTexture {
        target: wgpu::Texture,
        output_color: Option<OutputColor>,
        output_alpha: Option<OutputAlpha>,
        headroom: Option<f32>,
        reply: mpsc::Sender<Result<FrameStats, CompositorError>>,
    },
    ReadbackWorkingPixels {
        reply: mpsc::Sender<Result<Readback, CompositorError>>,
    },
    LiveLayerCount {
        reply: mpsc::Sender<usize>,
    },
    ProcessLayerCount {
        owner_process: WebContentProcessId,
        reply: mpsc::Sender<usize>,
    },
    Shutdown {
        reply: mpsc::Sender<()>,
    },
}

/// Thread-safe handle to a retained Cherenkov page compositor.
///
/// The underlying `!Send` `Engine<Gpu>` and `Surface<Gpu>` live on a dedicated
/// worker thread (`monel-page-compositor`) sharing a single `SharedDevice`.
/// Dropping `PageCompositor` sends a shutdown request, tears down the surface
/// and engine via `Engine::shutdown_and_join`, and joins the worker thread.
pub struct PageCompositor {
    shared_device: SharedDevice,
    tx: Mutex<Option<mpsc::Sender<WorkerCommand>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl fmt::Debug for PageCompositor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PageCompositor")
            .field("adapter", &self.shared_device.adapter.get_info().name)
            .finish_non_exhaustive()
    }
}

impl PageCompositor {
    /// Creates a `SharedDevice` configured for Cherenkov, Filtrate, and
    /// `WaterKit` media GPU sharing.
    ///
    /// On Linux and Android Vulkan adapters this uses
    /// `cherenkov_gpu::interop::open_vulkan_device` so dynamic-rendering local
    /// read, rasterization-order attachment access, external memory, and
    /// `YCbCr` extensions are enabled at `vkCreateDevice`.
    ///
    /// # Errors
    /// Returns [`CompositorError::AdapterUnavailable`] if no required hardware
    /// adapter exists or [`CompositorError::DeviceCreation`] if device creation
    /// fails.
    pub fn create_shared_device() -> Result<SharedDevice, CompositorError> {
        let backends = REQUIRED_BACKEND.map_or(wgpu::Backends::PRIMARY, |req| req.backends);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|err| CompositorError::AdapterUnavailable(err.to_string()))?;

        let adapter_features = adapter.features();
        let mut required_features = wgpu::Features::PASSTHROUGH_SHADERS;
        for candidate in [
            wgpu::Features::SHADER_F16,
            wgpu::Features::BGRA8UNORM_STORAGE,
            wgpu::Features::FLOAT32_FILTERABLE,
            wgpu::Features::FLOAT32_BLENDABLE,
        ] {
            if adapter_features.contains(candidate) {
                required_features |= candidate;
            }
        }
        required_features |= shaderloom::required_features(adapter_features);

        let descriptor = wgpu::DeviceDescriptor {
            label: Some("monel-compositor-shared-device"),
            required_features,
            required_limits: adapter.limits(),
            memory_hints: cherenkov_gpu::interop::memory_hints(adapter.get_info().backend),
            ..Default::default()
        };

        #[cfg(all(unix, not(target_vendor = "apple"), not(target_arch = "wasm32")))]
        let (device, queue) = if adapter.get_info().backend == wgpu::Backend::Vulkan {
            cherenkov_gpu::interop::open_vulkan_device(&adapter, &descriptor)
                .map_err(|err| CompositorError::DeviceCreation(err.to_string()))?
        } else {
            pollster::block_on(adapter.request_device(&descriptor))
                .map_err(|err| CompositorError::DeviceCreation(err.to_string()))?
        };

        #[cfg(not(all(unix, not(target_vendor = "apple"), not(target_arch = "wasm32"))))]
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .map_err(|err| CompositorError::DeviceCreation(err.to_string()))?;

        Ok(SharedDevice {
            instance,
            adapter,
            device,
            queue,
        })
    }

    /// Spawns a retained `PageCompositor` using an existing `SharedDevice`.
    ///
    /// # Errors
    /// Returns [`CompositorError`] if `config` is invalid, the worker thread
    /// cannot be spawned, or Cherenkov engine/surface initialization fails.
    pub fn new(
        config: CompositorConfig,
        shared_device: SharedDevice,
    ) -> Result<Self, CompositorError> {
        config.validate()?;
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (init_tx, init_rx) = mpsc::channel();
        let worker_device = shared_device.clone();

        let handle = thread::Builder::new()
            .name("monel-page-compositor".to_owned())
            .spawn(move || match CompositorWorker::new(config, worker_device) {
                Ok(worker) => {
                    let _ = init_tx.send(Ok(()));
                    run_worker_loop(worker, &cmd_rx);
                }
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                }
            })?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                shared_device,
                tx: Mutex::new(Some(cmd_tx)),
                worker: Mutex::new(Some(handle)),
            }),
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(CompositorError::WorkerDisconnected)
            }
        }
    }

    /// Spawns a retained `PageCompositor` after opening a default
    /// `SharedDevice`.
    ///
    /// # Errors
    /// Returns [`CompositorError`] if device creation or compositor startup
    /// fails.
    pub fn with_default_device(config: CompositorConfig) -> Result<Self, CompositorError> {
        let shared_device = Self::create_shared_device()?;
        Self::new(config, shared_device)
    }

    /// Returns the `SharedDevice` backing this compositor.
    pub const fn shared_device(&self) -> &SharedDevice {
        &self.shared_device
    }

    /// Returns the shared `wgpu::Device`.
    pub const fn device(&self) -> &wgpu::Device {
        &self.shared_device.device
    }

    /// Returns the shared `wgpu::Queue`.
    pub const fn queue(&self) -> &wgpu::Queue {
        &self.shared_device.queue
    }

    /// Registers a font on the compositor's Cherenkov engine and returns the
    /// Cherenkov `FontId` usable in `Picture` glyph runs.
    ///
    /// # Errors
    /// Returns [`CompositorError::Resource`] if the font data is invalid or
    /// [`CompositorError::WorkerDisconnected`] if the compositor has shut down.
    pub fn register_font(
        &self,
        font_id: u64,
        source: FontSource,
    ) -> Result<FontId, CompositorError> {
        self.call(|reply| WorkerCommand::RegisterFont {
            font_id,
            source,
            reply,
        })?
    }

    /// Unregisters a previously registered font.
    ///
    /// # Errors
    /// Returns [`CompositorError::WorkerDisconnected`] if the compositor has
    /// shut down.
    pub fn unregister_font(&self, font_id: u64) -> Result<bool, CompositorError> {
        self.call(|reply| WorkerCommand::UnregisterFont { font_id, reply })
    }

    /// Atomically validates and applies `transaction` to the retained layer
    /// tree in a single `Surface::update`.
    ///
    /// If any operation fails validation, no layer tree mutations are applied.
    ///
    /// # Errors
    /// Returns [`CompositorError`] when validation fails or the worker has
    /// disconnected.
    pub fn commit(&self, transaction: CompositorTransaction) -> Result<(), CompositorError> {
        self.call(|reply| WorkerCommand::Commit { transaction, reply })?
    }

    /// Atomically removes all layers and frame producers owned by a crashed
    /// `WebContentProcessId` in a single `Surface::update` transaction without
    /// disturbing other processes or tearing down the GPU device.
    ///
    /// # Errors
    /// Returns [`CompositorError::WorkerDisconnected`] if the compositor has
    /// shut down.
    pub fn revoke_process(
        &self,
        owner_process: WebContentProcessId,
    ) -> Result<RevokeProcessReport, CompositorError> {
        self.call(|reply| WorkerCommand::RevokeProcess {
            owner_process,
            reply,
        })
    }

    /// Resizes the retained `Surface<Gpu>` in place.
    ///
    /// # Errors
    /// Returns [`CompositorError::InvalidDimensions`],
    /// [`CompositorError::Surface`], or [`CompositorError::WorkerDisconnected`].
    pub fn resize(&self, width: u32, height: u32) -> Result<(), CompositorError> {
        self.call(|reply| WorkerCommand::Resize {
            width,
            height,
            reply,
        })?
    }

    /// Updates the surface storage space and default HDR/SDR presentation
    /// parameters.
    ///
    /// # Errors
    /// Returns [`CompositorError::InvalidParameter`] if `headroom` is invalid
    /// or [`CompositorError::WorkerDisconnected`] if the compositor has shut
    /// down.
    pub fn set_color_config(
        &self,
        blend_space: BlendSpace,
        output_color: OutputColor,
        output_alpha: OutputAlpha,
        headroom: f32,
    ) -> Result<(), CompositorError> {
        self.call(|reply| WorkerCommand::SetColorConfig {
            blend_space,
            output_color,
            output_alpha,
            headroom,
            reply,
        })?
    }

    /// Renders all pending retained layer updates and returns the retained
    /// working-space `Rgba16Float` `wgpu::Texture` along with `FrameStats`.
    ///
    /// # Errors
    /// Returns [`CompositorError::Render`],
    /// [`CompositorError::FilterSetupTimeout`], or
    /// [`CompositorError::WorkerDisconnected`].
    pub fn render_frame(&self) -> Result<RenderedFrame, CompositorError> {
        self.call(|reply| WorkerCommand::RenderFrame { reply })?
    }

    /// Renders pending updates and presents the surface into `target` via
    /// Cherenkov's `Presenter::texture_in`.
    ///
    /// Any `None` override inherits the compositor's configured default.
    ///
    /// # Errors
    /// Returns [`CompositorError::InvalidPresentationTarget`],
    /// [`CompositorError::InvalidParameter`], [`CompositorError::Render`], or
    /// [`CompositorError::WorkerDisconnected`].
    pub fn present_to_texture(
        &self,
        target: &wgpu::Texture,
        output_color: Option<OutputColor>,
        output_alpha: Option<OutputAlpha>,
        headroom: Option<f32>,
    ) -> Result<FrameStats, CompositorError> {
        self.call(|reply| WorkerCommand::PresentToTexture {
            target: target.clone(),
            output_color,
            output_alpha,
            headroom,
            reply,
        })?
    }

    /// Renders pending updates and reads back the surface's premultiplied
    /// working pixels (`Readback`).
    ///
    /// # Errors
    /// Returns [`CompositorError::Render`] or
    /// [`CompositorError::WorkerDisconnected`].
    pub fn readback_working_pixels(&self) -> Result<Readback, CompositorError> {
        self.call(|reply| WorkerCommand::ReadbackWorkingPixels { reply })?
    }

    /// Returns the total number of live layers currently tracked by the
    /// compositor.
    ///
    /// # Errors
    /// Returns [`CompositorError::WorkerDisconnected`] if the compositor has
    /// shut down.
    pub fn live_layer_count(&self) -> Result<usize, CompositorError> {
        self.call(|reply| WorkerCommand::LiveLayerCount { reply })
    }

    /// Returns the number of live layers owned by `owner_process`.
    ///
    /// # Errors
    /// Returns [`CompositorError::WorkerDisconnected`] if the compositor has
    /// shut down.
    pub fn process_layer_count(
        &self,
        owner_process: WebContentProcessId,
    ) -> Result<usize, CompositorError> {
        self.call(|reply| WorkerCommand::ProcessLayerCount {
            owner_process,
            reply,
        })
    }

    /// Explicitly shuts down the compositor engine and joins the worker
    /// thread.
    ///
    /// # Errors
    /// Returns [`CompositorError::WorkerDisconnected`] if the worker thread
    /// panicked or exited unexpectedly.
    pub fn shutdown(self) -> Result<(), CompositorError> {
        self.shutdown_inner()
    }

    fn call<T>(
        &self,
        build: impl FnOnce(mpsc::Sender<T>) -> WorkerCommand,
    ) -> Result<T, CompositorError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        let command = build(reply_tx);
        {
            let guard = self
                .tx
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(sender) = guard.as_ref() else {
                return Err(CompositorError::WorkerDisconnected);
            };
            sender
                .send(command)
                .map_err(|_| CompositorError::WorkerDisconnected)?;
        }
        reply_rx
            .recv()
            .map_err(|_| CompositorError::WorkerDisconnected)
    }

    fn shutdown_inner(&self) -> Result<(), CompositorError> {
        let sender = self
            .tx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(sender) = sender {
            let (reply_tx, reply_rx) = mpsc::channel();
            if sender
                .send(WorkerCommand::Shutdown { reply: reply_tx })
                .is_ok()
            {
                let _ = reply_rx.recv();
            }
        }
        let handle = self
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(handle) = handle
            && handle.join().is_err()
        {
            return Err(CompositorError::WorkerDisconnected);
        }
        Ok(())
    }
}

impl Drop for PageCompositor {
    fn drop(&mut self) {
        if let Err(err) = self.shutdown_inner() {
            warn!(error = %err, "PageCompositor worker shutdown reported an error during drop");
        }
    }
}

fn run_worker_loop(mut worker: CompositorWorker, rx: &mpsc::Receiver<WorkerCommand>) {
    while let Ok(command) = rx.recv() {
        match command {
            WorkerCommand::RegisterFont {
                font_id,
                source,
                reply,
            } => {
                let _ = reply.send(worker.register_font(font_id, source));
            }
            WorkerCommand::UnregisterFont { font_id, reply } => {
                let _ = reply.send(worker.unregister_font(font_id));
            }
            WorkerCommand::Commit { transaction, reply } => {
                let _ = reply.send(worker.commit(transaction));
            }
            WorkerCommand::RevokeProcess {
                owner_process,
                reply,
            } => {
                let _ = reply.send(worker.revoke_process(owner_process));
            }
            WorkerCommand::Resize {
                width,
                height,
                reply,
            } => {
                let _ = reply.send(worker.resize(width, height));
            }
            WorkerCommand::SetColorConfig {
                blend_space,
                output_color,
                output_alpha,
                headroom,
                reply,
            } => {
                let _ = reply.send(worker.set_color_config(
                    blend_space,
                    output_color,
                    output_alpha,
                    headroom,
                ));
            }
            WorkerCommand::RenderFrame { reply } => {
                let _ = reply.send(worker.render_frame());
            }
            WorkerCommand::PresentToTexture {
                target,
                output_color,
                output_alpha,
                headroom,
                reply,
            } => {
                let _ = reply.send(worker.present_to_texture(
                    &target,
                    output_color,
                    output_alpha,
                    headroom,
                ));
            }
            WorkerCommand::ReadbackWorkingPixels { reply } => {
                let _ = reply.send(worker.readback_working_pixels());
            }
            WorkerCommand::LiveLayerCount { reply } => {
                let _ = reply.send(worker.layers.len());
            }
            WorkerCommand::ProcessLayerCount {
                owner_process,
                reply,
            } => {
                let count = worker
                    .layers
                    .values()
                    .filter(|entry| entry.owner_process == owner_process)
                    .count();
                let _ = reply.send(count);
            }
            WorkerCommand::Shutdown { reply } => {
                worker.shutdown();
                let _ = reply.send(());
                return;
            }
        }
    }
    worker.shutdown();
}

struct ShadowTopology {
    parents: HashMap<CompositorLayerId, Option<CompositorLayerId>>,
    children: HashMap<Option<CompositorLayerId>, Vec<CompositorLayerId>>,
}

impl ShadowTopology {
    fn from_worker(worker: &CompositorWorker) -> Self {
        let parents = worker
            .layers
            .iter()
            .map(|(&id, entry)| (id, entry.parent))
            .collect();
        let mut children = HashMap::with_capacity(worker.layers.len() + 1);
        children.insert(None, worker.root_children.clone());
        for (&id, entry) in &worker.layers {
            children.insert(Some(id), entry.children.clone());
        }
        Self { parents, children }
    }

    fn ensure_known(&self, id: CompositorLayerId) -> Result<(), CompositorError> {
        if self.parents.contains_key(&id) {
            Ok(())
        } else {
            Err(CompositorError::UnknownLayer(id))
        }
    }

    fn validate_children_order(
        &mut self,
        parent: Option<CompositorLayerId>,
        children: Vec<CompositorLayerId>,
    ) -> Result<ValidatedOp, CompositorError> {
        if let Some(parent_id) = parent {
            self.ensure_known(parent_id)?;
        }
        let mut seen = HashSet::with_capacity(children.len());
        for &child in &children {
            self.ensure_known(child)?;
            if !seen.insert(child) {
                return Err(CompositorError::DuplicateChildInOrder { parent, child });
            }
            if let Some(parent_id) = parent
                && would_create_cycle(&self.parents, parent_id, child)
            {
                return Err(CompositorError::CycleDetected {
                    parent: parent_id,
                    child,
                });
            }
        }
        if let Some(old_children) = self.children.get(&parent).cloned() {
            for old_child in old_children {
                if !seen.contains(&old_child)
                    && let Some(slot) = self.parents.get_mut(&old_child)
                {
                    *slot = None;
                }
            }
        }
        for &child in &children {
            let old_parent = self.parents.get(&child).copied().flatten();
            if old_parent != parent
                && let Some(siblings) = self.children.get_mut(&old_parent)
            {
                siblings.retain(|&c| c != child);
            }
            if let Some(slot) = self.parents.get_mut(&child) {
                *slot = parent;
            }
        }
        self.children.insert(parent, children.clone());
        Ok(ValidatedOp::SetChildrenOrder { parent, children })
    }

    fn validate_create_layer(
        &mut self,
        id: CompositorLayerId,
        owner_process: WebContentProcessId,
        parent_id: Option<CompositorLayerId>,
    ) -> Result<ValidatedOp, CompositorError> {
        if self.parents.contains_key(&id) {
            return Err(CompositorError::LayerAlreadyExists(id));
        }
        if let Some(parent) = parent_id {
            self.ensure_known(parent)?;
        }
        self.parents.insert(id, parent_id);
        self.children.insert(Some(id), Vec::new());
        if let Some(siblings) = self.children.get_mut(&parent_id) {
            siblings.push(id);
        }
        Ok(ValidatedOp::CreateLayer {
            id,
            owner_process,
            parent_id,
        })
    }

    fn validate_remove_layer(
        &mut self,
        id: CompositorLayerId,
    ) -> Result<ValidatedOp, CompositorError> {
        let Some(old_parent) = self.parents.remove(&id) else {
            return Err(CompositorError::UnknownLayer(id));
        };
        if let Some(siblings) = self.children.get_mut(&old_parent) {
            siblings.retain(|&child| child != id);
        }
        if let Some(detached_children) = self.children.remove(&Some(id)) {
            for child in detached_children {
                if let Some(slot) = self.parents.get_mut(&child) {
                    *slot = None;
                }
            }
        }
        Ok(ValidatedOp::RemoveLayer { id })
    }

    fn validate_op(&mut self, op: TransactionOp) -> Result<ValidatedOp, CompositorError> {
        match op {
            TransactionOp::CreateLayer {
                id,
                owner_process,
                parent_id,
            } => self.validate_create_layer(id, owner_process, parent_id),
            TransactionOp::RemoveLayer { id } => self.validate_remove_layer(id),
            TransactionOp::SetChildrenOrder { parent, children } => {
                self.validate_children_order(parent, children)
            }
            TransactionOp::SetTransform { id, transform } => {
                self.ensure_known(id)?;
                validate_affine(transform)?;
                Ok(ValidatedOp::SetTransform { id, transform })
            }
            TransactionOp::SetScrollOffset { id, offset } => {
                self.ensure_known(id)?;
                validate_vec2(offset)?;
                Ok(ValidatedOp::SetScrollOffset { id, offset })
            }
            TransactionOp::SetOpacity { id, opacity } => {
                self.ensure_known(id)?;
                if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
                    return Err(CompositorError::InvalidParameter(
                        "layer opacity must be finite and within 0.0..=1.0",
                    ));
                }
                Ok(ValidatedOp::SetOpacity { id, opacity })
            }
            TransactionOp::SetBlendMode { id, blend } => {
                self.ensure_known(id)?;
                Ok(ValidatedOp::SetBlendMode { id, blend })
            }
            TransactionOp::SetClip { id, clip } => {
                self.ensure_known(id)?;
                validate_clip(&clip)?;
                Ok(ValidatedOp::SetClip { id, clip })
            }
            TransactionOp::SetPicture { id, picture } => {
                self.ensure_known(id)?;
                Ok(ValidatedOp::SetPicture { id, picture })
            }
            TransactionOp::ClearContent { id } => {
                self.ensure_known(id)?;
                Ok(ValidatedOp::ClearContent { id })
            }
            TransactionOp::SetBlurFilter { id, sigma } => {
                self.ensure_known(id)?;
                if let Some(value) = sigma {
                    validate_sigma(value)?;
                }
                Ok(ValidatedOp::SetBlurFilter { id, sigma })
            }
            TransactionOp::SetBackdropBlur { id, sigma } => {
                self.ensure_known(id)?;
                if let Some(value) = sigma {
                    validate_sigma(value)?;
                }
                Ok(ValidatedOp::SetBackdropBlur { id, sigma })
            }
            TransactionOp::AttachExternalRgbFrame {
                id,
                texture,
                alpha,
                color,
            } => {
                self.ensure_known(id)?;
                let size = (texture.width(), texture.height());
                let frame = ExternalFrame::rgb(texture, alpha, color)?;
                Ok(ValidatedOp::AttachExternalFrame {
                    id,
                    frame,
                    size,
                    source_rate: None,
                })
            }
            TransactionOp::AttachExternalYuvFrame {
                id,
                y_tex,
                uv_tex,
                color,
                source_rate,
            } => {
                self.ensure_known(id)?;
                let size = (y_tex.width(), y_tex.height());
                let frame = ExternalFrame::yuv(y_tex, uv_tex, color)?;
                Ok(ValidatedOp::AttachExternalFrame {
                    id,
                    frame,
                    size,
                    source_rate,
                })
            }
            TransactionOp::SetClearColor { color } => {
                validate_working_color(color)?;
                Ok(ValidatedOp::SetClearColor { color })
            }
        }
    }
}

const fn gaussian_blur_for_space(sigma: f32, space: BlendSpace) -> GaussianBlur<f32> {
    match space {
        BlendSpace::Linear => GaussianBlur::new(sigma).in_space(OperatingSpace::Working),
        BlendSpace::SrgbEncoded => GaussianBlur::new(sigma).in_space(OperatingSpace::Srgb),
    }
}

fn would_create_cycle(
    parents: &HashMap<CompositorLayerId, Option<CompositorLayerId>>,
    parent: CompositorLayerId,
    child: CompositorLayerId,
) -> bool {
    let mut cursor = Some(parent);
    while let Some(current) = cursor {
        if current == child {
            return true;
        }
        cursor = parents.get(&current).copied().flatten();
    }
    false
}

const fn validate_dimensions(width: u32, height: u32) -> Result<(), CompositorError> {
    if width == 0 || height == 0 {
        return Err(CompositorError::InvalidDimensions { width, height });
    }
    Ok(())
}

fn validate_headroom(headroom: f32) -> Result<(), CompositorError> {
    if !headroom.is_finite() || !(1.0..=10_000.0).contains(&headroom) {
        return Err(CompositorError::InvalidParameter(
            "HDR headroom must be finite and within 1.0..=10000.0",
        ));
    }
    Ok(())
}

fn validate_sigma(sigma: f32) -> Result<(), CompositorError> {
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(CompositorError::InvalidParameter(
            "blur sigma must be finite and >= 0.0",
        ));
    }
    Ok(())
}

fn validate_working_color(color: WorkingColor) -> Result<(), CompositorError> {
    if color.components.iter().all(|c| c.is_finite()) && (0.0..=1.0).contains(&color.components[3])
    {
        Ok(())
    } else {
        Err(CompositorError::InvalidParameter(
            "clear color components must be finite with alpha in 0.0..=1.0",
        ))
    }
}

fn validate_affine(affine: Affine) -> Result<(), CompositorError> {
    if affine.as_coeffs().iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(CompositorError::InvalidParameter(
            "affine transform coefficients must be finite",
        ))
    }
}

fn validate_vec2(vec: Vec2) -> Result<(), CompositorError> {
    if vec.x.is_finite() && vec.y.is_finite() {
        Ok(())
    } else {
        Err(CompositorError::InvalidParameter(
            "scroll offset components must be finite",
        ))
    }
}

fn validate_rect(rect: Rect) -> Result<(), CompositorError> {
    if rect.x0.is_finite() && rect.y0.is_finite() && rect.x1.is_finite() && rect.y1.is_finite() {
        Ok(())
    } else {
        Err(CompositorError::InvalidParameter(
            "clip rectangle bounds must be finite",
        ))
    }
}

fn validate_clip(clip: &LayerClip) -> Result<(), CompositorError> {
    match clip {
        LayerClip::None => Ok(()),
        LayerClip::Rect(rect) => validate_rect(*rect),
        LayerClip::RoundedRect(rounded) => {
            validate_rect(rounded.rect())?;
            let radii = rounded.radii();
            let valid_radii = [
                radii.top_left,
                radii.top_right,
                radii.bottom_right,
                radii.bottom_left,
            ]
            .iter()
            .all(|r| r.is_finite() && *r >= 0.0);
            if valid_radii {
                Ok(())
            } else {
                Err(CompositorError::InvalidParameter(
                    "rounded rectangle clip radii must be finite and >= 0.0",
                ))
            }
        }
    }
}

fn validate_presentation_target(
    target: &wgpu::Texture,
    output_color: OutputColor,
) -> Result<(), CompositorError> {
    let size = target.size();
    if target.dimension() != wgpu::TextureDimension::D2
        || size.depth_or_array_layers != 1
        || target.mip_level_count() != 1
        || target.sample_count() != 1
    {
        return Err(CompositorError::InvalidPresentationTarget(
            "target must be a single-sampled, single-mip 2D texture",
        ));
    }
    if size.width == 0 || size.height == 0 {
        return Err(CompositorError::InvalidPresentationTarget(
            "target dimensions must be non-zero",
        ));
    }
    if !target
        .usage()
        .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
    {
        return Err(CompositorError::InvalidPresentationTarget(
            "target must include TextureUsages::RENDER_ATTACHMENT",
        ));
    }
    if target.format().remove_srgb_suffix() != target.format()
        && matches!(
            output_color,
            OutputColor::LinearDisplayP3 | OutputColor::ExtendedSrgbLinear
        )
    {
        return Err(CompositorError::InvalidPresentationTarget(
            "linear output color cannot be presented into an sRGB-encoded texture format",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn page_compositor_handle_is_send_and_sync() {
        assert_send_sync::<PageCompositor>();
        assert_send_sync::<CompositorTransaction>();
        assert_send_sync::<CompositorConfig>();
        assert_send_sync::<CompositorLayerId>();
        assert_send_sync::<WebContentProcessId>();
    }

    #[test]
    fn domain_ids_reject_zero() {
        assert!(CompositorLayerId::from_u64(0).is_none());
        assert!(WebContentProcessId::from_u64(0).is_none());
        assert_eq!(
            CompositorLayerId::from_u64(42).map(CompositorLayerId::get),
            Some(42)
        );
        assert_eq!(
            WebContentProcessId::from_u64(7).map(WebContentProcessId::get),
            Some(7)
        );
    }

    #[test]
    fn config_validation_rejects_invalid_dimensions_and_headroom() {
        assert!(matches!(
            CompositorConfig::sdr(0, 64).validate(),
            Err(CompositorError::InvalidDimensions {
                width: 0,
                height: 64
            })
        ));
        assert!(matches!(
            CompositorConfig::hdr_linear_f16(64, 64, 0.5).validate(),
            Err(CompositorError::InvalidParameter(_))
        ));
        assert!(matches!(
            CompositorConfig::hdr_linear_f16(64, 64, f32::INFINITY).validate(),
            Err(CompositorError::InvalidParameter(_))
        ));
        assert!(matches!(
            CompositorConfig::hdr_linear_f16(64, 64, f32::MAX).validate(),
            Err(CompositorError::InvalidParameter(_))
        ));
        assert!(
            CompositorConfig::hdr_linear_f16(64, 64, 16.0)
                .validate()
                .is_ok()
        );
    }
}
