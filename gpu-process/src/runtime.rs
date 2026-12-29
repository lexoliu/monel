//! GPUProcess-scoped Cherenkov device, render thread, and native render-target
//! ownership.

#[cfg(target_os = "macos")]
use std::sync::atomic::AtomicU64;
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, VecDeque},
    num::{NonZeroU32, NonZeroUsize},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread::JoinHandle,
};

use bytemuck::{Pod, Zeroable};
use cherenkov::{
    BlendMode, BlendSpace, Draw as _, Engine, EvenOdd, FillRule, Filter, FilterId, Font,
    FontSource, FrameTime, Glyph, GlyphRun, GlyphStyle, GpuProducer, Group, Image, ImageColorSpace,
    ImageData, ImageId, ImagePattern, Layer, Paint, Picture, Rgba8 as CherenkovRgba8,
    StaticRecorder, Surface, WorkingColor,
};
use cherenkov_gpu::{
    Gpu, GpuConfig,
    interop::{
        GpuContent, GpuContentBox, OutputAlpha, OutputColor, Presenter, SharedDevice,
        TextureOutput, TextureTarget, shader_delivery, shader_module, wgpu as interop_wgpu,
    },
};
use filtrate::{OperatingSpace, filters::GaussianBlur as FiltrateGaussianBlur};
use kurbo::{Affine, Arc as KurboArc, Cap, Join, PathEl, Point, Rect, Shape as _, Stroke, Vec2};
use lru::LruCache;
use num_traits::ToPrimitive;
use thiserror::Error;
use wgpu::util::DeviceExt;

#[cfg(target_os = "macos")]
use objc2::{rc::Retained, runtime::ProtocolObject};
#[cfg(target_os = "macos")]
use objc2_metal::{MTLCommandBuffer, MTLSharedEvent};

use crate::{
    renderer::{PageTexture, RenderSize},
    scene::{
        CachedImageSource, ColorSpace, ExternalImage, FilterImageSource, FilteredImage,
        ImageFilterNode, ImageFilterOperation, NativeImageDescriptor, PageExtent, PixelFormat,
        PositionedGlyph, Rgba8, SceneBlend, SceneOp, SceneProgram, SceneShape, SceneSubmission,
        VariationSetting, similarity_transform_scale_rotation,
    },
};

pub use crate::scene::{
    InterpolationQuality, RetainedLayerCommit, RetainedLayerContent, RetainedLayerOp,
    RetainedLayerProps,
};

/// Failure to initialize or execute the production Cherenkov GPU renderer.
#[derive(Debug, Error)]
pub enum RenderRuntimeError {
    /// No adapter was available for the selected native graphics API.
    #[error("no native wgpu adapter is available for Monel")]
    Adapter(#[from] wgpu::RequestAdapterError),
    /// wgpu selected a CPU adapter, which Monel never accepts as a page renderer.
    #[error("Monel rejected CPU graphics adapter '{name}'")]
    CpuAdapter {
        /// Adapter name reported by wgpu.
        name: String,
    },
    /// Device creation failed.
    #[error("failed to create the Monel wgpu device: {0}")]
    Device(#[from] wgpu::RequestDeviceError),
    /// Cherenkov engine initialization failed.
    #[error("Cherenkov engine initialization failed: {0}")]
    Engine(#[from] cherenkov::EngineError),
    /// Cherenkov surface creation or resize failed.
    #[error("Cherenkov surface operation failed: {0}")]
    Surface(#[from] cherenkov::SurfaceError),
    /// Cherenkov frame rendering failed.
    #[error("Cherenkov rendering failed: {0}")]
    Render(#[from] cherenkov::RenderError),
    /// Cherenkov resource registration failed.
    #[error("Cherenkov resource registration failed: {0}")]
    Resource(#[from] cherenkov::ResourceError),
    /// The native device failed while waiting for GPU completion.
    #[error("Monel failed to complete GPU presentation: {0}")]
    DevicePoll(#[from] wgpu::PollError),
    /// The dedicated `monel-gpu-render` thread exited unexpectedly.
    #[error("Monel Cherenkov render thread stopped unexpectedly")]
    RenderThreadStopped,
    /// A glyph run referenced a font identifier that is not registered.
    #[error("Cherenkov glyph run referenced unregistered font id {0}")]
    InvalidFont(u64),
    /// A cached-image draw referenced an image identifier that is not registered.
    #[error("Cherenkov cached image referenced unregistered image id {0}")]
    InvalidCachedImage(u64),
    /// An unsupported pixel format was requested for an operation.
    #[error("unsupported pixel format {0:?}")]
    UnsupportedFormat(PixelFormat),
    /// An external native image allocation, upload, or readback failed.
    #[error("Monel external image operation failed: {0}")]
    ExternalImage(String),
}

/// Owned Linux Vulkan DMA-BUF allocation with its driver-reported plane layout.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct AllocatedDmaBuf {
    /// Exported DMA-BUF file descriptor owned by the caller.
    pub fd: std::os::fd::OwnedFd,
    /// Image width in pixels.
    pub width: NonZeroU32,
    /// Image height in pixels.
    pub height: NonZeroU32,
    /// Pixel format of the single-plane allocation.
    pub format: PixelFormat,
    /// Explicit DRM format modifier (`DRM_FORMAT_MOD_LINEAR = 0`).
    pub modifier: u64,
    /// Plane row pitch in bytes reported by Vulkan.
    pub stride: u64,
    /// Plane byte offset reported by Vulkan.
    pub offset: u64,
}

/// Creates a single shared `wgpu` device configured for Cherenkov and
/// `WaterKit`.
///
/// On Linux and Android Vulkan this opens the device via
/// [`cherenkov_gpu::interop::open_vulkan_device`] so dynamic-rendering local
/// read, rasterization-order attachment access, external memory, and YCbCr
/// extensions are active from `vkCreateDevice`.
///
/// # Errors
///
/// Returns [`RenderRuntimeError`] when no hardware adapter is available or
/// device creation fails.
pub fn create_shared_device() -> Result<SharedDevice, RenderRuntimeError> {
    let backends = cherenkov_gpu::backends_from_env().unwrap_or_else(|| {
        cherenkov_gpu::REQUIRED_BACKEND
            .map_or(wgpu::Backends::PRIMARY, |required| required.backends)
    });
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err(RenderRuntimeError::CpuAdapter { name: info.name });
    }

    let adapter_features = adapter.features();
    let mut required_features = wgpu::Features::PASSTHROUGH_SHADERS;
    for optional in [
        wgpu::Features::SHADER_F16,
        wgpu::Features::BGRA8UNORM_STORAGE,
        wgpu::Features::FLOAT32_FILTERABLE,
        wgpu::Features::FLOAT32_BLENDABLE,
        wgpu::Features::INDIRECT_FIRST_INSTANCE,
        wgpu::Features::PIPELINE_CACHE,
    ] {
        if adapter_features.contains(optional) {
            required_features |= optional;
        }
    }
    if info.device_type == wgpu::DeviceType::IntegratedGpu
        && adapter_features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
    {
        required_features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
    }
    required_features |= shaderloom::required_features(adapter_features);
    tracing::info!(
        adapter = %info.name,
        backend = ?info.backend,
        device_type = ?info.device_type,
        mappable_primary = required_features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS),
        indirect_first_instance = required_features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
        pipeline_cache = required_features.contains(wgpu::Features::PIPELINE_CACHE),
        "monel shared gpu device configured"
    );

    let descriptor = wgpu::DeviceDescriptor {
        label: Some("monel-shared-gpu-device"),
        required_features,
        required_limits: adapter.limits(),
        memory_hints: cherenkov_gpu::interop::memory_hints(info.backend),
        ..Default::default()
    };

    #[cfg(all(unix, not(target_vendor = "apple"), not(target_arch = "wasm32")))]
    let (device, queue) = if info.backend == wgpu::Backend::Vulkan {
        cherenkov_gpu::interop::open_vulkan_device(&adapter, &descriptor)?
    } else {
        pollster::block_on(adapter.request_device(&descriptor))?
    };
    #[cfg(not(all(unix, not(target_vendor = "apple"), not(target_arch = "wasm32"))))]
    let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))?;

    Ok(SharedDevice {
        instance,
        adapter,
        device,
        queue,
    })
}

/// A move-only Metal event capability for one completed native frame.
#[cfg(target_os = "macos")]
pub struct MetalFrameCompletion {
    event_port: u32,
    value: u64,
}

#[cfg(target_os = "macos")]
impl MetalFrameCompletion {
    /// Transfers the retained Mach send right to the auxiliary-process bridge.
    #[must_use]
    pub const fn into_bridge(self) -> (u32, u64) {
        (self.event_port, self.value)
    }
}

#[cfg(target_os = "macos")]
struct IoSurfaceUseGuard(objc2_core_foundation::CFRetained<objc2_io_surface::IOSurfaceRef>);

#[cfg(target_os = "macos")]
// SAFETY: `IOSurfaceRef` is a thread-safe CoreFoundation/kernel object whose
// retain count and use count are reference-counted atomically by macOS.
unsafe impl Send for IoSurfaceUseGuard {}

#[cfg(target_os = "macos")]
impl IoSurfaceUseGuard {
    unsafe fn retain_raw(raw_handle: usize) -> Option<Self> {
        let ptr = std::ptr::NonNull::new(raw_handle as *mut objc2_io_surface::IOSurfaceRef)?;
        let retained = unsafe { objc2_core_foundation::CFRetained::retain(ptr) };
        retained.increment_use_count();
        Some(Self(retained))
    }

    fn surface_id(&self) -> u32 {
        self.0.id()
    }
}

#[cfg(target_os = "macos")]
impl Drop for IoSurfaceUseGuard {
    fn drop(&mut self) {
        self.0.decrement_use_count();
    }
}

#[cfg(target_os = "macos")]
struct MetalFenceToken {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    _guards: Vec<IoSurfaceUseGuard>,
}

#[cfg(target_os = "macos")]
// SAFETY: A committed `MTLCommandBuffer` supports cross-thread `status()` and
// `waitUntilCompleted()`, and `IoSurfaceUseGuard` is `Send`.
unsafe impl Send for MetalFenceToken {}

#[cfg(target_os = "macos")]
// SAFETY: Read-only status/completion queries on a committed `MTLCommandBuffer`
// are thread-safe, and `_guards` is only dropped when the last `Arc` drops.
unsafe impl Sync for MetalFenceToken {}

#[cfg(target_os = "macos")]
type WaitForSubmittedPayload = Option<(u64, Arc<MetalFenceToken>)>;

#[cfg(not(target_os = "macos"))]
type WaitForSubmittedPayload = ();

enum RenderCommand {
    RegisterFont {
        font_id: u64,
        data: Arc<[u8]>,
        face_index: u32,
    },
    MarkFontRejected {
        font_id: u64,
    },
    UnregisterFont {
        font_id: u64,
    },
    RegisterCachedImage {
        image_id: u64,
        width: u32,
        height: u32,
        pixel_bytes: Vec<u8>,
        texture_format: wgpu::TextureFormat,
        color_space: ImageColorSpace,
        premultiplied: bool,
        replace: bool,
    },
    UnregisterCachedImage {
        image_id: u64,
    },
    MarkCachedImageEvicted {
        image_id: u64,
    },
    #[cfg(test)]
    SetCachedImageLimitsForTest {
        max_entries: usize,
        max_bytes: usize,
    },
    #[cfg(test)]
    GetCachedImageBackingForTest {
        image_id: u64,
        reply: mpsc::Sender<Option<(bool, Option<wgpu::TextureFormat>)>>,
    },
    UnregisterExternalTarget {
        raw_handle: usize,
    },
    Render {
        submission: SceneSubmission,
        target_texture: wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
        wait_for_completion: bool,
        #[cfg(target_os = "macos")]
        iosurface_use_guard: Option<IoSurfaceUseGuard>,
        reply: Option<mpsc::Sender<Result<(), RenderRuntimeError>>>,
    },
    RenderBatch {
        items: Vec<QueuedRender>,
    },
    WaitForSubmitted {
        reply: mpsc::Sender<WaitForSubmittedPayload>,
    },
    WaitForIdle {
        reply: mpsc::Sender<Result<(), RenderRuntimeError>>,
    },
    ConvertToLuminanceMask {
        target_texture: wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        reply: mpsc::Sender<Result<(), RenderRuntimeError>>,
    },
    CreateCanvas2D {
        canvas_id: u64,
        width: u32,
        height: u32,
        format: PixelFormat,
        color_space: ColorSpace,
        reply: mpsc::Sender<Result<(), RenderRuntimeError>>,
    },
    CommitCanvas2DOps {
        canvas_id: u64,
        submission: SceneSubmission,
        reset: bool,
        reply: Option<mpsc::Sender<Result<(), RenderRuntimeError>>>,
    },
    PutCanvas2DPixels {
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        format: PixelFormat,
        premultiplied: bool,
        reply: Option<mpsc::Sender<Result<(), RenderRuntimeError>>>,
    },
    ReadbackCanvas2D {
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: PixelFormat,
        unpremultiplied: bool,
        reply: mpsc::Sender<Result<Vec<u8>, RenderRuntimeError>>,
    },
    DestroyCanvas2D {
        canvas_id: u64,
    },
    ApplyRetainedLayerCommit {
        commit: RetainedLayerCommit,
        reply: Option<mpsc::Sender<Result<(), RenderRuntimeError>>>,
    },
    RenderRetainedLayers {
        target_texture: wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        scale: f32,
        reply: mpsc::Sender<Result<(), RenderRuntimeError>>,
    },
    ClearRetainedLayers,
    SetRetainedScroll {
        grant: Option<(u64, [f64; 2])>,
    },
    #[cfg(test)]
    GetRetainedRasterizeCountForTest {
        reply: mpsc::Sender<u64>,
    },
    #[cfg(test)]
    GetRetainedDirectBlitCountForTest {
        reply: mpsc::Sender<u64>,
    },
    #[cfg(test)]
    SetForceCherenkovRetainedForTest {
        force: bool,
    },
    #[cfg(test)]
    SetRetainedLayerCacheMaxBytesForTest {
        max_bytes: usize,
    },
    #[cfg(test)]
    GetRetainedLayerCachedBytesForTest {
        reply: mpsc::Sender<usize>,
    },
    Shutdown,
}

#[cfg(target_os = "macos")]
type IoSurfaceCacheKey = (usize, u32, u32, u32, PixelFormat);

#[cfg(target_os = "macos")]
const IOSURFACE_CACHE_CAPACITY: usize = 128;

/// Thread-safe handle to a real native wgpu device and Cherenkov renderer
/// pinned to a dedicated `monel-gpu-render` thread.
pub struct RenderRuntime {
    shared: SharedDevice,
    sender: Mutex<Option<mpsc::SyncSender<RenderCommand>>>,
    worker_thread: Mutex<Option<JoinHandle<()>>>,
    cached_image_ids: Arc<Mutex<HashSet<u64>>>,
    max_cached_image_dimension: u32,
    pending_async_renders: Arc<AtomicUsize>,
    has_active_animations: Arc<AtomicBool>,
    #[cfg(target_os = "macos")]
    gpu_submit_generation: Arc<AtomicU64>,
    #[cfg(target_os = "macos")]
    gpu_completed_generation: Arc<AtomicU64>,
    deferred_renders: Mutex<Vec<QueuedRender>>,
    #[cfg(target_os = "macos")]
    iosurface_cache: Mutex<LruCache<IoSurfaceCacheKey, PageTexture>>,
    #[cfg(target_os = "macos")]
    metal_frame_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    #[cfg(target_os = "macos")]
    next_metal_frame_value: AtomicU64,
    // Keep last so `Drop::drop` joins the worker thread and drops `shared`
    // (`vkDestroyDevice`) before releasing the concurrent test device slot.
    #[cfg(test)]
    _test_gpu_permit: TestGpuPermit,
}

// SAFETY: `SharedDevice` (`Instance`, `Adapter`, `Device`, `Queue`), `Mutex`,
// and `MTLSharedEvent` are thread-safe handles; all `!Send` Cherenkov engine
// state lives exclusively on the dedicated `monel-gpu-render` OS thread.
unsafe impl Send for RenderRuntime {}
unsafe impl Sync for RenderRuntime {}

impl Drop for RenderRuntime {
    fn drop(&mut self) {
        let _ = self.flush_deferred_renders();
        if let Ok(mut guard) = self.sender.lock()
            && let Some(tx) = guard.take()
        {
            let _ = tx.send(RenderCommand::Shutdown);
        }
        if let Ok(mut guard) = self.worker_thread.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
struct TestGpuPermit;

#[cfg(test)]
impl TestGpuPermit {
    fn gate() -> &'static (Mutex<usize>, std::sync::Condvar) {
        use std::sync::{Condvar, OnceLock};

        static GATE: OnceLock<(Mutex<usize>, Condvar)> = OnceLock::new();
        GATE.get_or_init(|| (Mutex::new(0), Condvar::new()))
    }

    fn acquire() -> Self {
        use std::sync::PoisonError;

        const MAX_CONCURRENT_TEST_GPU_DEVICES: usize = 4;
        let (lock, cvar) = Self::gate();
        let mut active = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while *active >= MAX_CONCURRENT_TEST_GPU_DEVICES {
            active = cvar.wait(active).unwrap_or_else(PoisonError::into_inner);
        }
        *active += 1;
        Self
    }
}

#[cfg(test)]
impl Drop for TestGpuPermit {
    fn drop(&mut self) {
        use std::sync::PoisonError;

        let (lock, cvar) = Self::gate();
        let mut active = lock.lock().unwrap_or_else(PoisonError::into_inner);
        *active = active.saturating_sub(1);
        cvar.notify_one();
    }
}

#[cfg(target_os = "macos")]
fn create_metal_frame_event(device: &wgpu::Device) -> Retained<ProtocolObject<dyn MTLSharedEvent>> {
    use objc2_metal::MTLDevice;
    use wgpu_hal::api::Metal;

    let hal_device = unsafe { device.as_hal::<Metal>() }
        .expect("Monel macOS rendering requires the wgpu Metal backend");
    hal_device
        .raw_device()
        .newSharedEvent()
        .expect("Metal refused to create the Monel cross-process frame event")
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct VulkanTextureUsage {
    api: wgpu::TextureUsages,
    hal: wgpu::TextureUses,
}

impl RenderRuntime {
    /// Returns the native adapter's maximum two-dimensional texture extent.
    #[must_use]
    pub fn max_texture_dimension_2d(&self) -> u32 {
        self.shared.device.limits().max_texture_dimension_2d
    }

    /// Returns a cloned handle to the shared GPU device (`Instance`, `Adapter`,
    /// `Device`, `Queue`) for sharing with `PageCompositor` or `WaterKit`.
    #[must_use]
    pub fn shared_device(&self) -> SharedDevice {
        self.shared.clone()
    }

    /// Returns the shared `wgpu::Device`.
    #[must_use]
    pub const fn device(&self) -> &wgpu::Device {
        &self.shared.device
    }

    /// Returns the shared `wgpu::Queue`.
    #[must_use]
    pub const fn queue(&self) -> &wgpu::Queue {
        &self.shared.queue
    }

    /// Selects the high-performance native adapter, rejects software devices,
    /// and initializes the Cherenkov GPU engine on a dedicated render thread.
    ///
    /// # Errors
    ///
    /// Returns the exact adapter, device, or Cherenkov initialization failure.
    pub fn new() -> Result<Self, RenderRuntimeError> {
        #[cfg(test)]
        let permit = TestGpuPermit::acquire();
        let shared = create_shared_device()?;
        #[cfg(test)]
        {
            Self::with_shared_device_inner(shared, permit)
        }
        #[cfg(not(test))]
        {
            Self::with_shared_device(shared)
        }
    }

    /// Initializes the Cherenkov GPU engine on a dedicated render thread using
    /// an existing [`SharedDevice`].
    ///
    /// # Errors
    ///
    /// Returns the exact Cherenkov initialization failure.
    ///
    /// # Panics
    ///
    /// Panics if the operating system fails to spawn the dedicated
    /// `monel-gpu-render` thread.
    pub fn with_shared_device(shared: SharedDevice) -> Result<Self, RenderRuntimeError> {
        #[cfg(test)]
        let permit = TestGpuPermit::acquire();
        Self::with_shared_device_inner(
            shared,
            #[cfg(test)]
            permit,
        )
    }

    fn with_shared_device_inner(
        shared: SharedDevice,
        #[cfg(test)] test_gpu_permit: TestGpuPermit,
    ) -> Result<Self, RenderRuntimeError> {
        let (tx, rx) = mpsc::sync_channel::<RenderCommand>(64);
        let (init_tx, init_rx) = mpsc::channel::<Result<u32, RenderRuntimeError>>();
        let cached_image_ids = Arc::new(Mutex::new(HashSet::new()));
        let pending_async_renders = Arc::new(AtomicUsize::new(0));
        let has_active_animations = Arc::new(AtomicBool::new(false));
        #[cfg(target_os = "macos")]
        let gpu_submit_generation = Arc::new(AtomicU64::new(0));
        #[cfg(target_os = "macos")]
        let gpu_completed_generation = Arc::new(AtomicU64::new(0));
        let worker_cached_image_ids = Arc::clone(&cached_image_ids);
        let worker_pending_async = Arc::clone(&pending_async_renders);
        let worker_has_active_animations = Arc::clone(&has_active_animations);
        #[cfg(target_os = "macos")]
        let worker_submit_gen = Arc::clone(&gpu_submit_generation);
        #[cfg(target_os = "macos")]
        let worker_completed_gen = Arc::clone(&gpu_completed_generation);
        let worker_shared = shared.clone();
        let thread = std::thread::Builder::new()
            .name("monel-gpu-render".to_owned())
            .spawn(move || {
                let mut worker = match RenderWorker::new(
                    worker_shared,
                    worker_cached_image_ids,
                    worker_pending_async,
                    worker_has_active_animations,
                    #[cfg(target_os = "macos")]
                    worker_submit_gen,
                    #[cfg(target_os = "macos")]
                    worker_completed_gen,
                ) {
                    Ok(worker) => {
                        let max_dim = worker.engine.image_limits().max_dimension;
                        let _ = init_tx.send(Ok(max_dim));
                        worker
                    }
                    Err(error) => {
                        let _ = init_tx.send(Err(error));
                        return;
                    }
                };
                worker.run(&rx);
                worker.shutdown();
            })
            .expect("Monel failed to spawn the monel-gpu-render thread");

        let max_cached_image_dimension = init_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)??;

        #[cfg(target_os = "macos")]
        let metal_frame_event = create_metal_frame_event(&shared.device);

        Ok(Self {
            shared,
            sender: Mutex::new(Some(tx)),
            worker_thread: Mutex::new(Some(thread)),
            cached_image_ids,
            max_cached_image_dimension,
            pending_async_renders,
            has_active_animations,
            #[cfg(target_os = "macos")]
            gpu_submit_generation,
            #[cfg(target_os = "macos")]
            gpu_completed_generation,
            deferred_renders: Mutex::new(Vec::new()),
            #[cfg(target_os = "macos")]
            iosurface_cache: Mutex::new(LruCache::new(
                NonZeroUsize::new(IOSURFACE_CACHE_CAPACITY).expect("nonzero cache capacity"),
            )),
            #[cfg(target_os = "macos")]
            metal_frame_event,
            #[cfg(target_os = "macos")]
            next_metal_frame_value: AtomicU64::new(0),
            #[cfg(test)]
            _test_gpu_permit: test_gpu_permit,
        })
    }

    fn send_raw_command(&self, command: RenderCommand) -> Result<(), RenderRuntimeError> {
        let guard = self
            .sender
            .lock()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?;
        let tx = guard
            .as_ref()
            .ok_or(RenderRuntimeError::RenderThreadStopped)?;
        tx.send(command)
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)
    }

    fn send_command(&self, command: RenderCommand) -> Result<(), RenderRuntimeError> {
        let requires_deferred_flush = !matches!(
            command,
            RenderCommand::RegisterFont { .. }
                | RenderCommand::RegisterCachedImage { .. }
                | RenderCommand::UnregisterExternalTarget { .. }
        );
        if requires_deferred_flush {
            self.flush_deferred_renders()?;
        }
        self.send_raw_command(command)
    }

    /// Flushes any deferred asynchronous renders accumulated for the current
    /// rendering update as a single batch command to the render worker.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::RenderThreadStopped`] if the render thread
    /// has exited.
    pub fn flush_deferred_renders(&self) -> Result<(), RenderRuntimeError> {
        let items = {
            let Ok(mut deferred) = self.deferred_renders.lock() else {
                return Ok(());
            };
            if deferred.is_empty() {
                return Ok(());
            }
            std::mem::take(&mut *deferred)
        };
        let count = items.len();
        if let Err(err) = self.send_raw_command(RenderCommand::RenderBatch { items }) {
            self.pending_async_renders
                .fetch_sub(count, Ordering::AcqRel);
            return Err(err);
        }
        Ok(())
    }

    /// Registers a font face with Cherenkov for direct Phase B glyph runs.
    ///
    /// Validates the font container header lock-free on the caller thread so
    /// valid fonts enqueue asynchronously without blocking on the render thread.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::Resource`] if the font bytes or face
    /// index are invalid.
    pub fn register_font(
        &self,
        font_id: u64,
        data: &[u8],
        face_index: u32,
    ) -> Result<(), RenderRuntimeError> {
        if let Err(err) = validate_sfnt_font(data, face_index) {
            let _ = self.send_command(RenderCommand::MarkFontRejected { font_id });
            return Err(err);
        }
        let shared_bytes: Arc<[u8]> = Arc::from(data);
        self.send_command(RenderCommand::RegisterFont {
            font_id,
            data: shared_bytes,
            face_index,
        })
    }

    /// Unregisters a previously registered font face asynchronously.
    pub fn unregister_font(&self, font_id: u64) {
        let _ = self.send_command(RenderCommand::UnregisterFont { font_id });
    }

    /// Returns whether `image_id` is currently resident in the persistent
    /// Cherenkov image cache without blocking on the render thread.
    #[must_use]
    pub fn has_cached_image(&self, image_id: u64) -> bool {
        self.cached_image_ids
            .lock()
            .is_ok_and(|guard| guard.contains(&image_id))
    }

    /// Registers an 8-bit image in Cherenkov's persistent GPU image cache.
    ///
    /// Returns `Ok(true)` when the image is resident in the cache (either
    /// already cached or newly uploaded), or `Ok(false)` when the image format,
    /// color space, or dimensions are ineligible for cached 8-bit storage and
    /// the caller should use the external-image path instead.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if pixel lengths mismatch or the render
    /// thread has stopped.
    #[allow(clippy::too_many_arguments)]
    pub fn register_cached_image(
        &self,
        image_id: u64,
        width: u32,
        height: u32,
        bytes: &[u8],
        format: PixelFormat,
        color_space: ColorSpace,
        premultiplied: bool,
    ) -> Result<bool, RenderRuntimeError> {
        if width == 0
            || height == 0
            || width > self.max_cached_image_dimension
            || height > self.max_cached_image_dimension
        {
            return Ok(false);
        }
        if self.has_cached_image(image_id) {
            return Ok(true);
        }
        self.submit_cached_image_owned(
            image_id,
            width,
            height,
            bytes.to_vec(),
            format,
            color_space,
            premultiplied,
            false,
        )
    }

    /// Registers or replaces an 8-bit image in Cherenkov's persistent GPU image
    /// cache, taking ownership of `bytes` to avoid extra buffer copies.
    ///
    /// When `image_id` is already resident with matching dimensions, the render
    /// worker updates the cached GPU texture in place via `queue.write_texture`
    /// without reallocating textures or bind groups.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if pixel lengths mismatch or the render
    /// thread has stopped.
    #[allow(clippy::too_many_arguments)]
    pub fn replace_cached_image_owned(
        &self,
        image_id: u64,
        width: u32,
        height: u32,
        bytes: Vec<u8>,
        format: PixelFormat,
        color_space: ColorSpace,
        premultiplied: bool,
    ) -> Result<bool, RenderRuntimeError> {
        self.submit_cached_image_owned(
            image_id,
            width,
            height,
            bytes,
            format,
            color_space,
            premultiplied,
            true,
        )
    }

    /// Registers or replaces an 8-bit image in Cherenkov's persistent GPU image
    /// cache from a borrowed pixel slice.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if pixel lengths mismatch or the render
    /// thread has stopped.
    #[allow(clippy::too_many_arguments)]
    pub fn replace_cached_image(
        &self,
        image_id: u64,
        width: u32,
        height: u32,
        bytes: &[u8],
        format: PixelFormat,
        color_space: ColorSpace,
        premultiplied: bool,
    ) -> Result<bool, RenderRuntimeError> {
        self.replace_cached_image_owned(
            image_id,
            width,
            height,
            bytes.to_vec(),
            format,
            color_space,
            premultiplied,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_cached_image_owned(
        &self,
        image_id: u64,
        width: u32,
        height: u32,
        mut bytes: Vec<u8>,
        format: PixelFormat,
        color_space: ColorSpace,
        premultiplied: bool,
        replace: bool,
    ) -> Result<bool, RenderRuntimeError> {
        if width == 0 || height == 0 {
            return Ok(false);
        }
        if width > self.max_cached_image_dimension || height > self.max_cached_image_dimension {
            let _ = self.send_command(RenderCommand::MarkCachedImageEvicted { image_id });
            return Ok(false);
        }
        if !replace && self.has_cached_image(image_id) {
            return Ok(true);
        }
        let image_color_space = match color_space {
            ColorSpace::Srgb => ImageColorSpace::Srgb,
            ColorSpace::DisplayP3 => ImageColorSpace::DisplayP3,
            ColorSpace::LinearSrgb => ImageColorSpace::LinearSrgb,
            ColorSpace::LinearDisplayP3 => ImageColorSpace::LinearP3,
            ColorSpace::Rec2020 | ColorSpace::ExtendedSrgb | ColorSpace::ExtendedLinearSrgb => {
                return Ok(false);
            }
        };
        let expected_len = usize::try_from(u64::from(width) * u64::from(height) * 4)
            .map_err(|_| RenderRuntimeError::ExternalImage("cached image size overflow".into()))?;
        if expected_len > CACHED_IMAGE_MAX_SINGLE_BYTES {
            let _ = self.send_command(RenderCommand::MarkCachedImageEvicted { image_id });
            return Ok(false);
        }
        if bytes.len() != expected_len {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "expected {expected_len} bytes for {}x{} cached image, got {}",
                width,
                height,
                bytes.len()
            )));
        }
        let is_video_slot = (image_id & VIDEO_IMAGE_ID_MASK) != 0;
        let direct_gpu_video = replace
            && is_video_slot
            && premultiplied
            && matches!(color_space, ColorSpace::Srgb)
            && matches!(format, PixelFormat::Rgba8 | PixelFormat::Bgra8);
        let (effective_premultiplied, texture_format) = match format {
            PixelFormat::Rgba8 => (premultiplied, wgpu::TextureFormat::Rgba8Unorm),
            PixelFormat::Rgba8Unpremultiplied => (false, wgpu::TextureFormat::Rgba8Unorm),
            PixelFormat::Bgra8 => {
                if direct_gpu_video {
                    // Keep native BGRA8 layout for streaming video slots and upload straight
                    // to a Bgra8Unorm GPU texture to avoid per-frame CPU pixel swizzling.
                    (true, wgpu::TextureFormat::Bgra8Unorm)
                } else {
                    for px in bytes.as_chunks_mut::<4>().0 {
                        px.swap(0, 2);
                    }
                    (premultiplied, wgpu::TextureFormat::Rgba8Unorm)
                }
            }
            PixelFormat::Bgrx8 => {
                for px in bytes.as_chunks_mut::<4>().0 {
                    px.swap(0, 2);
                    px[3] = 255;
                }
                (true, wgpu::TextureFormat::Rgba8Unorm)
            }
            PixelFormat::Rgb10 | PixelFormat::Rgb10A8 | PixelFormat::Rgba16F => return Ok(false),
        };
        if let Ok(mut ids) = self.cached_image_ids.lock() {
            ids.insert(image_id);
        }
        self.send_command(RenderCommand::RegisterCachedImage {
            image_id,
            width,
            height,
            pixel_bytes: bytes,
            texture_format,
            color_space: image_color_space,
            premultiplied: effective_premultiplied,
            replace,
        })?;
        Ok(true)
    }

    /// Removes `image_id` from Cherenkov's persistent GPU image cache asynchronously.
    pub fn unregister_cached_image(&self, image_id: u64) {
        if let Ok(mut ids) = self.cached_image_ids.lock() {
            ids.remove(&image_id);
        }
        let _ = self.send_command(RenderCommand::UnregisterCachedImage { image_id });
    }

    #[cfg(test)]
    fn set_cached_image_limits_for_test(&self, max_entries: usize, max_bytes: usize) {
        let _ = self.send_command(RenderCommand::SetCachedImageLimitsForTest {
            max_entries,
            max_bytes,
        });
    }

    #[cfg(test)]
    fn cached_image_backing_for_test(
        &self,
        image_id: u64,
    ) -> Option<(bool, Option<wgpu::TextureFormat>)> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::GetCachedImageBackingForTest {
            image_id,
            reply: reply_tx,
        })
        .ok()?;
        reply_rx.recv().ok()?
    }

    /// Allocates a persistent GPU `PageTexture` for Remote 2D Canvas `canvas_id`
    /// and binds its disjoint GPU slot (`0x2000_0000_0000_0000 | canvas_id`) so
    /// scenes sample it directly on GPU with zero CPU readback.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if dimensions are invalid or the render
    /// thread has stopped.
    pub fn create_canvas_2d(
        &self,
        canvas_id: u64,
        width: u32,
        height: u32,
        format: PixelFormat,
        color_space: ColorSpace,
    ) -> Result<(), RenderRuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::CreateCanvas2D {
            canvas_id,
            width,
            height,
            format,
            color_space,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Executes a translated `SceneSubmission` onto Remote 2D Canvas `canvas_id`,
    /// preserving prior canvas pixels when `reset` is `false`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if `canvas_id` is unknown or rendering fails.
    pub fn commit_canvas_2d_ops(
        &self,
        canvas_id: u64,
        submission: &SceneSubmission,
        reset: bool,
    ) -> Result<(), RenderRuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::CommitCanvas2DOps {
            canvas_id,
            submission: submission.clone(),
            reset,
            reply: Some(reply_tx),
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Enqueues a translated `SceneSubmission` onto Remote 2D Canvas `canvas_id`
    /// in strict FIFO order without blocking on a render-thread acknowledgement.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::RenderThreadStopped`] if the render thread
    /// has stopped.
    pub fn commit_canvas_2d_ops_async(
        &self,
        canvas_id: u64,
        submission: SceneSubmission,
        reset: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.send_command(RenderCommand::CommitCanvas2DOps {
            canvas_id,
            submission,
            reset,
            reply: None,
        })
    }

    /// Uploads a sub-rectangle of pixels directly into Remote 2D Canvas `canvas_id`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if `canvas_id` is unknown, the rectangle is
    /// out of bounds, or the pixel length mismatches.
    #[allow(clippy::too_many_arguments)]
    pub fn put_canvas_2d_pixels(
        &self,
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        format: PixelFormat,
        premultiplied: bool,
    ) -> Result<(), RenderRuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::PutCanvas2DPixels {
            canvas_id,
            x,
            y,
            width,
            height,
            pixels,
            format,
            premultiplied,
            reply: Some(reply_tx),
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Enqueues a sub-rectangle pixel upload into Remote 2D Canvas `canvas_id`
    /// in strict FIFO order without blocking on a render-thread acknowledgement.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::RenderThreadStopped`] if the render thread
    /// has stopped.
    #[allow(clippy::too_many_arguments)]
    pub fn put_canvas_2d_pixels_async(
        &self,
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        format: PixelFormat,
        premultiplied: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.send_command(RenderCommand::PutCanvas2DPixels {
            canvas_id,
            x,
            y,
            width,
            height,
            pixels,
            format,
            premultiplied,
            reply: None,
        })
    }

    /// Performs a synchronous GPU staging readback of `[x..x+width, y..y+height]`
    /// from Remote 2D Canvas `canvas_id` (used only for `getImageData` / `toDataURL`).
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if `canvas_id` is unknown, the rectangle is
    /// out of bounds, or GPU readback fails.
    #[allow(clippy::too_many_arguments)]
    pub fn readback_canvas_2d(
        &self,
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: PixelFormat,
        unpremultiplied: bool,
    ) -> Result<Vec<u8>, RenderRuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::ReadbackCanvas2D {
            canvas_id,
            x,
            y,
            width,
            height,
            format,
            unpremultiplied,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Destroys Remote 2D Canvas `canvas_id` and unregisters its GPU image slot.
    pub fn destroy_canvas_2d(&self, canvas_id: u64) {
        let image_id = canvas_2d_image_id(canvas_id);
        if let Ok(mut ids) = self.cached_image_ids.lock() {
            ids.remove(&image_id);
        }
        let _ = self.send_command(RenderCommand::DestroyCanvas2D { canvas_id });
    }

    /// Applies an atomic [`RetainedLayerCommit`] to the worker-owned retained
    /// layer tree without re-rasterizing clean layers.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if the render thread has stopped.
    pub fn apply_retained_layer_commit(
        &self,
        commit: &RetainedLayerCommit,
    ) -> Result<(), RenderRuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::ApplyRetainedLayerCommit {
            commit: commit.clone(),
            reply: Some(reply_tx),
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Enqueues an atomic [`RetainedLayerCommit`] onto the FIFO render worker
    /// without blocking on a render-thread acknowledgement.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::RenderThreadStopped`] if the render thread
    /// has stopped.
    pub fn apply_retained_layer_commit_async(
        &self,
        commit: RetainedLayerCommit,
    ) -> Result<(), RenderRuntimeError> {
        self.send_command(RenderCommand::ApplyRetainedLayerCommit {
            commit,
            reply: None,
        })
    }

    /// Lazily rasterizes dirty retained `Picture` layers and composites the full
    /// retained layer tree (including `ExternalSlot` video/canvas/3D textures)
    /// onto `target`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if rasterization or compositing fails.
    pub fn render_retained_layers(
        &self,
        target: &PageTexture,
        format: PixelFormat,
        color_space: ColorSpace,
        scale: f32,
    ) -> Result<(), RenderRuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::RenderRetainedLayers {
            target_texture: target.texture().clone(),
            target_size: target.size(),
            target_format: format,
            output_space: color_space,
            scale,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Clears all retained compositor layers and releases their cached GPU textures.
    pub fn clear_retained_layers(&self) {
        self.has_active_animations.store(false, Ordering::Release);
        let _ = self.send_command(RenderCommand::ClearRetainedLayers);
    }

    /// Enqueues a transient asynchronous scroll offset for a single retained
    /// layer (`Some((layer_id, delta))`) or clears it (`None`). The delta is the
    /// host-staged scroll distance beyond the committed position, applied to
    /// the layer subtree's compositing transform without re-rasterizing or
    /// re-recording any content. Queueing is FIFO with retained commits, so a
    /// grant issued after a commit applies on top of it.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::RenderThreadStopped`] if the render thread
    /// has stopped.
    pub fn set_retained_scroll(
        &self,
        grant: Option<(u64, [f64; 2])>,
    ) -> Result<(), RenderRuntimeError> {
        self.send_command(RenderCommand::SetRetainedScroll { grant })
    }

    /// Returns `true` while at least one retained layer has a running
    /// compositor-accelerated CSS `transform` or `opacity` animation that needs
    /// display-link redraw ticks.
    #[must_use]
    pub fn has_active_retained_animations(&self) -> bool {
        self.has_active_animations.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn retained_layer_rasterize_count_for_test(&self) -> u64 {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::GetRetainedRasterizeCountForTest { reply: reply_tx })
            .expect("send GetRetainedRasterizeCountForTest");
        reply_rx.recv().expect("receive rasterize count")
    }

    #[cfg(test)]
    fn retained_direct_blit_count_for_test(&self) -> u64 {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::GetRetainedDirectBlitCountForTest { reply: reply_tx })
            .expect("send GetRetainedDirectBlitCountForTest");
        reply_rx.recv().expect("receive direct blit count")
    }

    #[cfg(test)]
    fn set_force_cherenkov_retained_for_test(&self, force: bool) {
        self.send_command(RenderCommand::SetForceCherenkovRetainedForTest { force })
            .expect("send SetForceCherenkovRetainedForTest");
    }

    #[cfg(test)]
    fn set_retained_layer_cache_max_bytes_for_test(&self, max_bytes: usize) {
        self.send_command(RenderCommand::SetRetainedLayerCacheMaxBytesForTest { max_bytes })
            .expect("send SetRetainedLayerCacheMaxBytesForTest");
    }

    #[cfg(test)]
    fn retained_layer_cached_bytes_for_test(&self) -> usize {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::GetRetainedLayerCachedBytesForTest { reply: reply_tx })
            .expect("send GetRetainedLayerCachedBytesForTest");
        reply_rx.recv().expect("receive cached bytes")
    }

    /// Evicts any cached GPU texture and bind groups associated with a
    /// platform-native external handle before the backing surface is recycled.
    pub fn unregister_external_target(&self, raw_handle: usize) {
        #[cfg(target_os = "macos")]
        if let Ok(mut cache) = self.iosurface_cache.lock() {
            let matching: Vec<IoSurfaceCacheKey> = cache
                .iter()
                .filter_map(|(key, _)| (key.0 == raw_handle).then_some(*key))
                .collect();
            for key in matching {
                cache.pop(&key);
            }
        }
        let _ = self.send_command(RenderCommand::UnregisterExternalTarget { raw_handle });
    }

    /// Signals all prior wgpu writes through a shareable Metal event and
    /// transfers one retained event-port capability to the caller.
    ///
    /// # Panics
    ///
    /// Panics if the frame sequence overflows, Metal cannot allocate a command
    /// buffer, or the event handle does not expose a valid Mach send right.
    #[cfg(target_os = "macos")]
    pub fn signal_metal_frame_completion(&self) -> MetalFrameCompletion {
        use mach2::{
            kern_return::KERN_SUCCESS, mach_port::mach_port_mod_refs, port::MACH_PORT_RIGHT_SEND,
            traps::mach_task_self,
        };
        use objc2_metal::MTLCommandQueue;
        use wgpu_hal::api::Metal;

        let previous = self.next_metal_frame_value.fetch_add(1, Ordering::AcqRel);
        let value = previous
            .checked_add(1)
            .expect("Monel exhausted the Metal frame-event sequence");
        let hal_queue = unsafe { self.shared.queue.as_hal::<Metal>() }
            .expect("Monel macOS rendering requires the wgpu Metal queue");
        let command_buffer = hal_queue
            .as_raw()
            .commandBuffer()
            .expect("Metal refused to create the Monel frame-signal command buffer");
        command_buffer.encodeSignalEvent_value(self.metal_frame_event.as_ref(), value);
        command_buffer.commit();

        let handle = self.metal_frame_event.newSharedEventHandle();
        let event_port: u32 = unsafe { objc2::msg_send![&handle, eventPort] };
        assert_ne!(event_port, 0, "Metal returned a null shared-event port");
        let retain_result =
            unsafe { mach_port_mod_refs(mach_task_self(), event_port, MACH_PORT_RIGHT_SEND, 1) };
        assert_eq!(
            retain_result, KERN_SUCCESS,
            "Monel could not retain the Metal frame-event send right"
        );
        MetalFrameCompletion { event_port, value }
    }

    /// Renders one complete Cherenkov scene into a native external texture.
    ///
    /// SDR 8-bit formats default to `ColorSpace::Srgb` (`headroom = 1.0`),
    /// 10-bit formats default to `ColorSpace::DisplayP3`, and `Rgba16F`
    /// defaults to `ColorSpace::LinearDisplayP3` with unbounded HDR headroom.
    ///
    /// # Errors
    ///
    /// Returns Cherenkov's exact recording, rendering, or completion failure.
    pub fn render(
        &self,
        submission: &SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        preserve_contents: bool,
    ) -> Result<(), RenderRuntimeError> {
        let (output_space, headroom) = match target_format {
            PixelFormat::Rgba8
            | PixelFormat::Rgba8Unpremultiplied
            | PixelFormat::Bgra8
            | PixelFormat::Bgrx8 => (ColorSpace::Srgb, 1.0),
            PixelFormat::Rgb10 | PixelFormat::Rgb10A8 => (ColorSpace::DisplayP3, 1.0),
            PixelFormat::Rgba16F => (ColorSpace::LinearDisplayP3, 1024.0),
        };
        self.render_with_color_space(
            submission,
            target,
            target_format,
            output_space,
            headroom,
            preserve_contents,
        )
    }

    /// Renders one complete Cherenkov scene into a native external texture with
    /// an explicit output [`ColorSpace`] and HDR tone-map `headroom`.
    ///
    /// # Errors
    ///
    /// Returns Cherenkov's exact recording, rendering, or completion failure.
    pub fn render_with_color_space(
        &self,
        submission: &SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.render_with_color_space_mode(
            submission,
            target,
            target_format,
            output_space,
            headroom,
            preserve_contents,
            true,
        )
    }

    /// Renders one complete Cherenkov scene into a native external texture
    /// without stalling the CPU thread for GPU completion.
    ///
    /// Callers synchronizing via an explicit GPU fence on the same queue (such
    /// as `MTLSharedEvent` via [`Self::signal_metal_frame_completion`]) avoid
    /// per-tile CPU-GPU pipeline bubbles. Call [`Self::wait_for_idle`] before
    /// performing CPU pixel readback from `target`.
    ///
    /// # Errors
    ///
    /// Returns Cherenkov's exact recording, rendering, or completion failure.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_color_space_pipelined(
        &self,
        submission: &SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.render_owned_with_color_space_mode(
            submission.clone(),
            target,
            target_format,
            output_space,
            headroom,
            preserve_contents,
            false,
            true,
        )
    }

    /// Consumes and renders one Cherenkov submission without waiting for GPU
    /// completion and without cloning the scene program.
    ///
    /// # Errors
    ///
    /// Returns Cherenkov's exact recording, rendering, or submission failure.
    #[allow(clippy::too_many_arguments)]
    pub fn render_owned_with_color_space_pipelined(
        &self,
        submission: SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.render_owned_with_color_space_mode(
            submission,
            target,
            target_format,
            output_space,
            headroom,
            preserve_contents,
            false,
            true,
        )
    }

    /// Enqueues one Cherenkov submission onto the FIFO render worker without
    /// waiting for either render-thread submission or GPU completion.
    ///
    /// Intended for intermediate GPU-to-GPU targets (such as offscreen 2D
    /// canvases) that are subsequently sampled on the same FIFO render worker.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::RenderThreadStopped`] if the render thread
    /// has exited.
    #[allow(clippy::too_many_arguments)]
    pub fn render_owned_with_color_space_async(
        &self,
        submission: SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.render_owned_with_color_space_mode(
            submission,
            target,
            target_format,
            output_space,
            headroom,
            preserve_contents,
            false,
            false,
        )
    }

    /// Appends one asynchronous render to the current frame's deferred batch so
    /// multiple tiles in one `WebKit` rendering update share a single Cherenkov
    /// `Engine::render` submission.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::RenderThreadStopped`] if the render thread
    /// has exited.
    #[allow(clippy::too_many_arguments)]
    pub fn render_owned_with_color_space_deferred(
        &self,
        submission: SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.render_owned_with_color_space_deferred_raw(
            submission,
            target,
            target_format,
            output_space,
            headroom,
            preserve_contents,
            0,
        )
    }

    /// Deferred asynchronous render with an optional platform native handle so
    /// macOS can pin the backing `IOSurface` use count until Metal GPU completion.
    ///
    /// # Safety
    ///
    /// On macOS, when `raw_native_handle` is non-zero it must be a valid
    /// `IOSurfaceRef` backing `target`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::RenderThreadStopped`] if the render thread
    /// has exited.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn render_owned_with_color_space_deferred_with_native_handle(
        &self,
        submission: SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
        raw_native_handle: usize,
    ) -> Result<(), RenderRuntimeError> {
        self.render_owned_with_color_space_deferred_raw(
            submission,
            target,
            target_format,
            output_space,
            headroom,
            preserve_contents,
            raw_native_handle,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_owned_with_color_space_deferred_raw(
        &self,
        submission: SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
        raw_native_handle: usize,
    ) -> Result<(), RenderRuntimeError> {
        const MAX_DEFERRED_BATCH: usize = 24;
        #[cfg(not(target_os = "macos"))]
        let _ = raw_native_handle;
        #[cfg(target_os = "macos")]
        let iosurface_use_guard = if raw_native_handle != 0 {
            unsafe { IoSurfaceUseGuard::retain_raw(raw_native_handle) }
        } else {
            None
        };
        self.pending_async_renders.fetch_add(1, Ordering::AcqRel);
        let should_flush = {
            let Ok(mut deferred) = self.deferred_renders.lock() else {
                self.pending_async_renders.fetch_sub(1, Ordering::AcqRel);
                return Err(RenderRuntimeError::RenderThreadStopped);
            };
            deferred.push(QueuedRender {
                submission,
                target_texture: target.texture().clone(),
                target_size: target.size(),
                target_format,
                output_space,
                headroom,
                preserve_contents,
                wait_for_completion: false,
                #[cfg(target_os = "macos")]
                iosurface_use_guard,
                reply: None,
            });
            deferred.len() >= MAX_DEFERRED_BATCH
        };
        if should_flush {
            self.flush_deferred_renders()?;
        }
        Ok(())
    }

    /// Consumes and renders one Cherenkov submission and waits for GPU
    /// completion without cloning the scene program.
    ///
    /// # Errors
    ///
    /// Returns Cherenkov's exact recording, rendering, or completion failure.
    #[allow(clippy::too_many_arguments)]
    pub fn render_owned_with_color_space(
        &self,
        submission: SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.render_owned_with_color_space_mode(
            submission,
            target,
            target_format,
            output_space,
            headroom,
            preserve_contents,
            true,
            true,
        )
    }

    /// Blocks until all previously submitted GPU work on the shared device
    /// has completed.
    ///
    /// # Errors
    ///
    /// Returns the exact wgpu poll or worker-thread failure.
    pub fn wait_for_idle(&self) -> Result<(), RenderRuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::WaitForIdle { reply: reply_tx })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    #[allow(clippy::too_many_arguments)]
    fn render_with_color_space_mode(
        &self,
        submission: &SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
        wait_for_completion: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.render_owned_with_color_space_mode(
            submission.clone(),
            target,
            target_format,
            output_space,
            headroom,
            preserve_contents,
            wait_for_completion,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_owned_with_color_space_mode(
        &self,
        submission: SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
        wait_for_completion: bool,
        wait_for_submit: bool,
    ) -> Result<(), RenderRuntimeError> {
        if wait_for_submit || wait_for_completion {
            let (reply_tx, reply_rx) = mpsc::channel();
            self.send_command(RenderCommand::Render {
                submission,
                target_texture: target.texture().clone(),
                target_size: target.size(),
                target_format,
                output_space,
                headroom,
                preserve_contents,
                wait_for_completion,
                #[cfg(target_os = "macos")]
                iosurface_use_guard: None,
                reply: Some(reply_tx),
            })?;
            reply_rx
                .recv()
                .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
        } else {
            self.pending_async_renders.fetch_add(1, Ordering::AcqRel);
            if let Err(err) = self.send_command(RenderCommand::Render {
                submission,
                target_texture: target.texture().clone(),
                target_size: target.size(),
                target_format,
                output_space,
                headroom,
                preserve_contents,
                wait_for_completion: false,
                #[cfg(target_os = "macos")]
                iosurface_use_guard: None,
                reply: None,
            }) {
                self.pending_async_renders.fetch_sub(1, Ordering::AcqRel);
                return Err(err);
            }
            Ok(())
        }
    }

    /// Waits until all previously enqueued asynchronous renders have completed
    /// GPU execution on macOS (via a lightweight marker `MTLCommandBuffer`
    /// waited off the render thread) or been submitted to the GPU queue on
    /// other platforms.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::RenderThreadStopped`] if the render thread
    /// has exited.
    pub fn wait_for_submitted(&self) -> Result<(), RenderRuntimeError> {
        #[cfg(target_os = "macos")]
        {
            let no_pending = self.pending_async_renders.load(Ordering::Acquire) == 0
                && self
                    .deferred_renders
                    .lock()
                    .is_ok_and(|deferred| deferred.is_empty());
            if no_pending
                && self.gpu_completed_generation.load(Ordering::Acquire)
                    >= self.gpu_submit_generation.load(Ordering::Acquire)
            {
                return Ok(());
            }
            let (reply_tx, reply_rx) = mpsc::channel();
            self.send_command(RenderCommand::WaitForSubmitted { reply: reply_tx })?;
            let token = reply_rx
                .recv()
                .map_err(|_| RenderRuntimeError::RenderThreadStopped)?;
            if let Some((generation, fence)) = token {
                fence.command_buffer.waitUntilCompleted();
                self.gpu_completed_generation
                    .fetch_max(generation, Ordering::AcqRel);
                drop(fence);
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            if self.pending_async_renders.load(Ordering::Acquire) == 0 {
                return Ok(());
            }
            let (reply_tx, reply_rx) = mpsc::channel();
            self.send_command(RenderCommand::WaitForSubmitted { reply: reply_tx })?;
            reply_rx
                .recv()
                .map_err(|_| RenderRuntimeError::RenderThreadStopped)
        }
    }

    /// Converts a native texture to a luminance alpha mask without a CPU
    /// readback.
    ///
    /// # Errors
    ///
    /// Returns the exact device completion failure.
    pub fn convert_to_luminance_mask(
        &self,
        target: &PageTexture,
        target_format: PixelFormat,
    ) -> Result<(), RenderRuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::ConvertToLuminanceMask {
            target_texture: target.texture().clone(),
            target_size: target.size(),
            target_format,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Imports a platform-native page target with writable GPU usage.
    ///
    /// # Safety
    ///
    /// The descriptor must name an image created for shader/render-target
    /// access by a graphics adapter compatible with this runtime.
    ///
    /// # Panics
    ///
    /// Panics when the handle cannot be represented on the selected platform
    /// or the native graphics API rejects the target.
    #[must_use]
    pub unsafe fn import_native_render_target(
        &self,
        image: NativeImageDescriptor,
    ) -> (PageTexture, PixelFormat) {
        let format = image.format();
        #[cfg(target_os = "macos")]
        let target = unsafe {
            self.import_iosurface(
                image.raw_handle() as *mut objc2_io_surface::IOSurfaceRef,
                image.width(),
                image.height(),
                format,
            )
        };
        #[cfg(target_os = "linux")]
        let target = {
            use std::os::fd::{BorrowedFd, RawFd};

            let raw = RawFd::try_from(image.raw_handle())
                .expect("WebCore supplied a DMA-BUF descriptor outside the fd range");
            assert!(raw >= 0, "WebCore supplied a negative DMA-BUF descriptor");
            let descriptor = unsafe { BorrowedFd::borrow_raw(raw) };
            let api = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST;
            let hal = wgpu::TextureUses::RESOURCE
                | wgpu::TextureUses::COPY_SRC
                | wgpu::TextureUses::COPY_DST;
            unsafe {
                import_dma_buf_with_usage(
                    &self.shared.device,
                    descriptor,
                    image.dma_buf_layout(),
                    image.width(),
                    image.height(),
                    format,
                    VulkanTextureUsage { api, hal },
                )
            }
        };
        #[cfg(target_os = "windows")]
        let target = {
            use std::os::windows::io::{BorrowedHandle, RawHandle};
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

            let raw = image.raw_handle() as RawHandle;
            assert!(
                !raw.is_null(),
                "WebCore supplied a null D3D12 target handle"
            );
            let handle = unsafe { BorrowedHandle::borrow_raw(raw) };
            unsafe {
                import_d3d12_shared_texture_with_usage(
                    &self.shared.device,
                    handle,
                    image.width(),
                    image.height(),
                    format,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                )
            }
        };
        #[cfg(target_os = "android")]
        let target = {
            use std::ptr::NonNull;

            let pointer = NonNull::new(image.raw_handle() as *mut _)
                .expect("WebCore supplied a null target AHardwareBuffer");
            let borrowed = unsafe { ndk::hardware_buffer::HardwareBuffer::from_ptr(pointer) };
            unsafe {
                android_hardware_buffer::import_render_target(
                    &self.shared.device,
                    &borrowed,
                    image.width(),
                    image.height(),
                    format,
                )
            }
        };
        (target, format)
    }

    /// Imports an `IOSurface` as a Metal texture in this runtime's wgpu device.
    ///
    /// # Safety
    ///
    /// `surface` must remain a valid `IOSurface` for the lifetime of the
    /// returned texture.
    ///
    /// # Panics
    ///
    /// Panics if `surface` is null or if the underlying `IOSurface` cannot be
    /// wrapped as a Metal texture.
    #[cfg(target_os = "macos")]
    #[must_use]
    pub unsafe fn import_iosurface(
        &self,
        surface: *mut objc2_io_surface::IOSurfaceRef,
        width: NonZeroU32,
        height: NonZeroU32,
        format: PixelFormat,
    ) -> PageTexture {
        let surface_nn = std::ptr::NonNull::new(surface)
            .expect("WebCore supplied a null IOSurface to the Monel renderer");
        let surface_id = unsafe { surface_nn.as_ref().id() };
        let key = (
            surface as usize,
            surface_id,
            width.get(),
            height.get(),
            format,
        );
        if let Ok(mut cache) = self.iosurface_cache.lock()
            && let Some(cached) = cache.get(&key)
        {
            return cached.clone();
        }
        let imported =
            unsafe { import_iosurface(&self.shared.device, surface, width, height, format) };
        if let Ok(mut cache) = self.iosurface_cache.lock() {
            cache.put(key, imported.clone());
        }
        imported
    }

    /// Opens a `D3D12` shared resource and imports it into this runtime's wgpu
    /// device without copying it through system memory.
    ///
    /// # Safety
    ///
    /// `handle` must name a shared `ID3D12Resource` created on an adapter
    /// compatible with this runtime.
    #[cfg(target_os = "windows")]
    #[must_use]
    pub unsafe fn import_d3d12_shared_texture(
        &self,
        handle: std::os::windows::io::BorrowedHandle<'_>,
        width: NonZeroU32,
        height: NonZeroU32,
        format: PixelFormat,
    ) -> PageTexture {
        unsafe {
            import_d3d12_shared_texture_with_usage(
                &self.shared.device,
                handle,
                width,
                height,
                format,
                wgpu::TextureUsages::TEXTURE_BINDING,
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE,
            )
        }
    }

    /// Imports a single-plane DMA-BUF as a sampled Vulkan texture without a
    /// CPU copy.
    ///
    /// # Safety
    ///
    /// The descriptor and explicit plane layout must identify the same
    /// allocation produced by the compatible Vulkan adapter.
    #[cfg(target_os = "linux")]
    #[must_use]
    pub unsafe fn import_dma_buf(
        &self,
        dma_buf: std::os::fd::BorrowedFd<'_>,
        layout: crate::scene::DmaBufLayout,
        width: NonZeroU32,
        height: NonZeroU32,
        format: PixelFormat,
    ) -> PageTexture {
        unsafe {
            import_dma_buf_with_usage(
                &self.shared.device,
                dma_buf,
                layout,
                width,
                height,
                format,
                VulkanTextureUsage {
                    api: wgpu::TextureUsages::TEXTURE_BINDING,
                    hal: wgpu::TextureUses::RESOURCE,
                },
            )
        }
    }

    /// Allocates an exportable linear single-plane Linux Vulkan DMA-BUF image
    /// compatible with [`Self::import_native_render_target`] and
    /// [`Self::import_dma_buf`].
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError::ExternalImage`] when the dimensions are
    /// zero, Vulkan lacks DMA-BUF export extensions, or allocation fails.
    #[cfg(target_os = "linux")]
    pub fn allocate_external_image(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<AllocatedDmaBuf, RenderRuntimeError> {
        let width = NonZeroU32::new(width).ok_or_else(|| {
            RenderRuntimeError::ExternalImage("external image width must be non-zero".to_owned())
        })?;
        let height = NonZeroU32::new(height).ok_or_else(|| {
            RenderRuntimeError::ExternalImage("external image height must be non-zero".to_owned())
        })?;
        allocate_linux_dma_buf(&self.shared.device, width, height, format)
    }

    /// Reads tightly packed pixel bytes (`width * height * bytes_per_pixel`)
    /// from an imported native external image through the GPU queue.
    ///
    /// # Safety
    ///
    /// `image` must describe a live native image compatible with this runtime's
    /// graphics adapter.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] if GPU readback or buffer mapping fails.
    pub unsafe fn readback_external_image(
        &self,
        image: NativeImageDescriptor,
    ) -> Result<Vec<u8>, RenderRuntimeError> {
        let (target, format) = unsafe { self.import_native_render_target(image) };
        let bpp = format.bytes_per_pixel();
        let width = u64::from(target.size().width.get());
        let height = u64::from(target.size().height.get());
        let unpadded_bytes_per_row = width
            .checked_mul(bpp)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| {
                RenderRuntimeError::ExternalImage("readback row stride overflows u32".to_owned())
            })?;
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(alignment) * alignment;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(height)
            .ok_or_else(|| {
                RenderRuntimeError::ExternalImage("readback buffer size overflows u64".to_owned())
            })?;
        let staging = self.shared.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Monel external image readback buffer"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Monel external image readback encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: target.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(target.size().height.get()),
                },
            },
            wgpu::Extent3d {
                width: target.size().width.get(),
                height: target.size().height.get(),
                depth_or_array_layers: 1,
            },
        );
        self.shared.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.shared
            .device
            .poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()
            .map_err(|_| {
                RenderRuntimeError::ExternalImage("readback map callback dropped".to_owned())
            })?
            .map_err(|err| {
                RenderRuntimeError::ExternalImage(format!("buffer map failed: {err}"))
            })?;

        let mapped = slice.get_mapped_range().map_err(|err| {
            RenderRuntimeError::ExternalImage(format!("mapped range unavailable: {err}"))
        })?;
        let unpadded = usize::try_from(unpadded_bytes_per_row).map_err(|_| {
            RenderRuntimeError::ExternalImage("row byte count exceeds usize".to_owned())
        })?;
        let padded = usize::try_from(padded_bytes_per_row).map_err(|_| {
            RenderRuntimeError::ExternalImage("padded row byte count exceeds usize".to_owned())
        })?;
        let rows = usize::try_from(target.size().height.get())
            .map_err(|_| RenderRuntimeError::ExternalImage("row count exceeds usize".to_owned()))?;
        let mut pixels = Vec::with_capacity(unpadded * rows);
        for row in 0..rows {
            let start = row * padded;
            pixels.extend_from_slice(&mapped[start..start + unpadded]);
        }
        drop(mapped);
        staging.unmap();
        Ok(pixels)
    }

    /// Uploads tightly packed pixel bytes (`width * height * bytes_per_pixel`)
    /// into an imported native external image through the GPU queue.
    ///
    /// # Safety
    ///
    /// `image` must describe a live writable native image compatible with this
    /// runtime's graphics adapter.
    ///
    /// # Errors
    ///
    /// Returns [`RenderRuntimeError`] when `bytes.len()` does not match the
    /// descriptor's tightly packed size or GPU submission fails.
    pub unsafe fn upload_external_image(
        &self,
        image: NativeImageDescriptor,
        bytes: &[u8],
    ) -> Result<(), RenderRuntimeError> {
        let (target, format) = unsafe { self.import_native_render_target(image) };
        let bpp = format.bytes_per_pixel();
        let width = u64::from(target.size().width.get());
        let height = u64::from(target.size().height.get());
        let row_bytes = width
            .checked_mul(bpp)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| {
                RenderRuntimeError::ExternalImage("upload row stride overflows u32".to_owned())
            })?;
        let expected_len = usize::try_from(u64::from(row_bytes) * height).map_err(|_| {
            RenderRuntimeError::ExternalImage("upload byte length overflows usize".to_owned())
        })?;
        if bytes.len() != expected_len {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "expected {expected_len} tightly packed pixel bytes for {}x{} {format:?}, got {}",
                target.size().width.get(),
                target.size().height.get(),
                bytes.len(),
            )));
        }
        self.shared.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: target.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(target.size().height.get()),
            },
            wgpu::Extent3d {
                width: target.size().width.get(),
                height: target.size().height.get(),
                depth_or_array_layers: 1,
            },
        );
        self.shared.device.poll(wgpu::PollType::Poll)?;
        Ok(())
    }

    /// Imports one strong `AHardwareBuffer` reference as a sampled Vulkan
    /// texture without a CPU copy.
    ///
    /// # Safety
    ///
    /// `buffer` must have been produced by an adapter compatible with this
    /// runtime.
    #[cfg(target_os = "android")]
    #[must_use]
    pub unsafe fn import_android_hardware_buffer(
        &self,
        buffer: &ndk::hardware_buffer::HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: PixelFormat,
    ) -> PageTexture {
        unsafe {
            android_hardware_buffer::import(&self.shared.device, buffer, width, height, format)
        }
    }
}

const PRIMARY_SURFACE_CACHE_CAPACITY: usize = 64;
const SCRATCH_SURFACE_CACHE_CAPACITY: usize = 16;
const CACHED_IMAGE_MAX_ENTRIES: usize = 8192;
const CACHED_IMAGE_MAX_BYTES: usize = 512 * 1024 * 1024;
const CACHED_IMAGE_MAX_SINGLE_BYTES: usize = 64 * 1024 * 1024;
const CACHED_IMAGE_EVICTED_HISTORY_LIMIT: usize = 65_536;
const VIDEO_IMAGE_ID_MASK: u64 = 0x8000_0000_0000_0000;
const CANVAS_2D_IMAGE_ID_BASE: u64 = 0x2000_0000_0000_0000;
const CANVAS_2D_SLOT_MASK: u64 = 0x0FFF_FFFF_FFFF_FFFF;

const fn canvas_2d_image_id(canvas_id: u64) -> u64 {
    CANVAS_2D_IMAGE_ID_BASE | (canvas_id & CANVAS_2D_SLOT_MASK)
}

struct CachedImageBlit {
    width: u32,
    height: u32,
    source_kind: u32,
    texture: wgpu::Texture,
    bg_linear: wgpu::BindGroup,
    bg_nearest: wgpu::BindGroup,
}

impl CachedImageBlit {
    fn update_pixels(&self, queue: &wgpu::Queue, rgba_bytes: &[u8]) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }
}

enum CachedImageBacking {
    CpuImage(Image<CherenkovRgba8>),
    GpuTexture {
        texture: wgpu::Texture,
        source_kind: u32,
    },
}

struct CachedImageEntry {
    backing: CachedImageBacking,
    bytes: usize,
    blit: Option<CachedImageBlit>,
    pinned: bool,
}

struct CachedImageCache {
    entries: HashMap<u64, CachedImageEntry>,
    order: VecDeque<u64>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    evicted_ids: HashSet<u64>,
    evicted_order: VecDeque<u64>,
    shared_ids: Arc<Mutex<HashSet<u64>>>,
}

impl CachedImageCache {
    fn new(shared_ids: Arc<Mutex<HashSet<u64>>>) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            max_entries: CACHED_IMAGE_MAX_ENTRIES,
            max_bytes: CACHED_IMAGE_MAX_BYTES,
            evicted_ids: HashSet::new(),
            evicted_order: VecDeque::new(),
            shared_ids,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
        self.evicted_ids.clear();
        self.evicted_order.clear();
        if let Ok(mut guard) = self.shared_ids.lock() {
            guard.clear();
        }
    }

    #[cfg(test)]
    fn set_limits(&mut self, max_entries: usize, max_bytes: usize) {
        self.max_entries = max_entries.max(1);
        self.max_bytes = max_bytes.max(1);
    }

    fn record_evicted(&mut self, image_id: u64) {
        if self.evicted_ids.insert(image_id) {
            self.evicted_order.push_back(image_id);
            while self.evicted_ids.len() > CACHED_IMAGE_EVICTED_HISTORY_LIMIT {
                if let Some(oldest) = self.evicted_order.pop_front() {
                    self.evicted_ids.remove(&oldest);
                } else {
                    break;
                }
            }
        }
    }

    fn clear_evicted(&mut self, image_id: u64) {
        if self.evicted_ids.remove(&image_id)
            && let Some(pos) = self.evicted_order.iter().position(|id| *id == image_id)
        {
            self.evicted_order.remove(pos);
        }
    }

    fn was_evicted(&self, image_id: u64) -> bool {
        self.evicted_ids.contains(&image_id)
    }

    fn pop_lru_eviction_candidate(&mut self) -> Option<u64> {
        // Protect pinned GPU textures (e.g. Remote 2D Canvas) and active video
        // slots (`0x8000...`) from LRU eviction while any regular entry remains.
        if let Some(pos) = self.order.iter().position(|id| {
            (*id & VIDEO_IMAGE_ID_MASK) == 0 && !self.entries.get(id).is_some_and(|e| e.pinned)
        }) {
            return self.order.remove(pos);
        }
        if let Some(pos) = self
            .order
            .iter()
            .position(|id| !self.entries.get(id).is_some_and(|e| e.pinned))
        {
            return self.order.remove(pos);
        }
        None
    }

    fn contains(&self, image_id: u64) -> bool {
        self.entries.contains_key(&image_id)
    }

    fn is_gpu_texture(&self, image_id: u64) -> bool {
        matches!(
            self.entries.get(&image_id).map(|entry| &entry.backing),
            Some(CachedImageBacking::GpuTexture { .. })
        )
    }

    fn get_id(&self, image_id: u64) -> Option<ImageId> {
        match self.entries.get(&image_id).map(|entry| &entry.backing) {
            Some(CachedImageBacking::CpuImage(image)) => Some(image.id()),
            _ => None,
        }
    }

    fn get_gpu_texture(&self, image_id: u64) -> Option<(&wgpu::Texture, u32)> {
        match self.entries.get(&image_id).map(|entry| &entry.backing) {
            Some(CachedImageBacking::GpuTexture {
                texture,
                source_kind,
            }) => Some((texture, *source_kind)),
            _ => None,
        }
    }

    fn get_blit(&self, image_id: u64) -> Option<&CachedImageBlit> {
        self.entries
            .get(&image_id)
            .and_then(|entry| entry.blit.as_ref())
    }

    fn register_gpu_texture(
        &mut self,
        device: &wgpu::Device,
        blitter: &ExternalImageBlitter,
        image_id: u64,
        texture: wgpu::Texture,
        format: PixelFormat,
        color_space: ColorSpace,
    ) {
        self.remove(image_id);
        let source_kind = source_kind_for_preserved(format, color_space);
        let blit = matches!(
            (format, color_space),
            (
                PixelFormat::Rgba8 | PixelFormat::Bgra8 | PixelFormat::Bgrx8,
                ColorSpace::Srgb | ColorSpace::DisplayP3
            ) | (PixelFormat::Rgba16F, ColorSpace::LinearDisplayP3)
        )
        .then(|| blitter.create_blit_resource_for_texture(device, texture.clone(), source_kind));
        self.entries.insert(
            image_id,
            CachedImageEntry {
                backing: CachedImageBacking::GpuTexture {
                    texture,
                    source_kind,
                },
                bytes: 0,
                blit,
                pinned: true,
            },
        );
        self.order.push_back(image_id);
        if let Ok(mut guard) = self.shared_ids.lock() {
            guard.insert(image_id);
        }
    }

    fn touch(&mut self, image_id: u64) {
        if self.entries.contains_key(&image_id) {
            if let Some(pos) = self.order.iter().position(|id| *id == image_id) {
                self.order.remove(pos);
            }
            self.order.push_back(image_id);
        }
    }

    fn remove(&mut self, image_id: u64) {
        self.clear_evicted(image_id);
        if let Some(entry) = self.entries.remove(&image_id) {
            self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
            if let Some(pos) = self.order.iter().position(|id| *id == image_id) {
                self.order.remove(pos);
            }
            if let Ok(mut guard) = self.shared_ids.lock() {
                guard.remove(&image_id);
            }
        }
    }

    fn evict_for_budget(&mut self, incoming_bytes: usize) {
        while self.entries.len() >= self.max_entries
            || (self.total_bytes + incoming_bytes > self.max_bytes && !self.order.is_empty())
        {
            if let Some(evicted_id) = self.pop_lru_eviction_candidate()
                && let Some(evicted) = self.entries.remove(&evicted_id)
            {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
                self.record_evicted(evicted_id);
                if let Ok(mut guard) = self.shared_ids.lock() {
                    guard.remove(&evicted_id);
                }
            } else {
                break;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_video_gpu_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        blitter: &ExternalImageBlitter,
        image_id: u64,
        width: u32,
        height: u32,
        pixel_bytes: &[u8],
        texture_format: wgpu::TextureFormat,
    ) {
        if let Some(existing) = self.entries.get_mut(&image_id)
            && existing.blit.as_ref().is_some_and(|b| {
                b.width == width && b.height == height && b.texture.format() == texture_format
            })
        {
            let (texture, source_kind) = {
                let blit = existing.blit.as_ref().expect("checked blit present");
                blit.update_pixels(queue, pixel_bytes);
                (blit.texture.clone(), blit.source_kind)
            };
            existing.backing = CachedImageBacking::GpuTexture {
                texture,
                source_kind,
            };
            self.clear_evicted(image_id);
            self.touch(image_id);
            return;
        }
        self.remove(image_id);
        let byte_len = pixel_bytes.len();
        let blit = blitter.create_cached_blit_resource(
            device,
            queue,
            width,
            height,
            texture_format,
            pixel_bytes,
        );
        let backing = CachedImageBacking::GpuTexture {
            texture: blit.texture.clone(),
            source_kind: blit.source_kind,
        };
        self.evict_for_budget(byte_len);
        self.clear_evicted(image_id);
        self.entries.insert(
            image_id,
            CachedImageEntry {
                backing,
                bytes: byte_len,
                blit: Some(blit),
                pinned: false,
            },
        );
        self.order.push_back(image_id);
        self.total_bytes += byte_len;
        if let Ok(mut guard) = self.shared_ids.lock() {
            guard.insert(image_id);
        }
    }

    fn has_matching_blit(
        &self,
        image_id: u64,
        width: u32,
        height: u32,
        texture_format: wgpu::TextureFormat,
    ) -> bool {
        self.entries.get(&image_id).is_some_and(|existing| {
            existing.blit.as_ref().is_some_and(|b| {
                b.width == width && b.height == height && b.texture.format() == texture_format
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_replace_cpu_in_place(
        &mut self,
        engine: &Engine<Gpu>,
        queue: &wgpu::Queue,
        image_id: u64,
        width: u32,
        height: u32,
        pixel_bytes: Vec<u8>,
        color_space: ImageColorSpace,
        premultiplied: bool,
    ) -> Result<bool, RenderRuntimeError> {
        let existing = self.entries.get_mut(&image_id).expect("checked entry");
        existing
            .blit
            .as_ref()
            .expect("checked blit")
            .update_pixels(queue, &pixel_bytes);
        let mut data = ImageData::<CherenkovRgba8>::new(width, height, pixel_bytes)?;
        data.color_space = color_space;
        data.premultiplied = premultiplied;
        let Ok(image) = engine.image(data) else {
            self.remove(image_id);
            return Ok(false);
        };
        existing.backing = CachedImageBacking::CpuImage(image);
        self.clear_evicted(image_id);
        self.touch(image_id);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        engine: &Engine<Gpu>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        blitter: &ExternalImageBlitter,
        image_id: u64,
        width: u32,
        height: u32,
        pixel_bytes: Vec<u8>,
        texture_format: wgpu::TextureFormat,
        color_space: ImageColorSpace,
        premultiplied: bool,
        replace: bool,
    ) -> Result<bool, RenderRuntimeError> {
        if !replace && self.entries.contains_key(&image_id) {
            self.touch(image_id);
            return Ok(true);
        }
        let limits = engine.image_limits();
        let byte_len = pixel_bytes.len();
        if width == 0 || height == 0 {
            if replace {
                self.remove(image_id);
            }
            return Ok(false);
        }
        if width > limits.max_dimension
            || height > limits.max_dimension
            || byte_len > CACHED_IMAGE_MAX_SINGLE_BYTES
        {
            if replace {
                self.remove(image_id);
            }
            self.record_evicted(image_id);
            return Ok(false);
        }
        let eligible_for_blit = premultiplied
            && matches!(color_space, ImageColorSpace::Srgb)
            && byte_len == (width as usize) * (height as usize) * 4;
        if replace && eligible_for_blit {
            if (image_id & VIDEO_IMAGE_ID_MASK) != 0 {
                self.insert_video_gpu_texture(
                    device,
                    queue,
                    blitter,
                    image_id,
                    width,
                    height,
                    &pixel_bytes,
                    texture_format,
                );
                return Ok(true);
            }
            if self.has_matching_blit(image_id, width, height, texture_format) {
                return self.try_replace_cpu_in_place(
                    engine,
                    queue,
                    image_id,
                    width,
                    height,
                    pixel_bytes,
                    color_space,
                    premultiplied,
                );
            }
        }
        if replace {
            self.remove(image_id);
        }
        let blit = if eligible_for_blit {
            Some(blitter.create_cached_blit_resource(
                device,
                queue,
                width,
                height,
                texture_format,
                &pixel_bytes,
            ))
        } else {
            None
        };
        let mut data = ImageData::<CherenkovRgba8>::new(width, height, pixel_bytes)?;
        data.color_space = color_space;
        data.premultiplied = premultiplied;
        let Ok(image) = engine.image(data) else {
            if let Ok(mut guard) = self.shared_ids.lock() {
                guard.remove(&image_id);
            }
            return Ok(false);
        };
        self.evict_for_budget(byte_len);
        self.clear_evicted(image_id);
        self.entries.insert(
            image_id,
            CachedImageEntry {
                backing: CachedImageBacking::CpuImage(image),
                bytes: byte_len,
                blit,
                pinned: false,
            },
        );
        self.order.push_back(image_id);
        self.total_bytes += byte_len;
        if let Ok(mut guard) = self.shared_ids.lock() {
            guard.insert(image_id);
        }
        Ok(true)
    }
}

type SurfaceCacheKey = (BlendSpace, (u32, u32), usize);

struct SurfaceCache {
    entries: HashMap<SurfaceCacheKey, CachedSurface>,
    order: std::collections::VecDeque<SurfaceCacheKey>,
    capacity: usize,
    wake_tx: mpsc::SyncSender<()>,
    wake_rx: mpsc::Receiver<()>,
}

impl SurfaceCache {
    fn new(capacity: usize) -> Self {
        let (wake_tx, wake_rx) = mpsc::sync_channel(64);
        Self {
            entries: HashMap::new(),
            order: std::collections::VecDeque::new(),
            capacity,
            wake_tx,
            wake_rx,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn drain_wakes(&self) {
        while self.wake_rx.try_recv().is_ok() {}
    }

    fn wait_for_wake(&self) {
        let _ = self
            .wake_rx
            .recv_timeout(std::time::Duration::from_millis(50));
        self.drain_wakes();
    }

    fn acquire(
        &mut self,
        engine: &Engine<Gpu>,
        size: (u32, u32),
        storage_space: BlendSpace,
    ) -> Result<&mut CachedSurface, RenderRuntimeError> {
        self.acquire_slot(engine, size, storage_space, 0)
    }

    fn acquire_slot(
        &mut self,
        engine: &Engine<Gpu>,
        size: (u32, u32),
        storage_space: BlendSpace,
        slot: usize,
    ) -> Result<&mut CachedSurface, RenderRuntimeError> {
        let key = (storage_space, size, slot);
        if self.entries.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|k| *k == key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            return Ok(self
                .entries
                .get_mut(&key)
                .expect("cached surface entry present"));
        }

        while self.entries.len() >= self.capacity {
            if let Some(evict_key) = self.order.pop_front() {
                self.entries.remove(&evict_key);
            } else {
                break;
            }
        }

        let (target, textures) = TextureTarget::new(size);
        let wake_tx = self.wake_tx.clone();
        let surface = engine.surface(target, move || {
            let _ = wake_tx.try_send(());
        })?;
        surface.storage_space(storage_space);
        surface.clear_color(WorkingColor::TRANSPARENT);
        self.entries.insert(
            key,
            CachedSurface {
                surface,
                textures,
                current: None,
                live_root_children: Vec::new(),
                live_layers: Vec::new(),
                live_producers: Vec::new(),
            },
        );
        self.order.push_back(key);
        Ok(self.entries.get_mut(&key).expect("inserted cached surface"))
    }
}

struct CachedSurface {
    surface: Surface<Gpu>,
    textures: mpsc::Receiver<wgpu::Texture>,
    current: Option<wgpu::Texture>,
    live_root_children: Vec<Layer>,
    live_layers: Vec<Layer>,
    live_producers: Vec<GpuProducer<Gpu>>,
}

struct QueuedRender {
    submission: SceneSubmission,
    target_texture: wgpu::Texture,
    target_size: RenderSize,
    target_format: PixelFormat,
    output_space: ColorSpace,
    headroom: f32,
    preserve_contents: bool,
    wait_for_completion: bool,
    #[cfg(target_os = "macos")]
    iosurface_use_guard: Option<IoSurfaceUseGuard>,
    reply: Option<mpsc::Sender<Result<(), RenderRuntimeError>>>,
}

struct BatchedCherenkovItem {
    item: QueuedRender,
    stripped_ops: Option<Vec<SceneOp>>,
    present_mode: PartialPresentMode,
    pre_clear: Option<wgpu::Color>,
    peel_inner_clip: bool,
    peeled_external_prefix: usize,
    src_origin: (u32, u32),
    surface_key: SurfaceCacheKey,
    pure_vector: bool,
}

struct Canvas2DSlot {
    image_id: u64,
    texture: PageTexture,
    format: PixelFormat,
    color_space: ColorSpace,
    has_rendered: bool,
}

const RETAINED_LAYER_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

fn collect_ops_referenced_images(ops: &[SceneOp], out: &mut Vec<u64>) {
    for op in ops {
        match op {
            SceneOp::CachedImage {
                source: CachedImageSource::Live(image_id),
                ..
            } => out.push(*image_id),
            SceneOp::Transform { children, .. }
            | SceneOp::Clip { children, .. }
            | SceneOp::Group { children, .. }
            | SceneOp::ImageMask { children, .. } => {
                collect_ops_referenced_images(children, out);
            }
            _ => {}
        }
    }
}

fn collect_submission_referenced_images(submission: &SceneSubmission) -> Vec<u64> {
    let mut ids = Vec::new();
    collect_ops_referenced_images(&submission.program.ops, &mut ids);
    for filtered in &submission.filtered_images {
        collect_ops_referenced_images(&filtered.program.ops, &mut ids);
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn freeze_canvas(ops: &mut [SceneOp], image_id: u64, snapshot: &CachedImageSource) {
    for op in ops {
        match op {
            SceneOp::CachedImage { source, .. } if matches!(*source, CachedImageSource::Live(id) if id == image_id) =>
            {
                source.clone_from(snapshot);
            }
            SceneOp::Transform { children, .. }
            | SceneOp::Clip { children, .. }
            | SceneOp::Group { children, .. }
            | SceneOp::ImageMask { children, .. } => freeze_canvas(children, image_id, snapshot),
            _ => {}
        }
    }
}

struct RetainedLayerNode {
    properties: RetainedLayerProps,
    animation_epoch: std::time::Instant,
    effective_transform: crate::scene::Transform2d,
    effective_opacity: f32,
    children: Vec<u64>,
    content: RetainedLayerContent,
    referenced_images: Vec<u64>,
    content_dirty: bool,
    cached_texture: Option<PageTexture>,
    cached_blit: Option<CachedImageBlit>,
    cached_size: Option<(u32, u32)>,
    cached_format: Option<wgpu::TextureFormat>,
    cached_bytes: usize,
    last_used_frame: u64,
    /// Transient host-staged scroll delta applied on top of the committed
    /// geometry for an asynchronously scrollable root layer. Updated only via
    /// [`RetainedLayerTree::set_async_scroll`]; never re-rasterizes content.
    async_scroll_delta: [f64; 2],
}

struct RetainedLayerTree {
    viewport_width: u32,
    viewport_height: u32,
    scale: f32,
    root_layers: Vec<u64>,
    nodes: HashMap<u64, RetainedLayerNode>,
    frame_counter: u64,
    cached_bytes: usize,
    max_cache_bytes: usize,
    /// Retained layer currently carrying `async_scroll_delta`, if any.
    async_scroll_layer: Option<u64>,
}

impl Default for RetainedLayerTree {
    fn default() -> Self {
        Self {
            viewport_width: 0,
            viewport_height: 0,
            scale: 1.0,
            root_layers: Vec::new(),
            nodes: HashMap::new(),
            frame_counter: 0,
            cached_bytes: 0,
            max_cache_bytes: RETAINED_LAYER_CACHE_MAX_BYTES,
            async_scroll_layer: None,
        }
    }
}

const fn retained_texture_bytes(width: u32, height: u32, format: wgpu::TextureFormat) -> usize {
    let bpp = match format {
        wgpu::TextureFormat::Rgba16Float => 8,
        _ => 4,
    };
    (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(bpp)
}

impl RetainedLayerTree {
    fn clear(&mut self) {
        self.root_layers.clear();
        self.nodes.clear();
        self.cached_bytes = 0;
        self.async_scroll_layer = None;
    }

    /// Applies a transient host-staged scroll delta to a single retained layer,
    /// resetting any delta carried by a previous layer. Returns `true` when a
    /// live node's effective offset changed.
    fn set_async_scroll(&mut self, grant: Option<(u64, [f64; 2])>) -> bool {
        let mut changed = false;
        if let Some(previous_id) = self.async_scroll_layer
            && grant.map(|(id, _)| id) != Some(previous_id)
            && let Some(node) = self.nodes.get_mut(&previous_id)
            && node.async_scroll_delta != [0.0, 0.0]
        {
            node.async_scroll_delta = [0.0, 0.0];
            changed = true;
        }
        self.async_scroll_layer = grant.map(|(id, _)| id);
        if let Some((layer_id, delta)) = grant
            && let Some(node) = self.nodes.get_mut(&layer_id)
            && node.async_scroll_delta.map(f64::to_bits) != delta.map(f64::to_bits)
        {
            node.async_scroll_delta = delta;
            changed = true;
        }
        changed
    }

    fn clear_node_cached_texture(&mut self, layer_id: u64) {
        if let Some(node) = self.nodes.get_mut(&layer_id) {
            self.cached_bytes = self.cached_bytes.saturating_sub(node.cached_bytes);
            node.cached_texture = None;
            node.cached_blit = None;
            node.cached_size = None;
            node.cached_format = None;
            node.cached_bytes = 0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn set_node_cached_texture(
        &mut self,
        layer_id: u64,
        texture: PageTexture,
        blit: CachedImageBlit,
        size: (u32, u32),
        format: wgpu::TextureFormat,
        bytes: usize,
        current_frame: u64,
    ) {
        if let Some(node) = self.nodes.get_mut(&layer_id) {
            self.cached_bytes = self.cached_bytes.saturating_sub(node.cached_bytes);
            node.cached_texture = Some(texture);
            node.cached_blit = Some(blit);
            node.cached_size = Some(size);
            node.cached_format = Some(format);
            node.cached_bytes = bytes;
            node.content_dirty = false;
            node.last_used_frame = current_frame;
            self.cached_bytes = self.cached_bytes.saturating_add(bytes);
        }
    }

    fn evict_over_budget(&mut self, current_frame: u64) {
        while self.cached_bytes > self.max_cache_bytes {
            let victim = self
                .nodes
                .iter()
                .filter(|(_, node)| {
                    node.cached_texture.is_some() && node.last_used_frame < current_frame
                })
                .min_by_key(|(id, node)| (node.last_used_frame, **id))
                .map(|(id, _)| *id);
            let Some(victim_id) = victim else {
                break;
            };
            self.clear_node_cached_texture(victim_id);
        }
    }

    fn invalidate_layers_referencing_image(&mut self, image_id: u64) {
        for node in self.nodes.values_mut() {
            if node.referenced_images.binary_search(&image_id).is_ok() {
                node.content_dirty = true;
            }
        }
    }

    fn advance_animations(&mut self, now: std::time::Instant) -> bool {
        let mut any_running = false;
        for node in self.nodes.values_mut() {
            if node.properties.animations.is_empty() {
                node.effective_transform = node.properties.transform;
                node.effective_opacity = if node.properties.opacity.is_finite() {
                    node.properties.opacity.clamp(0.0, 1.0)
                } else {
                    1.0
                };
            } else {
                let delta_s = now
                    .saturating_duration_since(node.animation_epoch)
                    .as_secs_f64();
                let (tf, op, running) = node.properties.evaluate_animations(delta_s);
                node.effective_transform = tf;
                node.effective_opacity = op;
                if running {
                    any_running = true;
                }
            }
        }
        any_running
    }

    #[allow(clippy::too_many_lines)]
    fn apply_commit(&mut self, commit: RetainedLayerCommit) -> bool {
        let now = std::time::Instant::now();
        self.viewport_width = commit.viewport_width;
        self.viewport_height = commit.viewport_height;
        self.scale = commit.scale;
        self.root_layers = commit.root_layers;

        for op in commit.mutations {
            match op {
                RetainedLayerOp::Create {
                    layer_id,
                    parent_id,
                    properties,
                } => {
                    let (effective_transform, effective_opacity, _) =
                        properties.evaluate_animations(0.0);
                    if let Some(previous) = self.nodes.insert(
                        layer_id,
                        RetainedLayerNode {
                            properties,
                            animation_epoch: now,
                            effective_transform,
                            effective_opacity,
                            children: Vec::new(),
                            content: RetainedLayerContent::None,
                            referenced_images: Vec::new(),
                            content_dirty: false,
                            cached_texture: None,
                            cached_blit: None,
                            cached_size: None,
                            cached_format: None,
                            cached_bytes: 0,
                            last_used_frame: 0,
                            async_scroll_delta: [0.0, 0.0],
                        },
                    ) {
                        self.cached_bytes = self.cached_bytes.saturating_sub(previous.cached_bytes);
                    }
                    if let Some(pid) = parent_id
                        && let Some(parent) = self.nodes.get_mut(&pid)
                        && !parent.children.contains(&layer_id)
                    {
                        parent.children.push(layer_id);
                    }
                }
                RetainedLayerOp::SetChildren {
                    parent_id,
                    children,
                } => {
                    if let Some(parent) = self.nodes.get_mut(&parent_id) {
                        parent.children = children;
                    }
                }
                RetainedLayerOp::UpdateProperties {
                    layer_id,
                    properties,
                } => {
                    // Updating transform/scroll/opacity/clip never invalidates cached rasterized content.
                    if let Some(node) = self.nodes.get_mut(&layer_id) {
                        let (effective_transform, effective_opacity, _) =
                            properties.evaluate_animations(0.0);
                        node.properties = properties;
                        node.animation_epoch = now;
                        node.effective_transform = effective_transform;
                        node.effective_opacity = effective_opacity;
                    }
                }
                RetainedLayerOp::UpdateContent { layer_id, content } => {
                    if let Some(node) = self.nodes.get_mut(&layer_id) {
                        let referenced_images = match &content {
                            RetainedLayerContent::Picture { submission, .. } => {
                                collect_submission_referenced_images(submission)
                            }
                            RetainedLayerContent::None
                            | RetainedLayerContent::ExternalSlot { .. } => Vec::new(),
                        };
                        let is_picture = matches!(content, RetainedLayerContent::Picture { .. });
                        node.content = content;
                        node.referenced_images = referenced_images;
                        node.content_dirty = is_picture;
                        if !is_picture {
                            self.cached_bytes = self.cached_bytes.saturating_sub(node.cached_bytes);
                            node.cached_texture = None;
                            node.cached_blit = None;
                            node.cached_size = None;
                            node.cached_format = None;
                            node.cached_bytes = 0;
                        }
                    }
                }
                RetainedLayerOp::Destroy { layer_id } => {
                    if let Some(removed) = self.nodes.remove(&layer_id) {
                        self.cached_bytes = self.cached_bytes.saturating_sub(removed.cached_bytes);
                    }
                    if self.async_scroll_layer == Some(layer_id) {
                        self.async_scroll_layer = None;
                    }
                    self.root_layers.retain(|id| *id != layer_id);
                    for node in self.nodes.values_mut() {
                        node.children.retain(|id| *id != layer_id);
                    }
                }
            }
        }
        // A recreated or destroyed scroll layer can no longer carry its delta.
        if let Some(layer_id) = self.async_scroll_layer
            && !self.nodes.contains_key(&layer_id)
        {
            self.async_scroll_layer = None;
        }
        self.advance_animations(now)
    }
}

struct RenderWorker {
    shared: SharedDevice,
    engine: Engine<Gpu>,
    presenter: Presenter,
    fonts: HashMap<u64, Font>,
    rejected_fonts: HashSet<u64>,
    cached_images: CachedImageCache,
    canvas_slots: HashMap<u64, Canvas2DSlot>,
    retained_layers: RetainedLayerTree,
    retained_rasterize_count: u64,
    #[cfg(test)]
    retained_direct_blit_count: u64,
    #[cfg(test)]
    force_cherenkov_retained: bool,
    blur_filters: HashMap<u32, Filter>,
    primary_surfaces: SurfaceCache,
    scratch_surfaces: SurfaceCache,
    external_sampler: Arc<ExternalSamplePipeline>,
    plus_darker: PlusDarkerPass,
    luminance_mask: TextureConverter,
    gaussian_blur: GaussianBlur,
    drop_shadow: DropShadowCompositor,
    color_matrix: ColorMatrixFilter,
    component_transfer: ComponentTransferFilter,
    svg_filter: SvgFilterKernel,
    convolve_matrix: ConvolveMatrixFilter,
    turbulence: TurbulenceKernel,
    lighting: LightingKernel,
    image_filter: ImageFilterKernel,
    filter_bounds: ParameterizedUnaryFilter,
    presenters: PresentationPipelines,
    partial_presenter: PartialBlitPresenter,
    external_blitter: ExternalImageBlitter,
    analytic_blitter: AnalyticPrimitiveBlitter,
    path_mask_blitter: PathMaskBlitter,
    analytic_scratch: Vec<AnalyticPrimInstance>,
    sdr_direct_scratch: Option<(PageTexture, CachedImageBlit)>,
    pending_async_renders: Arc<AtomicUsize>,
    has_active_animations: Arc<AtomicBool>,
    #[cfg(target_os = "macos")]
    gpu_submit_generation: Arc<AtomicU64>,
    #[cfg(target_os = "macos")]
    gpu_completed_generation: Arc<AtomicU64>,
    #[cfg(target_os = "macos")]
    last_submitted_gen: u64,
    #[cfg(target_os = "macos")]
    last_fenced_gen: u64,
    #[cfg(target_os = "macos")]
    pending_iosurface_guards: Vec<IoSurfaceUseGuard>,
    #[cfg(target_os = "macos")]
    in_flight_fences: VecDeque<(u64, Arc<MetalFenceToken>)>,
}

struct PresentationPipelines {
    rgba: TextureConverter,
    bgra: Option<TextureConverter>,
    bgrx: Option<TextureConverter>,
}

impl PresentationPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let has_bgra_storage = device
            .features()
            .contains(wgpu::Features::BGRA8UNORM_STORAGE);
        Self {
            rgba: TextureConverter::new(
                device,
                "Monel RGBA presenter",
                wgpu::TextureFormat::Rgba8Unorm,
                include_str!("shaders/present_rgba_iosurface.wgsl"),
            ),
            bgra: has_bgra_storage.then(|| {
                TextureConverter::new(
                    device,
                    "Monel BGRA presenter",
                    wgpu::TextureFormat::Bgra8Unorm,
                    include_str!("shaders/present_iosurface.wgsl"),
                )
            }),
            bgrx: has_bgra_storage.then(|| {
                TextureConverter::new(
                    device,
                    "Monel opaque BGRX presenter",
                    wgpu::TextureFormat::Bgra8Unorm,
                    include_str!("shaders/present_opaque_iosurface.wgsl"),
                )
            }),
        }
    }
}

impl RenderWorker {
    fn new(
        shared: SharedDevice,
        cached_image_ids: Arc<Mutex<HashSet<u64>>>,
        pending_async_renders: Arc<AtomicUsize>,
        has_active_animations: Arc<AtomicBool>,
        #[cfg(target_os = "macos")] gpu_submit_generation: Arc<AtomicU64>,
        #[cfg(target_os = "macos")] gpu_completed_generation: Arc<AtomicU64>,
    ) -> Result<Self, RenderRuntimeError> {
        let engine = Engine::<Gpu>::new(GpuConfig {
            device: Some(shared.clone()),
            ..Default::default()
        })?;
        let delivery = shader_delivery(shared.adapter.get_info().backend, &shared.device)?;
        let presenter = Presenter::new(&shared.device, delivery);
        let device = &shared.device;
        let external_sampler = Arc::new(ExternalSamplePipeline::new(device));
        let plus_darker = PlusDarkerPass::new(device);
        let luminance_mask = TextureConverter::new(
            device,
            "Monel luminance mask converter",
            wgpu::TextureFormat::Rgba8Unorm,
            include_str!("shaders/luminance_mask.wgsl"),
        );
        let presenters = PresentationPipelines::new(device);
        let partial_presenter = PartialBlitPresenter::new(device);
        let external_blitter = ExternalImageBlitter::new(device, &shared.queue);
        let analytic_blitter = AnalyticPrimitiveBlitter::new(device);
        let path_mask_blitter = PathMaskBlitter::new(device);
        Ok(Self {
            gaussian_blur: GaussianBlur::new(device),
            drop_shadow: DropShadowCompositor::new(device),
            color_matrix: ColorMatrixFilter::new(device),
            component_transfer: ComponentTransferFilter::new(device),
            svg_filter: SvgFilterKernel::new(device),
            convolve_matrix: ConvolveMatrixFilter::new(device),
            turbulence: TurbulenceKernel::new(device),
            lighting: LightingKernel::new(device),
            image_filter: ImageFilterKernel::new(device),
            filter_bounds: ParameterizedUnaryFilter::new(
                device,
                "Monel filter bounds",
                wgpu::BufferBindingType::Uniform,
                wgpu::BufferUsages::UNIFORM,
                include_str!("shaders/filter_bounds.wgsl"),
            ),
            shared,
            engine,
            presenter,
            fonts: HashMap::new(),
            rejected_fonts: HashSet::new(),
            cached_images: CachedImageCache::new(cached_image_ids),
            canvas_slots: HashMap::new(),
            retained_layers: RetainedLayerTree::default(),
            retained_rasterize_count: 0,
            #[cfg(test)]
            retained_direct_blit_count: 0,
            #[cfg(test)]
            force_cherenkov_retained: false,
            blur_filters: HashMap::new(),
            primary_surfaces: SurfaceCache::new(PRIMARY_SURFACE_CACHE_CAPACITY),
            scratch_surfaces: SurfaceCache::new(SCRATCH_SURFACE_CACHE_CAPACITY),
            external_sampler,
            plus_darker,
            luminance_mask,
            presenters,
            partial_presenter,
            external_blitter,
            analytic_blitter,
            path_mask_blitter,
            analytic_scratch: Vec::new(),
            sdr_direct_scratch: None,
            pending_async_renders,
            has_active_animations,
            #[cfg(target_os = "macos")]
            gpu_submit_generation,
            #[cfg(target_os = "macos")]
            gpu_completed_generation,
            #[cfg(target_os = "macos")]
            last_submitted_gen: 0,
            #[cfg(target_os = "macos")]
            last_fenced_gen: 0,
            #[cfg(target_os = "macos")]
            pending_iosurface_guards: Vec::new(),
            #[cfg(target_os = "macos")]
            in_flight_fences: VecDeque::new(),
        })
    }

    #[cfg(target_os = "macos")]
    fn reap_completed_metal_fences(&mut self) {
        use objc2_metal::MTLCommandBufferStatus;

        while let Some((generation, fence)) = self.in_flight_fences.front() {
            let status = fence.command_buffer.status();
            if matches!(
                status,
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            ) {
                let completed_gen = *generation;
                self.in_flight_fences.pop_front();
                self.gpu_completed_generation
                    .fetch_max(completed_gen, Ordering::AcqRel);
            } else {
                break;
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn note_metal_gpu_submission(&mut self) {
        self.last_submitted_gen = self.last_submitted_gen.wrapping_add(1).max(1);
        self.gpu_submit_generation
            .store(self.last_submitted_gen, Ordering::Release);
    }

    #[cfg(target_os = "macos")]
    fn commit_metal_fence(&mut self) -> WaitForSubmittedPayload {
        use objc2_metal::MTLCommandQueue;
        use wgpu_hal::api::Metal;

        self.reap_completed_metal_fences();
        if self.last_submitted_gen > self.last_fenced_gen
            || !self.pending_iosurface_guards.is_empty()
        {
            if self.last_submitted_gen <= self.last_fenced_gen {
                self.note_metal_gpu_submission();
            }
            let generation = self.last_submitted_gen;
            let hal_queue = unsafe { self.shared.queue.as_hal::<Metal>() }
                .expect("Monel macOS rendering requires the wgpu Metal queue");
            let command_buffer = hal_queue
                .as_raw()
                .commandBuffer()
                .expect("Metal refused to create the Monel completion marker command buffer");
            command_buffer.commit();
            let token = Arc::new(MetalFenceToken {
                command_buffer,
                _guards: std::mem::take(&mut self.pending_iosurface_guards),
            });
            self.in_flight_fences
                .push_back((generation, Arc::clone(&token)));
            self.last_fenced_gen = generation;
            return Some((generation, token));
        }
        self.in_flight_fences.back().cloned()
    }

    #[cfg(target_os = "macos")]
    fn finish_wait_submitted_replies(
        &mut self,
        replies: Vec<mpsc::Sender<WaitForSubmittedPayload>>,
    ) {
        if replies.is_empty() {
            if !self.pending_iosurface_guards.is_empty() {
                let _ = self.commit_metal_fence();
            }
            return;
        }
        let fence = self.commit_metal_fence();
        for reply in replies {
            let _ = reply.send(fence.clone());
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn finish_wait_submitted_replies(replies: Vec<mpsc::Sender<WaitForSubmittedPayload>>) {
        for reply in replies {
            let _ = reply.send(());
        }
    }

    #[allow(clippy::too_many_lines)]
    fn run(&mut self, rx: &mpsc::Receiver<RenderCommand>) {
        let mut pending: Option<RenderCommand> = None;
        loop {
            let command = match pending.take() {
                Some(cmd) => cmd,
                None => match rx.recv() {
                    Ok(cmd) => cmd,
                    Err(_) => break,
                },
            };
            match command {
                RenderCommand::RegisterFont {
                    font_id,
                    data,
                    face_index,
                } => match self
                    .engine
                    .font(FontSource::bytes(data).with_index(face_index))
                {
                    Ok(font) => {
                        self.rejected_fonts.remove(&font_id);
                        self.fonts.insert(font_id, font);
                    }
                    Err(error) => {
                        self.fonts.remove(&font_id);
                        self.rejected_fonts.insert(font_id);
                        tracing::error!(font_id, "Monel async font registration failed: {error}");
                    }
                },
                RenderCommand::MarkFontRejected { font_id } => {
                    self.fonts.remove(&font_id);
                    self.rejected_fonts.insert(font_id);
                }
                RenderCommand::UnregisterFont { font_id } => {
                    self.fonts.remove(&font_id);
                    self.rejected_fonts.remove(&font_id);
                }
                RenderCommand::RegisterCachedImage {
                    image_id,
                    width,
                    height,
                    pixel_bytes,
                    texture_format,
                    color_space,
                    premultiplied,
                    replace,
                } => {
                    if let Err(error) = self.cached_images.insert(
                        &self.engine,
                        &self.shared.device,
                        &self.shared.queue,
                        &self.external_blitter,
                        image_id,
                        width,
                        height,
                        pixel_bytes,
                        texture_format,
                        color_space,
                        premultiplied,
                        replace,
                    ) {
                        tracing::error!("Monel async cached image registration failed: {error}");
                    }
                    self.retained_layers
                        .invalidate_layers_referencing_image(image_id);
                }
                RenderCommand::UnregisterCachedImage { image_id } => {
                    self.cached_images.remove(image_id);
                    self.retained_layers
                        .invalidate_layers_referencing_image(image_id);
                }
                RenderCommand::MarkCachedImageEvicted { image_id } => {
                    self.cached_images.record_evicted(image_id);
                }
                #[cfg(test)]
                RenderCommand::SetCachedImageLimitsForTest {
                    max_entries,
                    max_bytes,
                } => {
                    self.cached_images.set_limits(max_entries, max_bytes);
                }
                #[cfg(test)]
                RenderCommand::GetCachedImageBackingForTest { image_id, reply } => {
                    let info = self.cached_images.entries.get(&image_id).map(|entry| {
                        let is_gpu = matches!(entry.backing, CachedImageBacking::GpuTexture { .. });
                        let fmt = entry.blit.as_ref().map(|b| b.texture.format());
                        (is_gpu, fmt)
                    });
                    let _ = reply.send(info);
                }
                RenderCommand::UnregisterExternalTarget { raw_handle } => {
                    self.external_blitter.evict_raw_handle(raw_handle);
                }
                RenderCommand::Render {
                    submission,
                    target_texture,
                    target_size,
                    target_format,
                    output_space,
                    headroom,
                    preserve_contents,
                    wait_for_completion,
                    #[cfg(target_os = "macos")]
                    iosurface_use_guard,
                    reply,
                } => {
                    let mut batch = vec![QueuedRender {
                        submission,
                        target_texture,
                        target_size,
                        target_format,
                        output_space,
                        headroom,
                        preserve_contents,
                        wait_for_completion,
                        #[cfg(target_os = "macos")]
                        iosurface_use_guard,
                        reply,
                    }];
                    let mut wait_submitted_replies = Vec::new();
                    while batch.len() < 32 {
                        match rx.try_recv() {
                            Ok(RenderCommand::Render {
                                submission,
                                target_texture,
                                target_size,
                                target_format,
                                output_space,
                                headroom,
                                preserve_contents,
                                wait_for_completion,
                                #[cfg(target_os = "macos")]
                                iosurface_use_guard,
                                reply,
                            }) => {
                                batch.push(QueuedRender {
                                    submission,
                                    target_texture,
                                    target_size,
                                    target_format,
                                    output_space,
                                    headroom,
                                    preserve_contents,
                                    wait_for_completion,
                                    #[cfg(target_os = "macos")]
                                    iosurface_use_guard,
                                    reply,
                                });
                            }
                            Ok(RenderCommand::RenderBatch { items }) => {
                                batch.extend(items);
                            }
                            Ok(RenderCommand::WaitForSubmitted { reply }) => {
                                wait_submitted_replies.push(reply);
                            }
                            Ok(other) => {
                                pending = Some(other);
                                break;
                            }
                            Err(_) => break,
                        }
                    }
                    self.execute_render_batch(batch);
                    #[cfg(target_os = "macos")]
                    self.finish_wait_submitted_replies(wait_submitted_replies);
                    #[cfg(not(target_os = "macos"))]
                    Self::finish_wait_submitted_replies(wait_submitted_replies);
                }
                RenderCommand::RenderBatch { mut items } => {
                    let mut wait_submitted_replies = Vec::new();
                    while items.len() < 32 {
                        match rx.try_recv() {
                            Ok(RenderCommand::Render {
                                submission,
                                target_texture,
                                target_size,
                                target_format,
                                output_space,
                                headroom,
                                preserve_contents,
                                wait_for_completion,
                                #[cfg(target_os = "macos")]
                                iosurface_use_guard,
                                reply,
                            }) => {
                                items.push(QueuedRender {
                                    submission,
                                    target_texture,
                                    target_size,
                                    target_format,
                                    output_space,
                                    headroom,
                                    preserve_contents,
                                    wait_for_completion,
                                    #[cfg(target_os = "macos")]
                                    iosurface_use_guard,
                                    reply,
                                });
                            }
                            Ok(RenderCommand::RenderBatch { items: more }) => {
                                items.extend(more);
                            }
                            Ok(RenderCommand::WaitForSubmitted { reply }) => {
                                wait_submitted_replies.push(reply);
                            }
                            Ok(other) => {
                                pending = Some(other);
                                break;
                            }
                            Err(_) => break,
                        }
                    }
                    self.execute_render_batch(items);
                    #[cfg(target_os = "macos")]
                    self.finish_wait_submitted_replies(wait_submitted_replies);
                    #[cfg(not(target_os = "macos"))]
                    Self::finish_wait_submitted_replies(wait_submitted_replies);
                }
                RenderCommand::WaitForSubmitted { reply } => {
                    #[cfg(target_os = "macos")]
                    {
                        let fence = self.commit_metal_fence();
                        let _ = reply.send(fence);
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        let _ = reply.send(());
                    }
                }
                RenderCommand::WaitForIdle { reply } => {
                    let result = self
                        .shared
                        .device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .map(|_| ())
                        .map_err(RenderRuntimeError::from);
                    #[cfg(target_os = "macos")]
                    {
                        self.pending_iosurface_guards.clear();
                        self.in_flight_fences.clear();
                        self.last_fenced_gen = self.last_submitted_gen;
                        self.gpu_completed_generation
                            .fetch_max(self.last_submitted_gen, Ordering::AcqRel);
                    }
                    let _ = reply.send(result);
                }
                RenderCommand::ConvertToLuminanceMask {
                    target_texture,
                    target_size,
                    target_format,
                    reply,
                } => {
                    let result =
                        self.convert_to_luminance_mask(&target_texture, target_size, target_format);
                    let _ = reply.send(result);
                }
                RenderCommand::CreateCanvas2D {
                    canvas_id,
                    width,
                    height,
                    format,
                    color_space,
                    reply,
                } => {
                    let result =
                        self.handle_create_canvas_2d(canvas_id, width, height, format, color_space);
                    let _ = reply.send(result);
                }
                RenderCommand::CommitCanvas2DOps {
                    canvas_id,
                    submission,
                    reset,
                    reply,
                } => {
                    let result = self.handle_commit_canvas_2d_ops(canvas_id, &submission, reset);
                    if let Some(tx) = reply {
                        let _ = tx.send(result);
                    } else if let Err(err) = result {
                        tracing::warn!(
                            canvas_id,
                            error = %err,
                            "async commit_canvas_2d_ops failed"
                        );
                    }
                }
                RenderCommand::PutCanvas2DPixels {
                    canvas_id,
                    x,
                    y,
                    width,
                    height,
                    pixels,
                    format,
                    premultiplied,
                    reply,
                } => {
                    let result = self.handle_put_canvas_2d_pixels(
                        canvas_id,
                        x,
                        y,
                        width,
                        height,
                        pixels,
                        format,
                        premultiplied,
                    );
                    if let Some(tx) = reply {
                        let _ = tx.send(result);
                    } else if let Err(err) = result {
                        tracing::warn!(
                            canvas_id,
                            error = %err,
                            "async put_canvas_2d_pixels failed"
                        );
                    }
                }
                RenderCommand::ReadbackCanvas2D {
                    canvas_id,
                    x,
                    y,
                    width,
                    height,
                    format,
                    unpremultiplied,
                    reply,
                } => {
                    let result = self.handle_readback_canvas_2d(
                        canvas_id,
                        x,
                        y,
                        width,
                        height,
                        format,
                        unpremultiplied,
                    );
                    let _ = reply.send(result);
                }
                RenderCommand::DestroyCanvas2D { canvas_id } => {
                    self.handle_destroy_canvas_2d(canvas_id);
                }
                RenderCommand::ApplyRetainedLayerCommit { commit, reply } => {
                    let active = self.retained_layers.apply_commit(commit);
                    self.has_active_animations.store(active, Ordering::Release);
                    if let Some(tx) = reply {
                        let _ = tx.send(Ok(()));
                    }
                }
                RenderCommand::RenderRetainedLayers {
                    target_texture,
                    target_size,
                    target_format,
                    output_space,
                    scale,
                    reply,
                } => {
                    let result = self.handle_render_retained_layers(
                        &target_texture,
                        target_size,
                        target_format,
                        output_space,
                        scale,
                    );
                    let _ = reply.send(result);
                }
                RenderCommand::ClearRetainedLayers => {
                    self.retained_layers.clear();
                    self.has_active_animations.store(false, Ordering::Release);
                }
                RenderCommand::SetRetainedScroll { grant } => {
                    self.retained_layers.set_async_scroll(grant);
                }
                #[cfg(test)]
                RenderCommand::GetRetainedRasterizeCountForTest { reply } => {
                    let _ = reply.send(self.retained_rasterize_count);
                }
                #[cfg(test)]
                RenderCommand::GetRetainedDirectBlitCountForTest { reply } => {
                    let _ = reply.send(self.retained_direct_blit_count);
                }
                #[cfg(test)]
                RenderCommand::SetForceCherenkovRetainedForTest { force } => {
                    self.force_cherenkov_retained = force;
                }
                #[cfg(test)]
                RenderCommand::SetRetainedLayerCacheMaxBytesForTest { max_bytes } => {
                    self.retained_layers.max_cache_bytes = max_bytes;
                }
                #[cfg(test)]
                RenderCommand::GetRetainedLayerCachedBytesForTest { reply } => {
                    let _ = reply.send(self.retained_layers.cached_bytes);
                }
                RenderCommand::Shutdown => break,
            }
        }
    }

    fn finish_render_reply(
        &self,
        reply: Option<mpsc::Sender<Result<(), RenderRuntimeError>>>,
        result: Result<(), RenderRuntimeError>,
    ) {
        if let Some(reply) = reply {
            let _ = reply.send(result);
        } else {
            self.pending_async_renders.fetch_sub(1, Ordering::AcqRel);
            if let Err(error) = result {
                tracing::error!("Monel async render failed: {error}");
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn execute_render_batch(&mut self, mut batch: Vec<QueuedRender>) {
        #[cfg(target_os = "macos")]
        self.reap_completed_metal_fences();

        if batch.len() > 1 {
            // Drop earlier renders targeting the same surface when a later item
            // in the same coalesced batch completely overwrites that target and
            // no intervening item samples an external image.
            let mut drop_flags = vec![false; batch.len()];
            for i in 0..batch.len() {
                if batch[i].wait_for_completion {
                    continue;
                }
                #[cfg(target_os = "macos")]
                let target_iosurface_id = batch[i]
                    .iosurface_use_guard
                    .as_ref()
                    .map(IoSurfaceUseGuard::surface_id);
                for j in (i + 1)..batch.len() {
                    let reads_earlier_target = {
                        #[cfg(target_os = "macos")]
                        {
                            target_iosurface_id.map_or_else(
                                || ops_reference_external_image(&batch[j].submission.program.ops),
                                |id| {
                                    ops_reference_iosurface_id(
                                        &batch[j].submission.program.ops,
                                        &[id],
                                    )
                                },
                            )
                        }
                        #[cfg(not(target_os = "macos"))]
                        {
                            ops_reference_external_image(&batch[j].submission.program.ops)
                        }
                    };
                    if reads_earlier_target {
                        break;
                    }
                    if batch[j].target_texture == batch[i].target_texture {
                        let overwrites = !batch[j].preserve_contents
                            || matches!(
                                analyze_program_overwrite(
                                    &batch[j].submission.program.ops,
                                    batch[j].target_size,
                                ),
                                ProgramOverwrite::LeadingFullClear
                                    | ProgramOverwrite::FullOpaqueFill
                            );
                        if overwrites {
                            drop_flags[i] = true;
                            break;
                        }
                    }
                }
            }
            if drop_flags.iter().any(|&d| d) {
                let mut kept = Vec::with_capacity(batch.len());
                for (item, dropped) in batch.into_iter().zip(drop_flags) {
                    if dropped {
                        self.finish_render_reply(item.reply, Ok(()));
                    } else {
                        kept.push(item);
                    }
                }
                batch = kept;
            }
        }

        let mut cherenkov_group: Vec<BatchedCherenkovItem> = Vec::new();
        let mut group_slot_counts: HashMap<(BlendSpace, (u32, u32)), usize> = HashMap::new();

        for item in batch {
            let storage_space = if item.target_format.is_hdr_or_wide()
                || !matches!(item.output_space, ColorSpace::Srgb)
            {
                BlendSpace::Linear
            } else {
                BlendSpace::SrgbEncoded
            };
            let target_already_in_group = cherenkov_group
                .iter()
                .any(|existing| existing.item.target_texture == item.target_texture);
            let reads_queued_target =
                ops_conflict_with_cherenkov_group(&item.submission.program.ops, &cherenkov_group);
            let supports_partial_present =
                matches!(item.output_space, ColorSpace::Srgb | ColorSpace::DisplayP3)
                    && item
                        .target_texture
                        .usage()
                        .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
                    && matches!(
                        (item.target_format, item.target_texture.format()),
                        (
                            PixelFormat::Bgra8 | PixelFormat::Bgrx8,
                            wgpu::TextureFormat::Bgra8Unorm
                        ) | (PixelFormat::Rgba8, wgpu::TextureFormat::Rgba8Unorm)
                    );

            // Try the direct GPU blitter first for independent targets without
            // breaking the pending Cherenkov multi-surface batch. If direct
            // extraction declines (e.g. multi-dirty-rect or non-direct clip),
            // let the tile join `cherenkov_group` seamlessly.
            if !target_already_in_group
                && !reads_queued_target
                && item.submission.filtered_images.is_empty()
                && supports_partial_present
                && has_direct_eligible_work(
                    &item.submission.program.ops,
                    item.output_space,
                    &self.cached_images,
                )
            {
                match self.try_render_direct_srgb_chunked(
                    &item.submission.program.ops,
                    &item.target_texture,
                    item.target_size,
                    item.target_format,
                    item.output_space,
                    item.preserve_contents,
                ) {
                    Ok(true) => {
                        let poll_res = if item.wait_for_completion {
                            self.shared
                                .device
                                .poll(wgpu::PollType::wait_indefinitely())
                                .map(|_| ())
                                .map_err(RenderRuntimeError::from)
                        } else {
                            #[cfg(target_os = "macos")]
                            {
                                if let Some(guard) = item.iosurface_use_guard {
                                    self.pending_iosurface_guards.push(guard);
                                }
                                self.note_metal_gpu_submission();
                            }
                            self.shared
                                .device
                                .poll(wgpu::PollType::Poll)
                                .map(|_| ())
                                .map_err(RenderRuntimeError::from)
                        };
                        self.finish_render_reply(item.reply, poll_res);
                        continue;
                    }
                    Ok(false) => {}
                    Err(err) => {
                        self.finish_render_reply(item.reply, Err(err));
                        continue;
                    }
                }
            }

            // If this item writes to a target already queued in `cherenkov_group`
            // or samples an external image produced by a queued tile, flush the
            // earlier group first so it can start a fresh batch.
            if (target_already_in_group || reads_queued_target) && !cherenkov_group.is_empty() {
                self.flush_batched_cherenkov(&mut cherenkov_group, &mut group_slot_counts);
            }

            let mut batched_candidate = None;
            if !item.wait_for_completion
                && item.submission.filtered_images.is_empty()
                && supports_partial_present
            {
                let full_rect = ScissorRect {
                    x: 0,
                    y: 0,
                    width: item.target_size.width.get(),
                    height: item.target_size.height.get(),
                };
                let (peeled_external_prefix, base_ops, effective_preserve) =
                    if let Some((prefix, rest)) =
                        peel_leading_external_blits(&item.submission.program.ops, item.target_size)
                    {
                        (prefix, rest, true)
                    } else {
                        (
                            0usize,
                            item.submission.program.ops.as_slice(),
                            item.preserve_contents,
                        )
                    };
                let overwrite = analyze_program_overwrite(base_ops, item.target_size);
                let stripped_ops = match &overwrite {
                    ProgramOverwrite::LeadingFullClear => {
                        Some(strip_leading_full_clear(base_ops, item.target_size))
                    }
                    ProgramOverwrite::ScopedLeadingClear(scissor) => {
                        Some(strip_leading_scoped_clear(base_ops, *scissor))
                    }
                    ProgramOverwrite::MultiScopedReplace(_) => Some(
                        strip_leading_multi_scoped_clears(base_ops, item.target_size),
                    ),
                    _ => None,
                };
                let effective_ops = stripped_ops.as_deref().unwrap_or(base_ops);
                if !program_needs_multipass(effective_ops, &[], Affine::IDENTITY) {
                    let pure_vector = is_pure_vector_slice(effective_ops)
                        && !contains_gpu_cached_image_slice(effective_ops, &self.cached_images);
                    let present_mode = if effective_preserve {
                        match &overwrite {
                            ProgramOverwrite::LeadingFullClear
                            | ProgramOverwrite::FullOpaqueFill => {
                                Some(PartialPresentMode::Replace(full_rect))
                            }
                            ProgramOverwrite::ScopedLeadingClear(scissor)
                            | ProgramOverwrite::ScopedFullOpaqueFill(scissor) => {
                                Some(PartialPresentMode::Replace(*scissor))
                            }
                            ProgramOverwrite::MultiScopedReplace(rects) => {
                                Some(PartialPresentMode::ReplaceMulti(rects.clone()))
                            }
                            ProgramOverwrite::Partial => {
                                if is_src_over_only(effective_ops) {
                                    let scissor =
                                        outer_integer_clip_rect(effective_ops, item.target_size)
                                            .unwrap_or(full_rect);
                                    Some(PartialPresentMode::Blend(scissor))
                                } else {
                                    None
                                }
                            }
                        }
                    } else {
                        Some(PartialPresentMode::Replace(full_rect))
                    };
                    if let Some(present_mode) = present_mode {
                        batched_candidate = Some((
                            stripped_ops,
                            present_mode,
                            pure_vector,
                            peeled_external_prefix,
                        ));
                    }
                }
            }

            if let Some((stripped_ops, mut present_mode, pure_vector, peeled_external_prefix)) =
                batched_candidate
            {
                let base_ops = if peeled_external_prefix > 0 {
                    &unwrap_full_target_ops(&item.submission.program.ops, item.target_size)
                        [peeled_external_prefix..]
                } else {
                    item.submission.program.ops.as_slice()
                };
                let effective_ops = stripped_ops.as_deref().unwrap_or(base_ops);
                let mut pre_clear = None;
                let mut peel_inner_clip = false;
                let mut cropped_ops = effective_ops;
                if pure_vector
                    && peeled_external_prefix == 0
                    && matches!(present_mode, PartialPresentMode::Replace(s) if scissor_is_full_target(s, item.target_size))
                    && let Some((bg, inner_scissor, inner_children)) =
                        peel_leading_bg_and_inner_clip(effective_ops, item.target_size)
                {
                    let premul = bg.map_or([0.0, 0.0, 0.0, 0.0], |c| {
                        working_to_premul_target(c, item.output_space)
                    });
                    pre_clear = Some(clear_color_for_format(premul, item.target_format));
                    present_mode = if bg.is_some() {
                        PartialPresentMode::Blend(inner_scissor)
                    } else {
                        PartialPresentMode::Replace(inner_scissor)
                    };
                    peel_inner_clip = true;
                    cropped_ops = inner_children;
                }
                let blur_pad = blur_halo_pad_px(cropped_ops);
                let (dims, src_origin) = if pure_vector
                    && let Some((crop_size, origin)) = cropped_dirty_surface(
                        present_mode.bounding_scissor(),
                        item.target_size,
                        blur_pad,
                    ) {
                    ((crop_size.width.get(), crop_size.height.get()), origin)
                } else {
                    (
                        (item.target_size.width.get(), item.target_size.height.get()),
                        (0, 0),
                    )
                };
                let slot_entry = group_slot_counts.entry((storage_space, dims)).or_insert(0);
                let slot = *slot_entry;
                *slot_entry += 1;
                cherenkov_group.push(BatchedCherenkovItem {
                    item,
                    stripped_ops,
                    present_mode,
                    pre_clear,
                    peel_inner_clip,
                    peeled_external_prefix,
                    src_origin,
                    surface_key: (storage_space, dims, slot),
                    pure_vector,
                });
                continue;
            }

            if !cherenkov_group.is_empty() {
                self.flush_batched_cherenkov(&mut cherenkov_group, &mut group_slot_counts);
            }
            let result = self.render_submission(
                &item.submission,
                &item.target_texture,
                item.target_size,
                item.target_format,
                item.output_space,
                item.headroom,
                item.preserve_contents,
                item.wait_for_completion,
            );
            #[cfg(target_os = "macos")]
            if result.is_ok() && !item.wait_for_completion {
                if let Some(guard) = item.iosurface_use_guard {
                    self.pending_iosurface_guards.push(guard);
                }
                self.note_metal_gpu_submission();
            }
            self.finish_render_reply(item.reply, result);
        }

        if !cherenkov_group.is_empty() {
            self.flush_batched_cherenkov(&mut cherenkov_group, &mut group_slot_counts);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn flush_batched_cherenkov(
        &mut self,
        group: &mut Vec<BatchedCherenkovItem>,
        group_slot_counts: &mut HashMap<(BlendSpace, (u32, u32)), usize>,
    ) {
        group_slot_counts.clear();
        let items = std::mem::take(group);
        if items.is_empty() {
            return;
        }

        let mut prepared = Vec::with_capacity(items.len());
        for batched in items {
            let unpeeled_slice: &[SceneOp] = if batched.peeled_external_prefix > 0 {
                &unwrap_full_target_ops(
                    &batched.item.submission.program.ops,
                    batched.item.target_size,
                )[batched.peeled_external_prefix..]
            } else {
                batched.item.submission.program.ops.as_slice()
            };
            let base_slice: &[SceneOp] = batched.stripped_ops.as_deref().unwrap_or(unpeeled_slice);
            let op_slice: &[SceneOp] = if batched.peel_inner_clip {
                peel_leading_bg_and_inner_clip(base_slice, batched.item.target_size)
                    .map_or(base_slice, |(_, _, inner)| inner)
            } else {
                base_slice
            };
            if let Err(err) = validate_fonts(op_slice, &self.fonts, &self.rejected_fonts)
                .and_then(|()| validate_cached_images(op_slice, &mut self.cached_images))
            {
                self.finish_render_reply(batched.item.reply, Err(err));
                continue;
            }
            let (storage_space, dims, slot) = batched.surface_key;
            let mut blur_sigmas = Vec::new();
            collect_blur_sigmas(op_slice, &mut blur_sigmas);
            let mut blur_map = HashMap::new();
            for sigma in blur_sigmas {
                let id = self.ensure_blur_filter(sigma, storage_space);
                blur_map.insert(sigma.to_bits(), id);
            }
            let cached =
                match self
                    .primary_surfaces
                    .acquire_slot(&self.engine, dims, storage_space, slot)
                {
                    Ok(c) => c,
                    Err(err) => {
                        self.finish_render_reply(batched.item.reply, Err(err));
                        continue;
                    }
                };
            cached.surface.clear_color(WorkingColor::TRANSPARENT);
            let old_children = std::mem::take(&mut cached.live_root_children);
            let _old_layers = std::mem::take(&mut cached.live_layers);
            let _old_producers = std::mem::take(&mut cached.live_producers);
            let visible_bounds = scissor_to_rect(batched.present_mode.bounding_scissor());
            if batched.pure_vector {
                let picture = if op_slice.is_empty() {
                    Picture::record(|_| {})
                } else {
                    record_vector_ops_offset(
                        op_slice,
                        batched.src_origin,
                        visible_bounds,
                        &self.fonts,
                        &self.cached_images,
                        &blur_map,
                    )
                };
                cached.surface.update(|tx| {
                    let root = cached.surface.root();
                    for old in &old_children {
                        tx[root].remove(old);
                    }
                    tx[root].clear_content();
                    tx[root].content(picture);
                });
            } else {
                let mut new_root_children = Vec::new();
                let mut new_layers = Vec::new();
                let mut new_producers = Vec::new();
                let mut ctx = LoweringContext {
                    device: &self.shared.device,
                    engine: &self.engine,
                    fonts: &self.fonts,
                    cached_images: &self.cached_images,
                    blur_map: &blur_map,
                    external_sampler: &self.external_sampler,
                    filtered_textures: &[],
                    size: dims,
                    visible_bounds,
                    layers: &mut new_layers,
                    producers: &mut new_producers,
                };
                cached.surface.update(|tx| {
                    let root = cached.surface.root();
                    for old in &old_children {
                        tx[root].remove(old);
                    }
                    tx[root].clear_content();
                    if op_slice.is_empty() {
                        tx[root].content(Picture::record(|_| {}));
                    } else {
                        lower_ops_into_layer(
                            &cached.surface,
                            tx,
                            root,
                            op_slice,
                            &[],
                            Affine::IDENTITY,
                            &mut ctx,
                            &mut new_root_children,
                        );
                    }
                });
                cached.live_root_children = new_root_children;
                cached.live_layers = new_layers;
                cached.live_producers = new_producers;
            }
            prepared.push(batched);
        }

        if prepared.is_empty() {
            return;
        }

        self.primary_surfaces.drain_wakes();
        let mut next = match self.engine.render(FrameTime::now()) {
            Ok(next) => next,
            Err(err) => {
                let err_msg = err.to_string();
                for batched in prepared {
                    self.finish_render_reply(
                        batched.item.reply,
                        Err(RenderRuntimeError::ExternalImage(err_msg.clone())),
                    );
                }
                return;
            }
        };
        while self.engine.stats().filters_pending > 0 {
            if matches!(next, cherenkov::Next::Idle) {
                self.primary_surfaces.wait_for_wake();
            }
            next = match self.engine.render(FrameTime::now()) {
                Ok(n) => n,
                Err(err) => {
                    let err_msg = err.to_string();
                    for batched in prepared {
                        self.finish_render_reply(
                            batched.item.reply,
                            Err(RenderRuntimeError::ExternalImage(err_msg.clone())),
                        );
                    }
                    return;
                }
            };
        }

        for batched in &prepared {
            if batched.peeled_external_prefix == 0 {
                continue;
            }
            let full_rect = full_target_scissor(batched.item.target_size);
            let target_rect = Rect::new(
                0.0,
                0.0,
                f64::from(batched.item.target_size.width.get()),
                f64::from(batched.item.target_size.height.get()),
            );
            let unwrapped = unwrap_full_target_ops(
                &batched.item.submission.program.ops,
                batched.item.target_size,
            );
            let mut draws = Vec::with_capacity(batched.peeled_external_prefix);
            let mut idx = 0usize;
            while idx < batched.peeled_external_prefix {
                let (op, replace) = if matches!(unwrapped[idx], SceneOp::Clear { .. })
                    && idx + 1 < batched.peeled_external_prefix
                {
                    let op = &unwrapped[idx + 1];
                    idx += 2;
                    (op, true)
                } else {
                    let op = &unwrapped[idx];
                    idx += 1;
                    (op, false)
                };
                if let Some(Some(mut draw)) = try_extract_external_blit(
                    op,
                    Affine::IDENTITY,
                    1.0,
                    target_rect,
                    full_rect,
                    target_rect,
                ) {
                    draw.replace = replace;
                    draws.push(draw);
                }
            }
            let load_op = if batched.item.preserve_contents {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(clear_color_for_format(
                    [0.0, 0.0, 0.0, 0.0],
                    batched.item.target_format,
                ))
            };
            self.external_blitter.render_draws(
                &self.shared.device,
                &self.shared.queue,
                &self.cached_images,
                &draws,
                &batched.item.target_texture,
                batched.item.target_size,
                batched.item.target_format,
                batched.item.output_space,
                load_op,
            );
        }

        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Monel batched partial blit encoder"),
                });
        let mut encoded_any = false;
        for batched in prepared {
            let Some(cached) = self.primary_surfaces.entries.get_mut(&batched.surface_key) else {
                self.finish_render_reply(
                    batched.item.reply,
                    Err(RenderRuntimeError::ExternalImage(
                        "batched Cherenkov surface evicted before present".into(),
                    )),
                );
                continue;
            };
            while let Ok(texture) = cached.textures.try_recv() {
                cached.current = Some(texture);
            }
            let Some(rendered) = cached.current.as_ref() else {
                self.finish_render_reply(
                    batched.item.reply,
                    Err(RenderRuntimeError::ExternalImage(
                        "Cherenkov TextureTarget delivered no batched texture".into(),
                    )),
                );
                continue;
            };
            self.partial_presenter.encode_into(
                &self.shared.device,
                &mut encoder,
                rendered,
                &batched.item.target_texture,
                batched.item.target_format,
                batched.item.output_space,
                &batched.present_mode,
                batched.src_origin,
                batched
                    .pre_clear
                    .map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
            );
            encoded_any = true;
            #[cfg(target_os = "macos")]
            if let Some(guard) = batched.item.iosurface_use_guard {
                self.pending_iosurface_guards.push(guard);
            }
            self.finish_render_reply(batched.item.reply, Ok(()));
        }
        if encoded_any {
            self.shared.queue.submit([encoder.finish()]);
            #[cfg(target_os = "macos")]
            self.note_metal_gpu_submission();
            let _ = self.shared.device.poll(wgpu::PollType::Poll);
        }
    }

    fn shutdown(mut self) {
        self.primary_surfaces.clear();
        self.scratch_surfaces.clear();
        self.fonts.clear();
        self.cached_images.clear();
        self.canvas_slots.clear();
        self.retained_layers.clear();
        self.blur_filters.clear();
        self.external_blitter.clear_cache();
        self.engine.shutdown_and_join();
    }

    fn clear_texture_transparent(&self, texture: &wgpu::Texture) {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Monel clear Canvas2D transparent"),
                });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel clear Canvas2D pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.shared.queue.submit([encoder.finish()]);
    }

    fn handle_create_canvas_2d(
        &mut self,
        canvas_id: u64,
        width: u32,
        height: u32,
        format: PixelFormat,
        color_space: ColorSpace,
    ) -> Result<(), RenderRuntimeError> {
        if canvas_id == 0 || width == 0 || height == 0 {
            return Err(RenderRuntimeError::ExternalImage(
                "CreateCanvas2D requires nonzero canvas_id, width, and height".into(),
            ));
        }
        let max_dim = self
            .shared
            .device
            .limits()
            .max_texture_dimension_2d
            .min(8192);
        if width > max_dim || height > max_dim {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "CreateCanvas2D dimensions {width}x{height} exceed GPU limit {max_dim}"
            )));
        }
        let bpp: u64 = if matches!(format, PixelFormat::Rgba16F) {
            8
        } else {
            4
        };
        let byte_size = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(bpp))
            .ok_or_else(|| RenderRuntimeError::ExternalImage("Canvas2D size overflow".into()))?;
        if byte_size > CACHED_IMAGE_MAX_SINGLE_BYTES as u64 {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "CreateCanvas2D byte size {byte_size} exceeds {CACHED_IMAGE_MAX_SINGLE_BYTES}"
            )));
        }
        let size = RenderSize {
            width: NonZeroU32::new(width).expect("checked nonzero width"),
            height: NonZeroU32::new(height).expect("checked nonzero height"),
        };
        let (wgpu_format, slot_format) = if matches!(format, PixelFormat::Rgba16F) {
            (wgpu::TextureFormat::Rgba16Float, PixelFormat::Rgba16F)
        } else {
            (wgpu::TextureFormat::Rgba8Unorm, PixelFormat::Rgba8)
        };
        let texture = PageTexture::new_with_format(
            &self.shared.device,
            size,
            Some("Monel remote Canvas2D"),
            wgpu_format,
        );
        self.clear_texture_transparent(texture.texture());
        let image_id = canvas_2d_image_id(canvas_id);
        self.cached_images.register_gpu_texture(
            &self.shared.device,
            &self.external_blitter,
            image_id,
            texture.texture().clone(),
            slot_format,
            color_space,
        );
        self.canvas_slots.insert(
            canvas_id,
            Canvas2DSlot {
                image_id,
                texture,
                format: slot_format,
                color_space,
                has_rendered: false,
            },
        );
        Ok(())
    }

    fn handle_commit_canvas_2d_ops(
        &mut self,
        canvas_id: u64,
        submission: &SceneSubmission,
        reset: bool,
    ) -> Result<(), RenderRuntimeError> {
        let (target_texture, target_size, target_format, output_space, preserve_contents) = {
            let slot = self.canvas_slots.get(&canvas_id).ok_or_else(|| {
                RenderRuntimeError::ExternalImage(format!("unknown Canvas2D id {canvas_id}"))
            })?;
            (
                slot.texture.texture().clone(),
                slot.texture.size(),
                slot.format,
                slot.color_space,
                !reset && slot.has_rendered,
            )
        };
        self.render_submission(
            submission,
            &target_texture,
            target_size,
            target_format,
            output_space,
            1.0,
            preserve_contents,
            false,
        )?;
        if let Some(slot) = self.canvas_slots.get_mut(&canvas_id) {
            slot.has_rendered = true;
        }
        self.retained_layers
            .invalidate_layers_referencing_image(canvas_2d_image_id(canvas_id));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_put_canvas_2d_pixels(
        &mut self,
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        mut pixels: Vec<u8>,
        format: PixelFormat,
        premultiplied: bool,
    ) -> Result<(), RenderRuntimeError> {
        let slot = self.canvas_slots.get_mut(&canvas_id).ok_or_else(|| {
            RenderRuntimeError::ExternalImage(format!("unknown Canvas2D id {canvas_id}"))
        })?;
        let slot_w = slot.texture.size().width.get();
        let slot_h = slot.texture.size().height.get();
        if width == 0
            || height == 0
            || x.checked_add(width).is_none_or(|end| end > slot_w)
            || y.checked_add(height).is_none_or(|end| end > slot_h)
        {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "PutCanvas2DPixels rect ({x},{y},{width}x{height}) out of bounds for {slot_w}x{slot_h}"
            )));
        }
        if matches!(slot.format, PixelFormat::Rgba16F) {
            return Err(RenderRuntimeError::ExternalImage(
                "PutCanvas2DPixels does not support Rgba16F targets directly".into(),
            ));
        }
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| RenderRuntimeError::ExternalImage("pixel length overflow".into()))?;
        if pixels.len() != expected_len {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "PutCanvas2DPixels expected {expected_len} bytes, got {}",
                pixels.len()
            )));
        }
        convert_to_premul_rgba8_in_place(&mut pixels, format, premultiplied)?;
        self.shared.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: slot.texture.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        slot.has_rendered = true;
        let image_id = slot.image_id;
        self.retained_layers
            .invalidate_layers_referencing_image(image_id);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_readback_canvas_2d(
        &mut self,
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: PixelFormat,
        unpremultiplied: bool,
    ) -> Result<Vec<u8>, RenderRuntimeError> {
        let slot = self.canvas_slots.get(&canvas_id).ok_or_else(|| {
            RenderRuntimeError::ExternalImage(format!("unknown Canvas2D id {canvas_id}"))
        })?;
        let slot_w = slot.texture.size().width.get();
        let slot_h = slot.texture.size().height.get();
        if width == 0
            || height == 0
            || x.checked_add(width).is_none_or(|end| end > slot_w)
            || y.checked_add(height).is_none_or(|end| end > slot_h)
        {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "ReadbackCanvas2D rect ({x},{y},{width}x{height}) out of bounds for {slot_w}x{slot_h}"
            )));
        }
        if matches!(slot.format, PixelFormat::Rgba16F) {
            return Err(RenderRuntimeError::ExternalImage(
                "ReadbackCanvas2D expects 8-bit Canvas2D target".into(),
            ));
        }
        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buffer_size = u64::from(padded_bpr) * u64::from(height);
        let staging = self.shared.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Monel Canvas2D readback staging"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Monel Canvas2D readback encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: slot.texture.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.shared.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.shared
            .device
            .poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()
            .map_err(|_| RenderRuntimeError::ExternalImage("Canvas2D map callback dropped".into()))?
            .map_err(|err| {
                RenderRuntimeError::ExternalImage(format!("Canvas2D staging map failed: {err}"))
            })?;

        let mapped = slice.get_mapped_range().map_err(|err| {
            RenderRuntimeError::ExternalImage(format!("Canvas2D mapped range failed: {err}"))
        })?;
        let mut out = Vec::with_capacity((unpadded_bpr as usize) * (height as usize));
        for row in 0..height as usize {
            let start = row * (padded_bpr as usize);
            out.extend_from_slice(&mapped[start..start + (unpadded_bpr as usize)]);
        }
        drop(mapped);
        staging.unmap();

        convert_from_premul_rgba8_in_place(&mut out, format, unpremultiplied)?;
        Ok(out)
    }

    fn handle_destroy_canvas_2d(&mut self, canvas_id: u64) {
        let image_id = if let Some(slot) = self.canvas_slots.remove(&canvas_id) {
            slot.image_id
        } else {
            canvas_2d_image_id(canvas_id)
        };
        // Retired pictures may need to rasterize again after a resize or eviction.
        // Bind the last texture to their draws before the live ID can be reused.
        if let Some((texture, source_kind)) = self.cached_images.get_gpu_texture(image_id) {
            let snapshot = CachedImageSource::CanvasSnapshot {
                texture: texture.clone(),
                source_kind,
            };
            for node in self.retained_layers.nodes.values_mut() {
                if let RetainedLayerContent::Picture { submission, .. } = &mut node.content
                    && let Ok(index) = node.referenced_images.binary_search(&image_id)
                {
                    node.referenced_images.remove(index);
                    let picture = Arc::make_mut(submission);
                    freeze_canvas(&mut picture.program.ops, image_id, &snapshot);
                    for filtered in &mut picture.filtered_images {
                        freeze_canvas(&mut filtered.program.ops, image_id, &snapshot);
                    }
                }
            }
        }
        self.cached_images.remove(image_id);
    }

    fn collect_retained_layer_blur_map(
        &mut self,
        storage_space: BlendSpace,
        effective_scale: f32,
    ) -> HashMap<u32, FilterId> {
        let mut blur_sigmas = Vec::new();
        for node in self.retained_layers.nodes.values() {
            if let Some(sigma) = node.properties.blur_sigma
                && sigma.is_finite()
                && sigma > 0.0
            {
                let scaled_sigma = sigma * effective_scale;
                if scaled_sigma.is_finite() && scaled_sigma > 0.0 {
                    blur_sigmas.push(scaled_sigma);
                }
            }
        }
        let mut blur_map = HashMap::new();
        for sigma in blur_sigmas {
            let id = self.ensure_blur_filter(sigma, storage_space);
            blur_map.insert(sigma.to_bits(), id);
        }
        blur_map
    }

    #[allow(clippy::too_many_lines)]
    fn handle_render_retained_layers(
        &mut self,
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        scale: f32,
    ) -> Result<(), RenderRuntimeError> {
        let effective_scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let storage_space =
            if target_format.is_hdr_or_wide() || !matches!(output_space, ColorSpace::Srgb) {
                BlendSpace::Linear
            } else {
                BlendSpace::SrgbEncoded
            };
        let max_dim = self
            .shared
            .device
            .limits()
            .max_texture_dimension_2d
            .min(8192);
        self.retained_layers.frame_counter = self.retained_layers.frame_counter.saturating_add(1);
        let current_frame = self.retained_layers.frame_counter;

        let t0 = std::time::Instant::now();
        let any_animating = self.retained_layers.advance_animations(t0);
        self.has_active_animations
            .store(any_animating, Ordering::Release);
        // Phase 1: lazily rasterize ONLY dirty Picture layers into cached GPU PageTextures,
        // skipping zero-copy single-slot CachedImage pass-through Pictures and enforcing the
        // bounded LRU VRAM budget.
        let dirty_layers = self.rasterize_dirty_retained_layers(
            effective_scale,
            max_dim,
            target_format,
            output_space,
            current_frame,
        )?;
        let phase1_us = t0.elapsed().as_micros();

        // Phase 2a: fast single-pass GPU direct-blitter composition when every visible
        // layer is direct-blitter eligible.
        #[cfg(test)]
        let allow_direct = !self.force_cherenkov_retained;
        #[cfg(not(test))]
        let allow_direct = true;
        let t1 = std::time::Instant::now();
        let direct_result = if allow_direct {
            self.try_render_retained_layers_direct(
                target,
                target_size,
                target_format,
                output_space,
                effective_scale,
            )
        } else {
            Err("forced_cherenkov")
        };
        if let Ok(draw_ops) = direct_result {
            #[cfg(test)]
            {
                self.retained_direct_blit_count = self.retained_direct_blit_count.saturating_add(1);
            }
            self.shared.device.poll(wgpu::PollType::Poll)?;
            let phase2_us = t1.elapsed().as_micros();
            let external_slots = self
                .retained_layers
                .nodes
                .values()
                .filter(|n| matches!(n.content, RetainedLayerContent::ExternalSlot { .. }))
                .count();
            tracing::trace!(
                nodes = self.retained_layers.nodes.len(),
                dirty_layers,
                external_slots,
                animating = any_animating,
                direct = true,
                bailout = "none",
                draw_ops,
                phase1_us,
                phase2_us,
                "retained layer frame profile"
            );
            return Ok(());
        }
        let bailout = direct_result.unwrap_err();

        // Phase 2b: full Cherenkov Surface<Gpu> compositor fallback (blur, backdrop blur,
        // nested/rotated rounded clip, rotated masks_to_bounds, non-Normal blend, nested
        // opacity isolation, or unsupported format/color space).
        let res = self.render_retained_layers_cherenkov(
            target,
            target_size,
            target_format,
            output_space,
            storage_space,
            effective_scale,
        );
        let phase2_us = t1.elapsed().as_micros();
        let external_slots = self
            .retained_layers
            .nodes
            .values()
            .filter(|n| matches!(n.content, RetainedLayerContent::ExternalSlot { .. }))
            .count();
        tracing::trace!(
            nodes = self.retained_layers.nodes.len(),
            dirty_layers,
            external_slots,
            animating = any_animating,
            direct = false,
            bailout,
            draw_ops = 0usize,
            phase1_us,
            phase2_us,
            "retained layer frame profile"
        );
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn render_retained_layers_cherenkov(
        &mut self,
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        storage_space: BlendSpace,
        effective_scale: f32,
    ) -> Result<(), RenderRuntimeError> {
        let blur_map = self.collect_retained_layer_blur_map(storage_space, effective_scale);
        let dims = (target_size.width.get(), target_size.height.get());
        let cached = Self::acquire_surface(
            &self.engine,
            &mut self.primary_surfaces,
            dims,
            storage_space,
        )?;
        cached.surface.clear_color(WorkingColor::TRANSPARENT);
        let old_children = std::mem::take(&mut cached.live_root_children);
        let _old_layers = std::mem::take(&mut cached.live_layers);
        let _old_producers = std::mem::take(&mut cached.live_producers);

        let mut new_root_children = Vec::new();
        let mut new_layers = Vec::new();
        let mut new_producers = Vec::new();
        let mut ctx = LoweringContext {
            device: &self.shared.device,
            engine: &self.engine,
            fonts: &self.fonts,
            cached_images: &self.cached_images,
            blur_map: &blur_map,
            external_sampler: &self.external_sampler,
            filtered_textures: &[],
            size: dims,
            visible_bounds: Rect::new(0.0, 0.0, f64::from(dims.0), f64::from(dims.1)),
            layers: &mut new_layers,
            producers: &mut new_producers,
        };
        let (layer_fmt, layer_space) = if target_format.is_hdr_or_wide() {
            (PixelFormat::Rgba16F, output_space)
        } else {
            (PixelFormat::Rgba8, ColorSpace::Srgb)
        };
        let layer_source_kind = source_kind_for_preserved(layer_fmt, layer_space);
        let root_transform = Affine::scale(f64::from(effective_scale));
        let mut visited = HashSet::new();

        cached.surface.update(|tx| {
            let root = cached.surface.root();
            for old in &old_children {
                tx[root].remove(old);
            }
            tx[root].clear_content();

            let mut sorted_roots = self.retained_layers.root_layers.clone();
            sorted_roots.sort_by_key(|id| {
                self.retained_layers
                    .nodes
                    .get(id)
                    .map_or(0, |n| n.properties.z_order)
            });
            for root_id in sorted_roots {
                emit_retained_layer_node(
                    &self.retained_layers,
                    root_id,
                    &cached.surface,
                    tx,
                    root,
                    &[],
                    root_transform,
                    effective_scale,
                    layer_source_kind,
                    &mut visited,
                    &mut ctx,
                    &mut new_root_children,
                );
            }
            if new_root_children.is_empty() {
                tx[root].content(Picture::record(|_| {}));
            }
        });

        cached.live_root_children = new_root_children;
        cached.live_layers = new_layers;
        cached.live_producers = new_producers;

        let rendered = self.render_primary_surface_to_texture(storage_space, dims)?;
        self.present_to_target(
            &rendered,
            storage_space,
            target,
            target_size,
            target_format,
            output_space,
            1.0,
        );
        self.shared.device.poll(wgpu::PollType::Poll)?;
        Ok(())
    }

    fn try_render_retained_layers_direct(
        &mut self,
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        scale: f32,
    ) -> Result<usize, &'static str> {
        if !target
            .usage()
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            || !supports_retained_direct_blit(target_format, target.format(), output_space)
        {
            return Err("unsupported_target");
        }
        let target_rect = Rect::new(
            0.0,
            0.0,
            f64::from(target_size.width.get()),
            f64::from(target_size.height.get()),
        );
        let root_transform = Affine::scale(f64::from(scale));
        let mut sorted_roots = self.retained_layers.root_layers.clone();
        sorted_roots.sort_by_key(|id| {
            self.retained_layers
                .nodes
                .get(id)
                .map_or(0, |n| n.properties.z_order)
        });
        let mut visited = HashSet::new();
        let mut steps = Vec::with_capacity(self.retained_layers.nodes.len());
        for root_id in sorted_roots {
            collect_retained_direct_blit_node(
                &self.retained_layers,
                &self.cached_images,
                root_id,
                root_transform,
                scale,
                target_rect,
                [None, None],
                1.0,
                target_rect,
                target_size,
                target_format,
                output_space,
                0,
                &mut visited,
                &mut steps,
            )?;
        }
        let draw_ops = count_retained_draw_steps(&steps);
        let clear_color = clear_color_for_format([0.0, 0.0, 0.0, 0.0], target_format);
        let mut scratch_cursor = 0usize;
        self.external_blitter.render_retained_steps(
            &self.shared.device,
            &self.shared.queue,
            &self.gaussian_blur,
            &self.retained_layers,
            &self.cached_images,
            &steps,
            target,
            target_size,
            clear_color,
            &mut scratch_cursor,
        );
        Ok(draw_ops)
    }

    fn render_primary_surface_to_texture(
        &mut self,
        storage_space: BlendSpace,
        dims: (u32, u32),
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        self.primary_surfaces.drain_wakes();
        let mut next = self.engine.render(FrameTime::now())?;
        while self.engine.stats().filters_pending > 0 {
            if matches!(next, cherenkov::Next::Idle) {
                self.primary_surfaces.wait_for_wake();
            }
            next = self.engine.render(FrameTime::now())?;
        }
        let cached = self
            .primary_surfaces
            .entries
            .get_mut(&(storage_space, dims, 0))
            .expect("acquired primary surface entry");
        while let Ok(texture) = cached.textures.try_recv() {
            cached.current = Some(texture);
        }
        Ok(cached
            .current
            .as_ref()
            .expect("Cherenkov TextureTarget delivered no rendered texture")
            .clone())
    }

    fn prepare_dirty_retained_layer_work(
        &mut self,
        scale: f32,
        max_dim: u32,
        target_format: PixelFormat,
        default_wgpu_fmt: wgpu::TextureFormat,
        current_frame: u64,
    ) -> Vec<DirtyRetainedLayerWork> {
        let mut work = Vec::new();
        let mut stack: Vec<u64> = self.retained_layers.root_layers.clone();
        let mut visited = HashSet::new();
        while let Some(layer_id) = stack.pop() {
            if !visited.insert(layer_id) {
                continue;
            }
            let Some(node) = self.retained_layers.nodes.get_mut(&layer_id) else {
                continue;
            };
            let opacity = node.effective_opacity;
            if opacity <= 0.0 {
                continue;
            }
            node.last_used_frame = current_frame;
            stack.extend(node.children.iter().copied());
            let RetainedLayerContent::Picture {
                submission,
                content_size,
            } = &node.content
            else {
                continue;
            };
            let Some((logical_w, logical_h)) =
                retained_picture_logical_size(*content_size, node.properties.bounds)
            else {
                continue;
            };
            let Some((phys_w, phys_h)) =
                retained_picture_phys_size(*content_size, node.properties.bounds, scale, max_dim)
            else {
                continue;
            };
            if try_extract_passthrough_cached_image(
                submission,
                logical_w,
                logical_h,
                &self.cached_images,
            )
            .is_some()
            {
                node.content_dirty = false;
                if node.cached_texture.is_some() {
                    self.retained_layers.clear_node_cached_texture(layer_id);
                }
                continue;
            }
            let use_sdr_direct = target_format.is_hdr_or_wide()
                && submission_eligible_for_sdr_direct(submission, &self.cached_images);
            let node_wgpu_fmt = if use_sdr_direct {
                wgpu::TextureFormat::Rgba8Unorm
            } else {
                default_wgpu_fmt
            };
            if node.content_dirty
                || node.cached_texture.is_none()
                || node.cached_size != Some((phys_w, phys_h))
                || node.cached_format != Some(node_wgpu_fmt)
            {
                work.push(DirtyRetainedLayerWork {
                    layer_id,
                    submission: Arc::clone(submission),
                    logical_w,
                    logical_h,
                    phys_w,
                    phys_h,
                    use_sdr_direct,
                });
            }
        }
        work
    }

    #[allow(clippy::too_many_lines)]
    fn rasterize_dirty_retained_layers(
        &mut self,
        scale: f32,
        max_dim: u32,
        target_format: PixelFormat,
        output_space: ColorSpace,
        current_frame: u64,
    ) -> Result<usize, RenderRuntimeError> {
        let (default_wgpu_fmt, default_layer_fmt, default_layer_space) =
            if target_format.is_hdr_or_wide() {
                (
                    wgpu::TextureFormat::Rgba16Float,
                    PixelFormat::Rgba16F,
                    output_space,
                )
            } else {
                (
                    wgpu::TextureFormat::Rgba8Unorm,
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                )
            };
        let work = self.prepare_dirty_retained_layer_work(
            scale,
            max_dim,
            target_format,
            default_wgpu_fmt,
            current_frame,
        );
        let dirty_count = work.len();

        for DirtyRetainedLayerWork {
            layer_id,
            submission,
            logical_w,
            logical_h,
            phys_w,
            phys_h,
            use_sdr_direct,
        } in work
        {
            let (wgpu_fmt, layer_fmt, layer_space) = if use_sdr_direct {
                (
                    wgpu::TextureFormat::Rgba8Unorm,
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                )
            } else {
                (default_wgpu_fmt, default_layer_fmt, default_layer_space)
            };
            let layer_source_kind = source_kind_for_preserved(layer_fmt, layer_space);
            let size = RenderSize {
                width: NonZeroU32::new(phys_w).expect("clamped nonzero width"),
                height: NonZeroU32::new(phys_h).expect("clamped nonzero height"),
            };
            let reusable = self.retained_layers.nodes.get(&layer_id).and_then(|node| {
                (node.cached_size == Some((phys_w, phys_h)) && node.cached_format == Some(wgpu_fmt))
                    .then(|| node.cached_texture.clone())
                    .flatten()
            });
            let (texture, reused) = match reusable {
                Some(existing) => (existing, true),
                None => (
                    PageTexture::new_with_format(
                        &self.shared.device,
                        size,
                        Some("Monel retained layer texture"),
                        wgpu_fmt,
                    ),
                    false,
                ),
            };
            let scaled_submission = scale_submission_for_retained_layer(
                &submission,
                logical_w,
                logical_h,
                phys_w,
                phys_h,
            );
            let layer_t0 = std::time::Instant::now();
            self.render_submission(
                &scaled_submission,
                texture.texture(),
                size,
                layer_fmt,
                layer_space,
                1.0,
                false,
                false,
            )?;
            let layer_us = layer_t0.elapsed().as_micros();
            if layer_us > 3_000 {
                tracing::trace!(
                    layer_id,
                    phys_w,
                    phys_h,
                    ops = scaled_submission.program.ops.len(),
                    filtered = scaled_submission.filtered_images.len(),
                    surfaces = self.primary_surfaces.entries.len(),
                    layer_us,
                    "slow dirty retained layer rasterize"
                );
            }
            self.retained_rasterize_count = self.retained_rasterize_count.saturating_add(1);
            let bytes = retained_texture_bytes(phys_w, phys_h, wgpu_fmt);
            let needs_blit = !reused
                || self
                    .retained_layers
                    .nodes
                    .get(&layer_id)
                    .is_none_or(|node| {
                        node.cached_blit
                            .as_ref()
                            .is_none_or(|blit| blit.source_kind != layer_source_kind)
                    });
            if needs_blit {
                let blit = self.external_blitter.create_blit_resource_for_texture(
                    &self.shared.device,
                    texture.texture().clone(),
                    layer_source_kind,
                );
                self.retained_layers.set_node_cached_texture(
                    layer_id,
                    texture,
                    blit,
                    (phys_w, phys_h),
                    wgpu_fmt,
                    bytes,
                    current_frame,
                );
            } else if let Some(node) = self.retained_layers.nodes.get_mut(&layer_id) {
                node.content_dirty = false;
                node.last_used_frame = current_frame;
            }
            self.retained_layers.evict_over_budget(current_frame);
        }
        self.retained_layers.evict_over_budget(current_frame);
        Ok(dirty_count)
    }

    fn ensure_blur_filter(&mut self, sigma: f32, space: BlendSpace) -> FilterId {
        let operating = match space {
            BlendSpace::Linear => OperatingSpace::Working,
            BlendSpace::SrgbEncoded => OperatingSpace::Srgb,
        };
        let key = sigma.to_bits() ^ u32::from(space == BlendSpace::SrgbEncoded);
        self.blur_filters
            .entry(key)
            .or_insert_with(|| {
                self.engine
                    .filter(FiltrateGaussianBlur::new(sigma).in_space(operating))
            })
            .id()
    }

    fn acquire_surface<'a>(
        engine: &Engine<Gpu>,
        cache: &'a mut SurfaceCache,
        size: (u32, u32),
        storage_space: BlendSpace,
    ) -> Result<&'a mut CachedSurface, RenderRuntimeError> {
        cache.acquire(engine, size, storage_space)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn render_submission(
        &mut self,
        submission: &SceneSubmission,
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
        wait_for_completion: bool,
    ) -> Result<(), RenderRuntimeError> {
        let storage_space =
            if target_format.is_hdr_or_wide() || !matches!(output_space, ColorSpace::Srgb) {
                BlendSpace::Linear
            } else {
                BlendSpace::SrgbEncoded
            };

        let can_direct_chunked = matches!(output_space, ColorSpace::Srgb | ColorSpace::DisplayP3)
            && submission.filtered_images.is_empty()
            && target
                .usage()
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            && matches!(
                (target_format, target.format()),
                (
                    PixelFormat::Bgra8 | PixelFormat::Bgrx8,
                    wgpu::TextureFormat::Bgra8Unorm
                ) | (PixelFormat::Rgba8, wgpu::TextureFormat::Rgba8Unorm)
            );

        if can_direct_chunked
            && has_direct_eligible_work(&submission.program.ops, output_space, &self.cached_images)
            && self.try_render_direct_srgb_chunked(
                &submission.program.ops,
                target,
                target_size,
                target_format,
                output_space,
                preserve_contents,
            )?
        {
            if wait_for_completion {
                self.shared
                    .device
                    .poll(wgpu::PollType::wait_indefinitely())?;
            } else {
                self.shared.device.poll(wgpu::PollType::Poll)?;
            }
            return Ok(());
        }

        if !preserve_contents
            && target_format == PixelFormat::Rgba16F
            && target.format() == wgpu::TextureFormat::Rgba16Float
            && output_space == ColorSpace::LinearDisplayP3
            && target
                .usage()
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            && submission_eligible_for_sdr_direct(submission, &self.cached_images)
        {
            let needs_alloc = self.sdr_direct_scratch.as_ref().is_none_or(|(tex, _)| {
                tex.size().width != target_size.width || tex.size().height != target_size.height
            });
            if needs_alloc {
                let tex = PageTexture::new_with_format(
                    &self.shared.device,
                    target_size,
                    Some("Monel SDR direct-chunked scratch"),
                    wgpu::TextureFormat::Rgba8Unorm,
                );
                let blit = self.external_blitter.create_blit_resource_for_texture(
                    &self.shared.device,
                    tex.texture().clone(),
                    SOURCE_KIND_PREMUL_SRGB,
                );
                self.sdr_direct_scratch = Some((tex, blit));
            }
            if let Some((scratch_tex, scratch_blit)) = self.sdr_direct_scratch.take() {
                let rendered = self.try_render_direct_srgb_chunked(
                    &submission.program.ops,
                    scratch_tex.texture(),
                    target_size,
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                    false,
                );
                if matches!(rendered, Ok(true)) {
                    self.external_blitter.blit_fullscreen_resource(
                        &self.shared.device,
                        &self.shared.queue,
                        &scratch_blit,
                        RetainedBlitPipeline::Rgba16FSrgbToLinearP3,
                        target,
                        target_size,
                    );
                }
                self.sdr_direct_scratch = Some((scratch_tex, scratch_blit));
                if rendered? {
                    if wait_for_completion {
                        self.shared
                            .device
                            .poll(wgpu::PollType::wait_indefinitely())?;
                    } else {
                        self.shared.device.poll(wgpu::PollType::Poll)?;
                    }
                    return Ok(());
                }
            }
        }

        let filtered_textures = self.evaluate_filtered_images(&submission.filtered_images)?;

        let overwrite = analyze_program_overwrite(&submission.program.ops, target_size);
        let can_partial_present = preserve_contents
            && matches!(output_space, ColorSpace::Srgb | ColorSpace::DisplayP3)
            && target
                .usage()
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            && matches!(
                (target_format, target.format()),
                (
                    PixelFormat::Bgra8 | PixelFormat::Bgrx8,
                    wgpu::TextureFormat::Bgra8Unorm
                ) | (PixelFormat::Rgba8, wgpu::TextureFormat::Rgba8Unorm)
            );

        let partial_mode = if can_partial_present {
            match &overwrite {
                ProgramOverwrite::ScopedLeadingClear(scissor)
                | ProgramOverwrite::ScopedFullOpaqueFill(scissor) => {
                    Some(PartialPresentMode::Replace(*scissor))
                }
                ProgramOverwrite::MultiScopedReplace(rects) => {
                    Some(PartialPresentMode::ReplaceMulti(rects.clone()))
                }
                ProgramOverwrite::Partial if is_src_over_only(&submission.program.ops) => {
                    let scissor = outer_integer_clip_rect(&submission.program.ops, target_size)
                        .unwrap_or(ScissorRect {
                            x: 0,
                            y: 0,
                            width: target_size.width.get(),
                            height: target_size.height.get(),
                        });
                    Some(PartialPresentMode::Blend(scissor))
                }
                _ => None,
            }
        } else {
            None
        };

        let effective_preserve = preserve_contents
            && partial_mode.is_none()
            && matches!(
                overwrite,
                ProgramOverwrite::Partial
                    | ProgramOverwrite::ScopedLeadingClear(_)
                    | ProgramOverwrite::ScopedFullOpaqueFill(_)
                    | ProgramOverwrite::MultiScopedReplace(_)
            );
        let backdrop = if effective_preserve {
            let source_kind = source_kind_for_preserved(target_format, output_space);
            // `render_program_to_surface` renders strictly into Cherenkov's
            // internal Rgba16Float surface and never writes `target` until
            // `present_to_target` runs in a subsequent command buffer on the
            // same FIFO queue. Sampling `target` directly avoids allocating a
            // fullscreen snapshot texture and submitting an extra copy pass on
            // every partial repaint.
            let snapshot = if target
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
            {
                target.clone()
            } else {
                self.snapshot_texture(target, target_size, target.format())
            };
            Some(BackdropSource {
                texture: snapshot,
                source_kind,
            })
        } else {
            None
        };

        let stripped_program;
        let program_to_render = match &overwrite {
            ProgramOverwrite::LeadingFullClear if backdrop.is_none() => {
                stripped_program = SceneProgram {
                    ops: strip_leading_full_clear(&submission.program.ops, target_size),
                };
                &stripped_program
            }
            ProgramOverwrite::ScopedLeadingClear(scissor) if partial_mode.is_some() => {
                stripped_program = SceneProgram {
                    ops: strip_leading_scoped_clear(&submission.program.ops, *scissor),
                };
                &stripped_program
            }
            ProgramOverwrite::MultiScopedReplace(_) if partial_mode.is_some() => {
                stripped_program = SceneProgram {
                    ops: strip_leading_multi_scoped_clears(&submission.program.ops, target_size),
                };
                &stripped_program
            }
            _ => &submission.program,
        };

        // Fast path: empty post-strip program (e.g., full clearRect on Canvas2D or
        // empty retained layer) clears `target` directly via a single render pass
        // without allocating a Cherenkov surface or invoking `engine.render()`.
        if program_to_render.ops.is_empty()
            && backdrop.is_none()
            && filtered_textures.is_empty()
            && partial_mode.is_none()
            && target
                .usage()
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            let dst_view = target.create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder =
                self.shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Monel empty-clear fast pass"),
                    });
            {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Monel empty-clear fast pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &dst_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
            self.shared.queue.submit([encoder.finish()]);
            if wait_for_completion {
                self.shared
                    .device
                    .poll(wgpu::PollType::wait_indefinitely())?;
            } else {
                self.shared.device.poll(wgpu::PollType::Poll)?;
            }
            return Ok(());
        }

        let cropped_partial = partial_mode.as_ref().and_then(|mode| {
            if backdrop.is_none()
                && filtered_textures.is_empty()
                && is_pure_vector_slice(&program_to_render.ops)
                && !contains_gpu_cached_image_slice(&program_to_render.ops, &self.cached_images)
            {
                let blur_pad = blur_halo_pad_px(&program_to_render.ops);
                cropped_dirty_surface(mode.bounding_scissor(), target_size, blur_pad)
            } else {
                None
            }
        });

        let visible_bounds = partial_mode.as_ref().map_or_else(
            || {
                Rect::new(
                    0.0,
                    0.0,
                    f64::from(target_size.width.get()),
                    f64::from(target_size.height.get()),
                )
            },
            |mode| scissor_to_rect(mode.bounding_scissor()),
        );
        let (rendered, src_origin) = if let Some((crop_size, origin)) = cropped_partial {
            (
                self.render_pure_vector_cropped(
                    &program_to_render.ops,
                    crop_size,
                    origin,
                    visible_bounds,
                    storage_space,
                )?,
                origin,
            )
        } else {
            (
                self.render_program_to_surface(
                    program_to_render,
                    target_size,
                    storage_space,
                    backdrop,
                    &filtered_textures,
                    false,
                    Some(visible_bounds),
                )?,
                (0, 0),
            )
        };

        if let Some(mode) = partial_mode.as_ref() {
            self.partial_presenter.present(
                &self.shared.device,
                &self.shared.queue,
                &rendered,
                target,
                target_format,
                output_space,
                mode,
                src_origin,
            );
        } else {
            self.present_to_target(
                &rendered,
                storage_space,
                target,
                target_size,
                target_format,
                output_space,
                headroom,
            );
        }
        if wait_for_completion {
            self.shared
                .device
                .poll(wgpu::PollType::wait_indefinitely())?;
        } else {
            self.shared.device.poll(wgpu::PollType::Poll)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn try_render_direct_srgb_chunked(
        &mut self,
        ops: &[SceneOp],
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        preserve_contents: bool,
    ) -> Result<bool, RenderRuntimeError> {
        let mut analytic_scratch = std::mem::take(&mut self.analytic_scratch);
        analytic_scratch.clear();
        let mut path_mask_scratch: Vec<PendingPathMaskDraw<'_>> = Vec::new();
        let plan = extract_direct_srgb_plan(
            ops,
            target_size,
            preserve_contents,
            target_format,
            output_space,
            &self.cached_images,
            Some(&self.path_mask_blitter),
            &mut analytic_scratch,
            &mut path_mask_scratch,
        );
        let Some(plan) = plan else {
            self.analytic_scratch = analytic_scratch;
            return Ok(false);
        };

        let storage_space = match output_space {
            ColorSpace::DisplayP3 => BlendSpace::Linear,
            _ => BlendSpace::SrgbEncoded,
        };
        let mut pending_load_op = Some(plan.load_op);
        let scissor = plan.scissor;

        for chunk in plan.chunks {
            let load_op = pending_load_op.take().unwrap_or(wgpu::LoadOp::Load);
            match chunk {
                DirectChunk::Analytic(range, chunk_scissor) => {
                    self.analytic_blitter.render_instances(
                        &self.shared.device,
                        &self.shared.queue,
                        &analytic_scratch[range],
                        target,
                        target_size,
                        target_format,
                        load_op,
                        chunk_scissor,
                    );
                }
                DirectChunk::PathMasks(range, chunk_scissor) => {
                    self.render_path_mask_chunk(
                        &path_mask_scratch[range],
                        target,
                        target_size,
                        target_format,
                        load_op,
                        chunk_scissor,
                    )?;
                }
                DirectChunk::ExternalImages(draws) => {
                    self.external_blitter.render_draws(
                        &self.shared.device,
                        &self.shared.queue,
                        &self.cached_images,
                        &draws,
                        target,
                        target_size,
                        target_format,
                        output_space,
                        load_op,
                    );
                }
                DirectChunk::Cherenkov(chunk_ops) => {
                    let present_mode = match load_op {
                        wgpu::LoadOp::Load => PartialPresentMode::Blend(scissor),
                        wgpu::LoadOp::Clear(color) => {
                            let is_zero_clear = color.r == 0.0
                                && color.g == 0.0
                                && color.b == 0.0
                                && (color.a == 0.0
                                    || (target_format.is_opaque()
                                        && (color.a - 1.0).abs() <= 1e-6));
                            if is_zero_clear {
                                PartialPresentMode::Replace(scissor)
                            } else {
                                self.analytic_blitter.render_instances(
                                    &self.shared.device,
                                    &self.shared.queue,
                                    &[],
                                    target,
                                    target_size,
                                    target_format,
                                    wgpu::LoadOp::Clear(color),
                                    scissor,
                                );
                                PartialPresentMode::Blend(scissor)
                            }
                        }
                        wgpu::LoadOp::DontCare(_) => PartialPresentMode::Replace(scissor),
                    };
                    let rendered = self.render_ops_single_pass(
                        &chunk_ops,
                        target_size,
                        storage_space,
                        None,
                        &[],
                        false,
                        Some(scissor_to_rect(scissor)),
                    )?;
                    self.partial_presenter.present(
                        &self.shared.device,
                        &self.shared.queue,
                        &rendered,
                        target,
                        target_format,
                        output_space,
                        &present_mode,
                        (0, 0),
                    );
                }
            }
        }

        if let Some(load_op @ wgpu::LoadOp::Clear(_)) = pending_load_op {
            self.analytic_blitter.render_instances(
                &self.shared.device,
                &self.shared.queue,
                &[],
                target,
                target_size,
                target_format,
                load_op,
                scissor,
            );
        }

        self.analytic_scratch = analytic_scratch;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn render_path_mask_chunk(
        &mut self,
        draws: &[PendingPathMaskDraw<'_>],
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        load_op: wgpu::LoadOp<wgpu::Color>,
        scissor: ScissorRect,
    ) -> Result<(), RenderRuntimeError> {
        let mut gpu_instances = Vec::with_capacity(draws.len());
        let tile_size = RenderSize {
            width: NonZeroU32::new(PATH_MASK_TILE_PX).expect("tile width"),
            height: NonZeroU32::new(PATH_MASK_TILE_PX).expect("tile height"),
        };

        // Pin every atlas slot already referenced by this chunk so allocating
        // uncached paths within the same batch can never evict and overwrite a
        // slot that an earlier or later draw in `draws` will sample.
        let mut pinned = [false; PATH_MASK_ATLAS_SLOTS];
        for draw in draws {
            if let Some(slot) = self.path_mask_blitter.lookup(&draw.key) {
                pinned[slot] = true;
            }
        }

        for draw in draws {
            let slot_idx = if let Some(slot) = self.path_mask_blitter.lookup(&draw.key) {
                slot
            } else {
                let slot = self
                    .path_mask_blitter
                    .allocate_slot(draw.key.clone(), &mut pinned);
                let normalized = normalize_path_to_mask_tile(draw.path, draw.bbox);
                let mask_ops = [SceneOp::Fill {
                    shape: SceneShape::Path {
                        path: normalized,
                        fill_rule: draw.fill_rule,
                    },
                    transform: Affine::IDENTITY,
                    paint: Paint::Solid(WorkingColor::WHITE),
                    blend: BlendMode::Normal,
                }];
                let rendered = self.render_ops_single_pass(
                    &mask_ops,
                    tile_size,
                    BlendSpace::SrgbEncoded,
                    None,
                    &[],
                    true,
                    None,
                )?;
                self.path_mask_blitter.copy_rendered_alpha_into_slot(
                    &self.shared.device,
                    &self.shared.queue,
                    &rendered,
                    slot,
                );
                slot
            };
            let (uv_min, uv_size) = path_mask_slot_uv(slot_idx);
            gpu_instances.push(PathMaskInstance {
                origin_u: draw.origin_u,
                v_uv_min: [draw.v[0], draw.v[1], uv_min[0], uv_min[1]],
                uv_size_kxy: [uv_size[0], uv_size[1], draw.kxy[0], draw.kxy[1]],
                kb_pad: [draw.kb, 0.0],
                c0: draw.c0,
                c1: draw.c1,
            });
        }

        self.path_mask_blitter.render_instances(
            &self.shared.device,
            &self.shared.queue,
            &gpu_instances,
            target,
            target_size,
            target_format,
            load_op,
            scissor,
        );
        Ok(())
    }

    fn snapshot_texture(
        &self,
        source: &wgpu::Texture,
        size: RenderSize,
        format: wgpu::TextureFormat,
    ) -> wgpu::Texture {
        let snapshot = self.shared.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Monel preserved snapshot"),
            size: wgpu::Extent3d {
                width: size.width.get(),
                height: size.height.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Monel preserve snapshot encoder"),
                });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &snapshot,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: size.width.get(),
                height: size.height.get(),
                depth_or_array_layers: 1,
            },
        );
        self.shared.queue.submit([encoder.finish()]);
        snapshot
    }

    fn evaluate_filtered_images(
        &mut self,
        images: &[FilteredImage],
    ) -> Result<Vec<wgpu::Texture>, RenderRuntimeError> {
        let mut results = Vec::with_capacity(images.len());
        for image in images {
            let size = RenderSize {
                width: image.width,
                height: image.height,
            };
            let rendered = self.render_program_to_surface(
                &image.program,
                size,
                BlendSpace::SrgbEncoded,
                None,
                &results,
                true,
                None,
            )?;
            let source_rgba =
                PageTexture::new(&self.shared.device, size, Some("Monel filter graph source"));
            self.present_to_target(
                &rendered,
                BlendSpace::SrgbEncoded,
                source_rgba.texture(),
                size,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
            );
            image.graph.validate();
            let mut textures: Vec<Option<wgpu::Texture>> =
                Vec::with_capacity(image.graph.nodes.len() + 1);
            textures.push(Some(source_rgba.texture().clone()));
            for node in &image.graph.nodes {
                let filtered = self.execute_filter_node(node, &textures, size);
                let full_page = node.bounds.x0 <= 0.0
                    && node.bounds.y0 <= 0.0
                    && node.bounds.x1 >= f64::from(size.width.get())
                    && node.bounds.y1 >= f64::from(size.height.get());
                let filtered = if full_page {
                    filtered
                } else {
                    let bounds = [
                        node.bounds
                            .x0
                            .to_f32()
                            .expect("Cherenkov filter bound exceeds f32"),
                        node.bounds
                            .y0
                            .to_f32()
                            .expect("Cherenkov filter bound exceeds f32"),
                        node.bounds
                            .x1
                            .to_f32()
                            .expect("Cherenkov filter bound exceeds f32"),
                        node.bounds
                            .y1
                            .to_f32()
                            .expect("Cherenkov filter bound exceeds f32"),
                    ];
                    self.filter_bounds.apply(
                        &self.shared.device,
                        &self.shared.queue,
                        &filtered,
                        size,
                        &bounds,
                    )
                };
                textures.push(Some(filtered));
            }
            let output = textures[image.graph.output]
                .take()
                .expect("Cherenkov filter graph output was already consumed");
            results.push(output);
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_program_to_surface(
        &mut self,
        program: &SceneProgram,
        size: RenderSize,
        storage_space: BlendSpace,
        backdrop: Option<BackdropSource>,
        filtered_textures: &[wgpu::Texture],
        use_scratch_surface: bool,
        visible_bounds: Option<Rect>,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        self.render_ops_with_multipass(
            &program.ops,
            size,
            storage_space,
            backdrop,
            filtered_textures,
            use_scratch_surface,
            visible_bounds,
        )
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn render_ops_with_multipass(
        &mut self,
        ops: &[SceneOp],
        size: RenderSize,
        storage_space: BlendSpace,
        backdrop: Option<BackdropSource>,
        filtered_textures: &[wgpu::Texture],
        use_scratch_surface: bool,
        visible_bounds: Option<Rect>,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        if !program_needs_multipass(ops, &[], Affine::IDENTITY) {
            return self.render_ops_single_pass(
                ops,
                size,
                storage_space,
                backdrop,
                filtered_textures,
                use_scratch_surface,
                visible_bounds,
            );
        }

        let storage_kind = match storage_space {
            BlendSpace::SrgbEncoded => SOURCE_KIND_PREMUL_SRGB,
            BlendSpace::Linear => SOURCE_KIND_PREMUL_LINEAR_P3,
        };
        let mut current_backdrop = backdrop;
        let mut pending: Vec<SceneOp> = Vec::new();
        let flattened = flatten_multipass(ops, &[], Affine::IDENTITY);
        for item in flattened {
            match item {
                MultipassChunk::Normal(op) => pending.push(*op),
                MultipassChunk::PlusDarker {
                    clips,
                    transform,
                    children,
                } => {
                    let dst_tex = self.render_ops_single_pass(
                        &pending,
                        size,
                        storage_space,
                        current_backdrop.take(),
                        filtered_textures,
                        use_scratch_surface,
                        None,
                    )?;
                    pending.clear();
                    let dst_copy =
                        self.snapshot_texture(&dst_tex, size, wgpu::TextureFormat::Rgba16Float);

                    let transformed_src = wrap_in_transform(transform, children);
                    let wrapped_src = wrap_in_clips(&clips, transformed_src);
                    let src_tex = self.render_ops_with_multipass(
                        &wrapped_src,
                        size,
                        storage_space,
                        None,
                        filtered_textures,
                        !use_scratch_surface,
                        None,
                    )?;
                    let combined = self.plus_darker.apply(
                        &self.shared.device,
                        &self.shared.queue,
                        &dst_copy,
                        &src_tex,
                        size,
                    );
                    current_backdrop = Some(BackdropSource {
                        texture: combined,
                        source_kind: storage_kind,
                    });
                }
                MultipassChunk::MultiClipDestructive {
                    clips,
                    unclipped_op,
                } => {
                    let SimplifiedClips::Shapes(shapes) = simplify_clips(&clips) else {
                        continue;
                    };
                    let dst_tex = self.render_ops_single_pass(
                        &pending,
                        size,
                        storage_space,
                        current_backdrop.take(),
                        filtered_textures,
                        use_scratch_surface,
                        None,
                    )?;
                    pending.clear();
                    let dst_copy =
                        self.snapshot_texture(&dst_tex, size, wgpu::TextureFormat::Rgba16Float);

                    let blended_tex = self.render_ops_with_multipass(
                        std::slice::from_ref(unclipped_op.as_ref()),
                        size,
                        storage_space,
                        Some(BackdropSource {
                            texture: dst_copy.clone(),
                            source_kind: storage_kind,
                        }),
                        filtered_textures,
                        !use_scratch_surface,
                        None,
                    )?;
                    let blended_copy =
                        self.snapshot_texture(&blended_tex, size, wgpu::TextureFormat::Rgba16Float);

                    let combined = self.composite_clipped_src_pass(
                        &dst_copy,
                        &blended_copy,
                        &shapes,
                        size,
                        storage_space,
                        use_scratch_surface,
                    )?;
                    let combined_copy =
                        self.snapshot_texture(&combined, size, wgpu::TextureFormat::Rgba16Float);
                    current_backdrop = Some(BackdropSource {
                        texture: combined_copy,
                        source_kind: storage_kind,
                    });
                }
                MultipassChunk::NestedGroup {
                    clips,
                    transform,
                    opacity,
                    blend,
                    blur_sigma,
                    children,
                } => {
                    let dst_tex = self.render_ops_single_pass(
                        &pending,
                        size,
                        storage_space,
                        current_backdrop.take(),
                        filtered_textures,
                        use_scratch_surface,
                        None,
                    )?;
                    pending.clear();
                    let dst_copy =
                        self.snapshot_texture(&dst_tex, size, wgpu::TextureFormat::Rgba16Float);

                    let group_ops = wrap_in_transform(transform, children);
                    let group_tex = self.render_ops_with_multipass(
                        &group_ops,
                        size,
                        storage_space,
                        None,
                        filtered_textures,
                        !use_scratch_surface,
                        None,
                    )?;
                    let group_copy =
                        self.snapshot_texture(&group_tex, size, wgpu::TextureFormat::Rgba16Float);

                    let combined_copy = self.composite_group_texture_onto_backdrop(
                        &dst_copy,
                        &group_copy,
                        &clips,
                        opacity,
                        blend,
                        blur_sigma,
                        size,
                        storage_space,
                        use_scratch_surface,
                    )?;
                    current_backdrop = Some(BackdropSource {
                        texture: combined_copy,
                        source_kind: storage_kind,
                    });
                }
            }
        }
        self.render_ops_single_pass(
            &pending,
            size,
            storage_space,
            current_backdrop,
            filtered_textures,
            use_scratch_surface,
            visible_bounds,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn composite_group_texture_onto_backdrop(
        &mut self,
        dst_copy: &wgpu::Texture,
        group_copy: &wgpu::Texture,
        clips: &[SceneShape],
        opacity: f32,
        blend: SceneBlend,
        blur_sigma: Option<f32>,
        size: RenderSize,
        storage_space: BlendSpace,
        use_scratch_surface: bool,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        let SimplifiedClips::Shapes(shapes) = simplify_clips(clips) else {
            return Ok(dst_copy.clone());
        };
        match blend {
            SceneBlend::PlusDarker => {
                let prepared_src = self.render_texture_layer_pass(
                    None,
                    group_copy,
                    &shapes,
                    opacity,
                    BlendMode::Normal,
                    blur_sigma,
                    size,
                    storage_space,
                    !use_scratch_surface,
                )?;
                let combined = self.plus_darker.apply(
                    &self.shared.device,
                    &self.shared.queue,
                    dst_copy,
                    &prepared_src,
                    size,
                );
                Ok(combined)
            }
            SceneBlend::Native(native_blend)
                if is_multipass_destructive_blend(native_blend)
                    && (shapes.len() >= 2
                        || shapes.iter().any(|s| matches!(s, SceneShape::Path { .. }))) =>
            {
                let blended = self.render_texture_layer_pass(
                    Some(dst_copy),
                    group_copy,
                    &[],
                    opacity,
                    native_blend,
                    blur_sigma,
                    size,
                    storage_space,
                    !use_scratch_surface,
                )?;
                let blended_copy =
                    self.snapshot_texture(&blended, size, wgpu::TextureFormat::Rgba16Float);
                let combined = self.composite_clipped_src_pass(
                    dst_copy,
                    &blended_copy,
                    &shapes,
                    size,
                    storage_space,
                    use_scratch_surface,
                )?;
                Ok(self.snapshot_texture(&combined, size, wgpu::TextureFormat::Rgba16Float))
            }
            SceneBlend::Native(native_blend) => {
                let combined = self.render_texture_layer_pass(
                    Some(dst_copy),
                    group_copy,
                    &shapes,
                    opacity,
                    native_blend,
                    blur_sigma,
                    size,
                    storage_space,
                    use_scratch_surface,
                )?;
                Ok(self.snapshot_texture(&combined, size, wgpu::TextureFormat::Rgba16Float))
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn render_texture_layer_pass(
        &mut self,
        backdrop: Option<&wgpu::Texture>,
        src_texture: &wgpu::Texture,
        clips: &[SceneShape],
        opacity: f32,
        blend: BlendMode,
        blur_sigma: Option<f32>,
        size: RenderSize,
        storage_space: BlendSpace,
        use_scratch_surface: bool,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        let mut blur_map = HashMap::new();
        if let Some(sigma) = blur_sigma {
            let id = self.ensure_blur_filter(sigma, storage_space);
            blur_map.insert(sigma.to_bits(), id);
        }
        let dims = (size.width.get(), size.height.get());
        let storage_kind = match storage_space {
            BlendSpace::SrgbEncoded => SOURCE_KIND_PREMUL_SRGB,
            BlendSpace::Linear => SOURCE_KIND_PREMUL_LINEAR_P3,
        };
        let surface_map = if use_scratch_surface {
            &mut self.scratch_surfaces
        } else {
            &mut self.primary_surfaces
        };
        let cached = Self::acquire_surface(&self.engine, surface_map, dims, storage_space)?;
        cached.surface.clear_color(WorkingColor::TRANSPARENT);

        let old_children = std::mem::take(&mut cached.live_root_children);
        let _old_layers = std::mem::take(&mut cached.live_layers);
        let _old_producers = std::mem::take(&mut cached.live_producers);

        let mut new_root_children = Vec::new();
        let mut new_layers = Vec::new();
        let mut new_producers = Vec::new();

        let shared_device = &self.shared.device;
        let engine = &self.engine;
        let fonts = &self.fonts;
        let cached_images = &self.cached_images;
        let external_sampler = &self.external_sampler;
        let mut ctx = LoweringContext {
            device: shared_device,
            engine,
            fonts,
            cached_images,
            blur_map: &blur_map,
            external_sampler,
            filtered_textures: &[],
            size: dims,
            visible_bounds: Rect::new(0.0, 0.0, f64::from(dims.0), f64::from(dims.1)),
            layers: &mut new_layers,
            producers: &mut new_producers,
        };

        let full_rect = Rect::new(0.0, 0.0, f64::from(dims.0), f64::from(dims.1));
        cached.surface.update(|tx| {
            let root = cached.surface.root();
            for old in &old_children {
                tx[root].remove(old);
            }
            tx[root].clear_content();

            if let Some(bg) = backdrop {
                let bg_layer = cached.surface.layer();
                let bg_producer = make_fullscreen_sample_producer(
                    ctx.engine,
                    ctx.external_sampler,
                    bg.clone(),
                    storage_kind,
                    Affine::IDENTITY,
                    full_rect,
                    (full_rect.width(), full_rect.height()),
                    false,
                    false,
                    false,
                    1.0,
                );
                tx[&bg_layer].content(bg_producer.at(dims));
                tx[root].push(&bg_layer);
                ctx.producers.push(bg_producer);
                new_root_children.push(bg_layer);
            }

            let src_producer = make_fullscreen_sample_producer(
                ctx.engine,
                ctx.external_sampler,
                src_texture.clone(),
                storage_kind,
                Affine::IDENTITY,
                full_rect,
                (full_rect.width(), full_rect.height()),
                false,
                false,
                false,
                1.0,
            );
            emit_blended_layer(
                &cached.surface,
                tx,
                root,
                &BlendedLayerSpec {
                    blend,
                    opacity,
                    blur_sigma,
                    clips,
                    inner_blends: false,
                    allow_direct_clip_on_normal: false,
                    is_gpu_content: true,
                },
                &mut ctx,
                &mut new_root_children,
                |_surface, tx, target, ctx, _nested| {
                    tx[target].content(src_producer.at(dims));
                    ctx.producers.push(src_producer);
                },
            );
        });

        cached.live_root_children = new_root_children;
        cached.live_layers = new_layers;
        cached.live_producers = new_producers;

        let wake_cache = if use_scratch_surface {
            &self.scratch_surfaces
        } else {
            &self.primary_surfaces
        };
        wake_cache.drain_wakes();
        let mut next = self.engine.render(FrameTime::now())?;
        while self.engine.stats().filters_pending > 0 {
            if matches!(next, cherenkov::Next::Idle) {
                wake_cache.wait_for_wake();
            }
            next = self.engine.render(FrameTime::now())?;
        }
        let surface_map = if use_scratch_surface {
            &mut self.scratch_surfaces
        } else {
            &mut self.primary_surfaces
        };
        let cached = surface_map
            .entries
            .get_mut(&(storage_space, dims, 0))
            .expect("acquired cached surface entry");
        while let Ok(texture) = cached.textures.try_recv() {
            cached.current = Some(texture);
        }
        let texture = cached
            .current
            .as_ref()
            .expect("Cherenkov TextureTarget delivered no rendered texture")
            .clone();
        Ok(texture)
    }

    fn composite_clipped_src_pass(
        &mut self,
        dst_copy: &wgpu::Texture,
        blended_copy: &wgpu::Texture,
        clips: &[SceneShape],
        size: RenderSize,
        storage_space: BlendSpace,
        use_scratch_surface: bool,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        self.render_texture_layer_pass(
            Some(dst_copy),
            blended_copy,
            clips,
            1.0,
            BlendMode::Src,
            None,
            size,
            storage_space,
            use_scratch_surface,
        )
    }

    fn render_pure_vector_cropped(
        &mut self,
        ops: &[SceneOp],
        crop_size: RenderSize,
        src_origin: (u32, u32),
        visible_bounds: Rect,
        storage_space: BlendSpace,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        let mut blur_sigmas = Vec::new();
        collect_blur_sigmas(ops, &mut blur_sigmas);
        let mut blur_map = HashMap::new();
        for sigma in blur_sigmas {
            let id = self.ensure_blur_filter(sigma, storage_space);
            blur_map.insert(sigma.to_bits(), id);
        }
        validate_fonts(ops, &self.fonts, &self.rejected_fonts)?;
        validate_cached_images(ops, &mut self.cached_images)?;
        let dims = (crop_size.width.get(), crop_size.height.get());
        let cached = Self::acquire_surface(
            &self.engine,
            &mut self.primary_surfaces,
            dims,
            storage_space,
        )?;
        cached.surface.clear_color(WorkingColor::TRANSPARENT);
        let old_children = std::mem::take(&mut cached.live_root_children);
        let _old_layers = std::mem::take(&mut cached.live_layers);
        let _old_producers = std::mem::take(&mut cached.live_producers);
        let picture = if ops.is_empty() {
            Picture::record(|_| {})
        } else {
            record_vector_ops_offset(
                ops,
                src_origin,
                visible_bounds,
                &self.fonts,
                &self.cached_images,
                &blur_map,
            )
        };
        cached.surface.update(|tx| {
            let root = cached.surface.root();
            for old in &old_children {
                tx[root].remove(old);
            }
            tx[root].clear_content();
            tx[root].content(picture);
        });
        self.primary_surfaces.drain_wakes();
        let mut next = self
            .engine
            .render(FrameTime::now())
            .map_err(|error| RenderRuntimeError::ExternalImage(error.to_string()))?;
        while self.engine.stats().filters_pending > 0 {
            if matches!(next, cherenkov::Next::Idle) {
                self.primary_surfaces.wait_for_wake();
            }
            next = self
                .engine
                .render(FrameTime::now())
                .map_err(|error| RenderRuntimeError::ExternalImage(error.to_string()))?;
        }
        let cached = self
            .primary_surfaces
            .entries
            .get_mut(&(storage_space, dims, 0))
            .expect("acquired cropped surface entry");
        while let Ok(texture) = cached.textures.try_recv() {
            cached.current = Some(texture);
        }
        cached.current.clone().ok_or_else(|| {
            RenderRuntimeError::ExternalImage(
                "Cherenkov TextureTarget delivered no cropped frame texture".into(),
            )
        })
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn render_ops_single_pass(
        &mut self,
        ops: &[SceneOp],
        size: RenderSize,
        storage_space: BlendSpace,
        backdrop: Option<BackdropSource>,
        filtered_textures: &[wgpu::Texture],
        use_scratch_surface: bool,
        visible_bounds: Option<Rect>,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        // Pre-register any blur filters needed by this pass so we don't borrow
        // `self` mutably during the surface update transaction.
        let mut blur_sigmas = Vec::new();
        collect_blur_sigmas(ops, &mut blur_sigmas);
        let mut blur_map = HashMap::new();
        for sigma in blur_sigmas {
            let id = self.ensure_blur_filter(sigma, storage_space);
            blur_map.insert(sigma.to_bits(), id);
        }

        // Validate all glyph run font ids and cached image ids up front so lowering is infallible.
        validate_fonts(ops, &self.fonts, &self.rejected_fonts)?;
        validate_cached_images(ops, &mut self.cached_images)?;

        let t_pass0 = std::time::Instant::now();
        let dims = (size.width.get(), size.height.get());
        let surface_map = if use_scratch_surface {
            &mut self.scratch_surfaces
        } else {
            &mut self.primary_surfaces
        };
        let cache_hit = surface_map.entries.contains_key(&(storage_space, dims, 0));
        let cached = Self::acquire_surface(&self.engine, surface_map, dims, storage_space)?;
        let acquire_us = t_pass0.elapsed().as_micros();
        cached.surface.clear_color(WorkingColor::TRANSPARENT);

        let old_children = std::mem::take(&mut cached.live_root_children);
        let _old_layers = std::mem::take(&mut cached.live_layers);
        let _old_producers = std::mem::take(&mut cached.live_producers);

        let mut new_root_children = Vec::new();
        let mut new_layers = Vec::new();
        let mut new_producers = Vec::new();

        let shared_device = &self.shared.device;
        let engine = &self.engine;
        let fonts = &self.fonts;
        let cached_images = &self.cached_images;
        let external_sampler = &self.external_sampler;

        let resolved_visible_bounds = visible_bounds
            .unwrap_or_else(|| Rect::new(0.0, 0.0, f64::from(dims.0), f64::from(dims.1)));
        let mut ctx = LoweringContext {
            device: shared_device,
            engine,
            fonts,
            cached_images,
            blur_map: &blur_map,
            external_sampler,
            filtered_textures,
            size: dims,
            visible_bounds: resolved_visible_bounds,
            layers: &mut new_layers,
            producers: &mut new_producers,
        };

        cached.surface.update(|tx| {
            let root = cached.surface.root();
            for old in &old_children {
                tx[root].remove(old);
            }
            tx[root].clear_content();

            if let Some(bg) = backdrop {
                let bg_layer = cached.surface.layer();
                let producer = make_fullscreen_sample_producer(
                    ctx.engine,
                    ctx.external_sampler,
                    bg.texture,
                    bg.source_kind,
                    Affine::IDENTITY,
                    Rect::new(0.0, 0.0, f64::from(dims.0), f64::from(dims.1)),
                    (f64::from(dims.0), f64::from(dims.1)),
                    false,
                    false,
                    false,
                    1.0,
                );
                tx[&bg_layer].content(producer.at(dims));
                tx[root].push(&bg_layer);
                ctx.producers.push(producer);
                new_root_children.push(bg_layer);
            }

            if ops.is_empty() {
                if new_root_children.is_empty() {
                    // Record an empty picture so the surface always produces a
                    // fresh transparent frame when cleared.
                    tx[root].content(Picture::record(|_| {}));
                }
            } else if is_pure_vector_slice(ops)
                && !contains_gpu_cached_image_slice(ops, &self.cached_images)
                && new_root_children.is_empty()
            {
                let picture = record_vector_ops_offset(
                    ops,
                    (0, 0),
                    ctx.visible_bounds,
                    ctx.fonts,
                    ctx.cached_images,
                    ctx.blur_map,
                );
                tx[root].content(picture);
            } else {
                lower_ops_into_layer(
                    &cached.surface,
                    tx,
                    root,
                    ops,
                    &[],
                    Affine::IDENTITY,
                    &mut ctx,
                    &mut new_root_children,
                );
            }
        });

        cached.live_root_children = new_root_children;
        cached.live_layers = new_layers;
        cached.live_producers = new_producers;

        let wake_cache = if use_scratch_surface {
            &self.scratch_surfaces
        } else {
            &self.primary_surfaces
        };
        let t_render0 = std::time::Instant::now();
        wake_cache.drain_wakes();
        let mut next = self.engine.render(FrameTime::now())?;
        let first_render_us = t_render0.elapsed().as_micros();
        let mut filter_waits = 0u32;
        while self.engine.stats().filters_pending > 0 {
            if matches!(next, cherenkov::Next::Idle) {
                wake_cache.wait_for_wake();
                filter_waits = filter_waits.saturating_add(1);
            }
            next = self.engine.render(FrameTime::now())?;
        }
        let total_pass_us = t_pass0.elapsed().as_micros();
        if total_pass_us > 3_000 {
            let stats = self.engine.stats();
            tracing::trace!(
                dims = ?dims,
                ops = ops.len(),
                blur_count = blur_map.len(),
                cache_hit,
                acquire_us,
                first_render_us,
                filter_waits,
                total_pass_us,
                lower_ms = stats.phases.lower_seconds * 1e3,
                encode_ms = stats.phases.encode_seconds * 1e3,
                wait_ms = stats.phases.wait_seconds * 1e3,
                glyph_ms = stats.phases.glyph_seconds * 1e3,
                draws = stats.draws,
                passes = stats.passes,
                "slow render_ops_single_pass"
            );
        }
        let surface_map = if use_scratch_surface {
            &mut self.scratch_surfaces
        } else {
            &mut self.primary_surfaces
        };
        let cached = surface_map
            .entries
            .get_mut(&(storage_space, dims, 0))
            .expect("acquired cached surface entry");
        while let Ok(texture) = cached.textures.try_recv() {
            cached.current = Some(texture);
        }
        let texture = cached
            .current
            .as_ref()
            .expect("Cherenkov TextureTarget delivered no rendered texture")
            .clone();
        Ok(texture)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn present_into_render_target(
        &mut self,
        rendered: &wgpu::Texture,
        storage_space: BlendSpace,
        dst: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
    ) {
        // SDR sRGB scenes rendered in `BlendSpace::SrgbEncoded` already hold
        // sRGB-encoded premultiplied channels. Presenting through Cherenkov's
        // HDR presenter would apply hue-preserving headroom tone-mapping to
        // additive channels > 1.0 (e.g. Canvas 2D `lighter` / `PlusLighter`),
        // scaling non-saturated channels down instead of clamping per-channel
        // to [0, 1] as required by Canvas 2D and Porter-Duff SDR specs.
        let use_sdr_clamp_blit = storage_space == BlendSpace::SrgbEncoded
            && output_space == ColorSpace::Srgb
            && matches!(
                target_format,
                PixelFormat::Rgba8
                    | PixelFormat::Bgra8
                    | PixelFormat::Bgrx8
                    | PixelFormat::Rgba8Unpremultiplied
            )
            && matches!(
                dst.format(),
                wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
            )
            && rendered.width() == target_size.width.get()
            && rendered.height() == target_size.height.get();
        if use_sdr_clamp_blit {
            let full = ScissorRect {
                x: 0,
                y: 0,
                width: target_size.width.get(),
                height: target_size.height.get(),
            };
            self.partial_presenter.present(
                &self.shared.device,
                &self.shared.queue,
                rendered,
                dst,
                target_format,
                output_space,
                &PartialPresentMode::Replace(full),
                (0, 0),
            );
            return;
        }

        let src_view = rendered.create_view(&wgpu::TextureViewDescriptor::default());
        let output_color = output_color_for(target_format, output_space);
        let output_alpha = match target_format {
            PixelFormat::Bgrx8 => OutputAlpha::Opaque,
            PixelFormat::Rgba8Unpremultiplied => OutputAlpha::Straight,
            PixelFormat::Rgba8
            | PixelFormat::Bgra8
            | PixelFormat::Rgb10
            | PixelFormat::Rgb10A8
            | PixelFormat::Rgba16F => OutputAlpha::Premultiplied,
        };
        let safe_headroom = headroom.clamp(0.0, 1024.0);
        self.presenter.texture_in(
            &self.shared.device,
            &self.shared.queue,
            (&src_view, storage_space),
            TextureOutput {
                texture: dst,
                color: output_color,
                alpha: output_alpha,
                headroom: safe_headroom,
            },
        );
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn present_to_target(
        &mut self,
        rendered: &wgpu::Texture,
        storage_space: BlendSpace,
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
    ) {
        if target
            .usage()
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            self.present_into_render_target(
                rendered,
                storage_space,
                target,
                target_size,
                target_format,
                output_space,
                headroom,
            );
            return;
        }

        // Fallback for imported textures without RENDER_ATTACHMENT: present
        // into a matching staging render target and copy on-GPU.
        let staging = self.shared.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Monel present staging"),
            size: wgpu::Extent3d {
                width: target_size.width.get(),
                height: target_size.height.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target.format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.present_into_render_target(
            rendered,
            storage_space,
            &staging,
            target_size,
            target_format,
            output_space,
            headroom,
        );
        if target.usage().contains(wgpu::TextureUsages::COPY_DST) {
            let mut encoder =
                self.shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Monel present copy encoder"),
                    });
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &staging,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: target,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: target_size.width.get(),
                    height: target_size.height.get(),
                    depth_or_array_layers: 1,
                },
            );
            self.shared.queue.submit([encoder.finish()]);
        } else {
            let presenter = match target_format {
                PixelFormat::Rgba8 | PixelFormat::Rgba8Unpremultiplied => &self.presenters.rgba,
                PixelFormat::Bgrx8 => self.presenters.bgrx.as_ref().expect(
                    "Bgrx8 storage presentation requires wgpu::Features::BGRA8UNORM_STORAGE",
                ),
                PixelFormat::Bgra8 => self.presenters.bgra.as_ref().expect(
                    "Bgra8 storage presentation requires wgpu::Features::BGRA8UNORM_STORAGE",
                ),
                _ => panic!(
                    "target texture for {target_format:?} requires RENDER_ATTACHMENT or COPY_DST"
                ),
            };
            presenter.convert(
                &self.shared.device,
                &self.shared.queue,
                &staging,
                target,
                target_size,
            );
        }
    }

    fn convert_to_luminance_mask(
        &self,
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
    ) -> Result<(), RenderRuntimeError> {
        let mask = rgba_storage_texture(&self.shared.device, target_size, "Monel luminance mask");
        self.luminance_mask.convert(
            &self.shared.device,
            &self.shared.queue,
            target,
            &mask,
            target_size,
        );
        let presenter = match target_format {
            PixelFormat::Rgba8 | PixelFormat::Rgba8Unpremultiplied => &self.presenters.rgba,
            PixelFormat::Bgrx8 => self
                .presenters
                .bgrx
                .as_ref()
                .ok_or(RenderRuntimeError::UnsupportedFormat(target_format))?,
            PixelFormat::Bgra8 => self
                .presenters
                .bgra
                .as_ref()
                .ok_or(RenderRuntimeError::UnsupportedFormat(target_format))?,
            other => return Err(RenderRuntimeError::UnsupportedFormat(other)),
        };
        if target
            .usage()
            .contains(wgpu::TextureUsages::STORAGE_BINDING)
        {
            presenter.convert(
                &self.shared.device,
                &self.shared.queue,
                &mask,
                target,
                target_size,
            );
        } else {
            let staging = self.shared.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Monel luminance mask staging"),
                size: wgpu::Extent3d {
                    width: target_size.width.get(),
                    height: target_size.height.get(),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: target.format(),
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            presenter.convert(
                &self.shared.device,
                &self.shared.queue,
                &mask,
                &staging,
                target_size,
            );
            let mut encoder =
                self.shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Monel luminance mask copy encoder"),
                    });
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &staging,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: target,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: target_size.width.get(),
                    height: target_size.height.get(),
                    depth_or_array_layers: 1,
                },
            );
            self.shared.queue.submit([encoder.finish()]);
        }
        self.shared
            .device
            .poll(wgpu::PollType::wait_indefinitely())?;
        Ok(())
    }

    fn execute_filter_node(
        &mut self,
        node: &ImageFilterNode,
        textures: &[Option<wgpu::Texture>],
        size: RenderSize,
    ) -> wgpu::Texture {
        let input = textures[*node.inputs.first().unwrap_or(&0)]
            .as_ref()
            .expect("Cherenkov filter graph input was already consumed");
        let backdrop = textures[*node.inputs.get(1).unwrap_or(&0)]
            .as_ref()
            .expect("Cherenkov filter graph second input was already consumed");
        match &node.operation {
            ImageFilterOperation::SourceAlpha => {
                self.apply_svg_filter(input, backdrop, size, 0, 0, [0.0; 4])
            }
            ImageFilterOperation::Flood { color, opacity } => self.apply_svg_filter(
                input,
                backdrop,
                size,
                1,
                0,
                [
                    f32::from(color.red) / 255.0,
                    f32::from(color.green) / 255.0,
                    f32::from(color.blue) / 255.0,
                    f32::from(color.alpha) / 255.0 * *opacity,
                ],
            ),
            ImageFilterOperation::Offset { x, y } => {
                self.apply_svg_filter(input, backdrop, size, 2, 0, [*x, *y, 0.0, 0.0])
            }
            ImageFilterOperation::Blend { mode } => {
                self.apply_svg_filter(input, backdrop, size, 3, u32::from(*mode), [0.0; 4])
            }
            ImageFilterOperation::Composite {
                operator,
                coefficients,
            } => self.apply_svg_filter(
                input,
                backdrop,
                size,
                4,
                u32::from(*operator),
                *coefficients,
            ),
            ImageFilterOperation::Morphology {
                operator,
                radius_x,
                radius_y,
            } => self.apply_svg_filter(
                input,
                backdrop,
                size,
                5,
                u32::from(*operator),
                [*radius_x, *radius_y, 0.0, 0.0],
            ),
            ImageFilterOperation::DisplacementMap {
                x_channel,
                y_channel,
                scale_x,
                scale_y,
            } => self.apply_svg_filter(
                input,
                backdrop,
                size,
                6,
                u32::from(*x_channel) | (u32::from(*y_channel) << 8),
                [*scale_x, *scale_y, 0.0, 0.0],
            ),
            ImageFilterOperation::Tile { tile_rect } => self.apply_svg_filter(
                input,
                backdrop,
                size,
                7,
                0,
                [
                    tile_rect.x0.to_f32().expect("Cherenkov tile x exceeds f32"),
                    tile_rect.y0.to_f32().expect("Cherenkov tile y exceeds f32"),
                    tile_rect
                        .width()
                        .to_f32()
                        .expect("Cherenkov tile width exceeds f32"),
                    tile_rect
                        .height()
                        .to_f32()
                        .expect("Cherenkov tile height exceeds f32"),
                ],
            ),
            operation @ (ImageFilterOperation::ConvolveMatrix { .. }
            | ImageFilterOperation::Turbulence { .. }
            | ImageFilterOperation::Lighting { .. }
            | ImageFilterOperation::Image { .. }
            | ImageFilterOperation::GaussianBlur { .. }
            | ImageFilterOperation::DropShadow { .. }
            | ImageFilterOperation::ColorMatrix { .. }
            | ImageFilterOperation::ComponentTransfer { .. }) => {
                self.execute_special_filter(operation, input, size, node.bounds)
            }
        }
    }

    fn apply_svg_filter(
        &self,
        input: &wgpu::Texture,
        backdrop: &wgpu::Texture,
        size: RenderSize,
        kind: u32,
        mode: u32,
        vector: [f32; 4],
    ) -> wgpu::Texture {
        self.svg_filter.apply(
            &self.shared.device,
            &self.shared.queue,
            input,
            backdrop,
            size,
            SvgFilterSpec { kind, mode, vector },
        )
    }

    #[allow(clippy::too_many_lines)]
    fn execute_special_filter(
        &mut self,
        operation: &ImageFilterOperation,
        input: &wgpu::Texture,
        size: RenderSize,
        bounds: Rect,
    ) -> wgpu::Texture {
        match operation {
            ImageFilterOperation::ConvolveMatrix {
                kernel_size,
                kernel,
                divisor,
                bias,
                target,
                edge_mode,
                unit_length,
                preserve_alpha,
            } => self.convolve_matrix.apply(
                &self.shared.device,
                &self.shared.queue,
                input,
                size,
                ConvolveMatrixSpec {
                    kernel_size: *kernel_size,
                    kernel,
                    divisor: *divisor,
                    bias: *bias,
                    target: *target,
                    edge_mode: *edge_mode,
                    unit_length: *unit_length,
                    preserve_alpha: *preserve_alpha,
                },
            ),
            ImageFilterOperation::Turbulence {
                turbulence_type,
                base_frequency,
                num_octaves,
                seed,
                stitch_tiles,
                tile_size,
                filter_scale,
            } => self.turbulence.apply(
                &self.shared.device,
                &self.shared.queue,
                size,
                &TurbulenceSpec {
                    turbulence_type: *turbulence_type,
                    base_frequency: *base_frequency,
                    num_octaves: *num_octaves,
                    seed: *seed,
                    stitch_tiles: *stitch_tiles,
                    tile_size: *tile_size,
                    filter_scale: *filter_scale,
                },
            ),
            operation @ ImageFilterOperation::Lighting { .. } => {
                self.execute_lighting_filter(operation, input, size, bounds)
            }
            ImageFilterOperation::Image {
                source,
                source_rect,
                destination_rect,
            } => self.execute_filter_image(source, *source_rect, *destination_rect, size),
            ImageFilterOperation::GaussianBlur {
                sigma_x,
                sigma_y,
                edge_mode,
            } => self.gaussian_blur.blur(
                &self.shared.device,
                &self.shared.queue,
                input,
                size,
                GaussianBlurSpec {
                    sigma_x: *sigma_x,
                    sigma_y: *sigma_y,
                    edge_mode: *edge_mode,
                },
            ),
            ImageFilterOperation::DropShadow {
                sigma_x,
                sigma_y,
                offset_x,
                offset_y,
                color,
                opacity,
            } => self.execute_drop_shadow(
                input,
                size,
                [*sigma_x, *sigma_y],
                [*offset_x, *offset_y],
                [
                    f32::from(color.red) / 255.0,
                    f32::from(color.green) / 255.0,
                    f32::from(color.blue) / 255.0,
                    f32::from(color.alpha) / 255.0 * *opacity,
                ],
            ),
            ImageFilterOperation::ColorMatrix { values } => self.color_matrix.apply(
                &self.shared.device,
                &self.shared.queue,
                input,
                size,
                *values,
            ),
            ImageFilterOperation::ComponentTransfer { values } => self.component_transfer.apply(
                &self.shared.device,
                &self.shared.queue,
                input,
                size,
                values,
            ),
            _ => unreachable!("typed Cherenkov special-filter dispatch invariant was violated"),
        }
    }

    fn execute_lighting_filter(
        &self,
        operation: &ImageFilterOperation,
        input: &wgpu::Texture,
        size: RenderSize,
        bounds: Rect,
    ) -> wgpu::Texture {
        let ImageFilterOperation::Lighting {
            specular,
            light_type,
            lighting_color,
            surface_scale,
            constant,
            specular_exponent,
            light_position,
            light_direction,
            light_specular_exponent,
            limiting_cone_angle,
        } = operation
        else {
            unreachable!("typed Cherenkov lighting dispatch invariant was violated");
        };
        self.lighting.apply(
            &self.shared.device,
            &self.shared.queue,
            input,
            size,
            &LightingSpec {
                specular: *specular,
                light_type: *light_type,
                lighting_color: *lighting_color,
                surface_scale: *surface_scale,
                constant: *constant,
                specular_exponent: *specular_exponent,
                light_position: *light_position,
                light_direction: *light_direction,
                light_specular_exponent: *light_specular_exponent,
                limiting_cone_angle: *limiting_cone_angle,
                bounds,
            },
        )
    }

    fn execute_drop_shadow(
        &self,
        input: &wgpu::Texture,
        size: RenderSize,
        sigma: [f32; 2],
        offset: [f32; 2],
        color: [f32; 4],
    ) -> wgpu::Texture {
        let blurred = (sigma[0] > 0.0 || sigma[1] > 0.0).then(|| {
            self.gaussian_blur.blur(
                &self.shared.device,
                &self.shared.queue,
                input,
                size,
                GaussianBlurSpec {
                    sigma_x: sigma[0],
                    sigma_y: sigma[1],
                    edge_mode: 0,
                },
            )
        });
        self.drop_shadow.compose(
            &self.shared.device,
            &self.shared.queue,
            input,
            blurred.as_ref().unwrap_or(input),
            size,
            offset,
            color,
        )
    }

    fn execute_filter_image(
        &self,
        source: &FilterImageSource,
        source_rect: Rect,
        destination_rect: Rect,
        size: RenderSize,
    ) -> wgpu::Texture {
        let (width, height) = source.size();
        let imported = import_external_handle(
            &self.shared.device,
            source.native_handle(),
            width,
            height,
            source.format(),
        );
        self.image_filter.apply(
            &self.shared.device,
            &self.shared.queue,
            imported.texture(),
            size,
            source_rect,
            destination_rect,
        )
    }
}

struct BackdropSource {
    texture: wgpu::Texture,
    source_kind: u32,
}

const SOURCE_KIND_PREMUL_SRGB: u32 = 0;
const SOURCE_KIND_OPAQUE_SRGB: u32 = 1;
const SOURCE_KIND_STRAIGHT_SRGB: u32 = 2;
const SOURCE_KIND_PREMUL_LINEAR_P3: u32 = 3;
const SOURCE_KIND_PREMUL_ENCODED_P3: u32 = 4;
const SOURCE_KIND_PREMUL_LINEAR_SRGB: u32 = 5;
const SOURCE_KIND_OPAQUE_ENCODED_P3: u32 = 6;

const fn source_kind_for_preserved(format: PixelFormat, space: ColorSpace) -> u32 {
    match format {
        PixelFormat::Bgrx8 => match space {
            ColorSpace::DisplayP3 => SOURCE_KIND_OPAQUE_ENCODED_P3,
            _ => SOURCE_KIND_OPAQUE_SRGB,
        },
        PixelFormat::Rgba8Unpremultiplied => SOURCE_KIND_STRAIGHT_SRGB,
        PixelFormat::Rgba16F => match space {
            ColorSpace::LinearSrgb | ColorSpace::ExtendedLinearSrgb => {
                SOURCE_KIND_PREMUL_LINEAR_SRGB
            }
            _ => SOURCE_KIND_PREMUL_LINEAR_P3,
        },
        PixelFormat::Rgb10 | PixelFormat::Rgb10A8 | PixelFormat::Rgba8 | PixelFormat::Bgra8 => {
            match space {
                ColorSpace::DisplayP3 => SOURCE_KIND_PREMUL_ENCODED_P3,
                _ => SOURCE_KIND_PREMUL_SRGB,
            }
        }
    }
}

const fn source_kind_for_external(format: PixelFormat) -> u32 {
    match format {
        PixelFormat::Bgrx8 => SOURCE_KIND_OPAQUE_SRGB,
        PixelFormat::Rgba8Unpremultiplied => SOURCE_KIND_STRAIGHT_SRGB,
        PixelFormat::Rgba16F => SOURCE_KIND_PREMUL_LINEAR_P3,
        PixelFormat::Rgb10 | PixelFormat::Rgb10A8 => SOURCE_KIND_PREMUL_ENCODED_P3,
        PixelFormat::Rgba8 | PixelFormat::Bgra8 => SOURCE_KIND_PREMUL_SRGB,
    }
}

const fn output_color_for(format: PixelFormat, space: ColorSpace) -> OutputColor {
    match (format, space) {
        (PixelFormat::Rgba16F, ColorSpace::LinearSrgb | ColorSpace::ExtendedLinearSrgb) => {
            OutputColor::ExtendedSrgbLinear
        }
        (PixelFormat::Rgba16F, ColorSpace::ExtendedSrgb) => OutputColor::ExtendedSrgb,
        (PixelFormat::Rgba16F, ColorSpace::DisplayP3) => OutputColor::ExtendedDisplayP3,
        (PixelFormat::Rgba16F, _) => OutputColor::LinearDisplayP3,
        (_, ColorSpace::DisplayP3 | ColorSpace::LinearDisplayP3) => OutputColor::DisplayP3,
        (_, ColorSpace::Rec2020) => OutputColor::Bt2100Pq,
        (_, ColorSpace::ExtendedSrgb) => OutputColor::ExtendedSrgb,
        (_, ColorSpace::LinearSrgb | ColorSpace::ExtendedLinearSrgb) => {
            OutputColor::ExtendedSrgbLinear
        }
        (_, ColorSpace::Srgb) => OutputColor::Srgb,
    }
}

const fn is_multipass_destructive_blend(blend: BlendMode) -> bool {
    matches!(
        blend,
        BlendMode::SrcIn | BlendMode::SrcOut | BlendMode::DestAtop
    )
}

const fn is_curved_analytic_clip(shape: &SceneShape) -> bool {
    matches!(shape, SceneShape::RoundedRect(_) | SceneShape::Ellipse(_))
}

fn contains_gpu_content(ops: &[SceneOp]) -> bool {
    ops.iter().any(|op| match op {
        SceneOp::ImageMask { .. }
        | SceneOp::ExternalImage { .. }
        | SceneOp::ExternalPatternStroke { .. }
        | SceneOp::FilteredImage { .. } => true,
        SceneOp::Clip { children, .. }
        | SceneOp::Transform { children, .. }
        | SceneOp::Group { children, .. } => contains_gpu_content(children),
        _ => false,
    })
}

fn contains_path_clip(ops: &[SceneOp]) -> bool {
    ops.iter().any(|op| match op {
        SceneOp::Clip { shape, children } => {
            matches!(shape, SceneShape::Path { .. }) || contains_path_clip(children)
        }
        SceneOp::Transform { children, .. }
        | SceneOp::Group { children, .. }
        | SceneOp::ImageMask { children, .. } => contains_path_clip(children),
        _ => false,
    })
}

fn op_needs_clipped_multipass(
    blend: SceneBlend,
    effective_clips: &[SceneShape],
    is_gpu_content: bool,
) -> bool {
    match blend {
        SceneBlend::PlusDarker => true,
        SceneBlend::Native(native) if is_multipass_destructive_blend(native) => {
            match simplify_clips(effective_clips) {
                SimplifiedClips::Empty => false,
                SimplifiedClips::Shapes(shapes) => {
                    shapes.len() >= 2
                        || (is_gpu_content
                            && shapes.iter().any(|s| matches!(s, SceneShape::Path { .. })))
                }
            }
        }
        SceneBlend::Native(_) => false,
    }
}

fn op_effective_clips_for_multipass(
    op: &SceneOp,
    active_clips: &[SceneShape],
    active_transform: Affine,
) -> Vec<SceneShape> {
    let mut clips = active_clips.to_vec();
    match op {
        SceneOp::Fill {
            shape,
            transform,
            blend,
            ..
        } if blend.is_destructive() => {
            clips.push(shape.transformed(active_transform * *transform));
        }
        SceneOp::CachedImage {
            clip,
            blend: SceneBlend::Native(b),
            ..
        } if b.is_destructive() => {
            clips.push(clip.transformed(active_transform));
        }
        SceneOp::ExternalImage { clip, .. } => {
            clips.push(clip.transformed(active_transform));
        }
        SceneOp::FilteredImage { clip: Some(c), .. } => {
            clips.push(c.transformed(active_transform));
        }
        _ => {}
    }
    clips
}

fn program_needs_multipass(
    ops: &[SceneOp],
    active_clips: &[SceneShape],
    active_transform: Affine,
) -> bool {
    ops.iter().any(|op| match op {
        SceneOp::Clip { shape, children } => {
            let mut next_clips = active_clips.to_vec();
            next_clips.push(shape.transformed(active_transform));
            match simplify_clips(&next_clips) {
                SimplifiedClips::Empty => false,
                SimplifiedClips::Shapes(simplified) => {
                    program_needs_multipass(children, &simplified, active_transform)
                }
            }
        }
        SceneOp::Transform {
            transform,
            children,
        } => program_needs_multipass(children, active_clips, active_transform * *transform),
        SceneOp::Group {
            blend, children, ..
        } => {
            let is_gpu = contains_gpu_content(children);
            op_needs_clipped_multipass(*blend, active_clips, is_gpu)
                || program_needs_multipass(children, &[], active_transform)
        }
        SceneOp::ImageMask { children, .. } => {
            program_needs_multipass(children, &[], active_transform)
        }
        SceneOp::Fill { blend, .. }
        | SceneOp::Stroke { blend, .. }
        | SceneOp::GlyphRun { blend, .. } => {
            let clips = op_effective_clips_for_multipass(op, active_clips, active_transform);
            op_needs_clipped_multipass(SceneBlend::Native(*blend), &clips, false)
        }
        SceneOp::CachedImage { blend, .. } => {
            let clips = op_effective_clips_for_multipass(op, active_clips, active_transform);
            op_needs_clipped_multipass(*blend, &clips, false)
        }
        SceneOp::ExternalImage { blend, .. }
        | SceneOp::ExternalPatternStroke { blend, .. }
        | SceneOp::FilteredImage { blend, .. } => {
            let clips = op_effective_clips_for_multipass(op, active_clips, active_transform);
            op_needs_clipped_multipass(*blend, &clips, true)
        }
        SceneOp::Shadow { .. }
        | SceneOp::CircularArc { .. }
        | SceneOp::Clear { .. }
        | SceneOp::ClearStroke { .. } => false,
    })
}

enum MultipassChunk {
    Normal(Box<SceneOp>),
    PlusDarker {
        clips: Vec<SceneShape>,
        transform: Affine,
        children: Vec<SceneOp>,
    },
    MultiClipDestructive {
        clips: Vec<SceneShape>,
        unclipped_op: Box<SceneOp>,
    },
    NestedGroup {
        clips: Vec<SceneShape>,
        transform: Affine,
        opacity: f32,
        blend: SceneBlend,
        blur_sigma: Option<f32>,
        children: Vec<SceneOp>,
    },
}

#[allow(clippy::too_many_lines)]
fn flatten_multipass(
    ops: &[SceneOp],
    active_clips: &[SceneShape],
    active_transform: Affine,
) -> Vec<MultipassChunk> {
    let mut chunks = Vec::new();
    for op in ops {
        match op {
            SceneOp::Clip { shape, children } => {
                let mut next_clips = active_clips.to_vec();
                next_clips.push(shape.transformed(active_transform));
                let SimplifiedClips::Shapes(simplified) = simplify_clips(&next_clips) else {
                    continue;
                };
                if program_needs_multipass(children, &simplified, active_transform) {
                    chunks.extend(flatten_multipass(children, &simplified, active_transform));
                } else {
                    let wrapped = wrap_single_in_clips_and_transform(
                        active_clips,
                        active_transform,
                        op.clone(),
                    );
                    chunks.push(MultipassChunk::Normal(Box::new(wrapped)));
                }
            }
            SceneOp::Transform {
                transform,
                children,
            } => {
                let next_tf = active_transform * *transform;
                if program_needs_multipass(children, active_clips, next_tf) {
                    chunks.extend(flatten_multipass(children, active_clips, next_tf));
                } else {
                    let wrapped = wrap_single_in_clips_and_transform(
                        active_clips,
                        active_transform,
                        op.clone(),
                    );
                    chunks.push(MultipassChunk::Normal(Box::new(wrapped)));
                }
            }
            SceneOp::Group {
                opacity,
                blend,
                blur_sigma,
                children,
            } => {
                if *blend == SceneBlend::PlusDarker
                    && *opacity >= 1.0
                    && blur_sigma.is_none()
                    && !program_needs_multipass(children, &[], active_transform)
                {
                    chunks.push(MultipassChunk::PlusDarker {
                        clips: active_clips.to_vec(),
                        transform: active_transform,
                        children: children.clone(),
                    });
                } else if program_needs_multipass(children, &[], active_transform)
                    || *blend == SceneBlend::PlusDarker
                {
                    chunks.push(MultipassChunk::NestedGroup {
                        clips: active_clips.to_vec(),
                        transform: active_transform,
                        opacity: *opacity,
                        blend: *blend,
                        blur_sigma: *blur_sigma,
                        children: children.clone(),
                    });
                } else if op_needs_clipped_multipass(
                    *blend,
                    active_clips,
                    contains_gpu_content(children),
                ) {
                    let unclipped = wrap_single_in_transform(active_transform, op.clone());
                    chunks.push(MultipassChunk::MultiClipDestructive {
                        clips: active_clips.to_vec(),
                        unclipped_op: Box::new(unclipped),
                    });
                } else {
                    let wrapped = wrap_single_in_clips_and_transform(
                        active_clips,
                        active_transform,
                        op.clone(),
                    );
                    chunks.push(MultipassChunk::Normal(Box::new(wrapped)));
                }
            }
            SceneOp::Fill { blend, .. }
            | SceneOp::Stroke { blend, .. }
            | SceneOp::GlyphRun { blend, .. } => {
                let clips = op_effective_clips_for_multipass(op, active_clips, active_transform);
                if op_needs_clipped_multipass(SceneBlend::Native(*blend), &clips, false) {
                    let unclipped = wrap_single_in_transform(active_transform, op.clone());
                    chunks.push(MultipassChunk::MultiClipDestructive {
                        clips,
                        unclipped_op: Box::new(unclipped),
                    });
                } else {
                    let wrapped = wrap_single_in_clips_and_transform(
                        active_clips,
                        active_transform,
                        op.clone(),
                    );
                    chunks.push(MultipassChunk::Normal(Box::new(wrapped)));
                }
            }
            SceneOp::CachedImage { blend, .. } => {
                let clips = op_effective_clips_for_multipass(op, active_clips, active_transform);
                if *blend == SceneBlend::PlusDarker {
                    let normal_op = with_normal_blend(op);
                    chunks.push(MultipassChunk::PlusDarker {
                        clips: active_clips.to_vec(),
                        transform: active_transform,
                        children: vec![normal_op],
                    });
                } else if op_needs_clipped_multipass(*blend, &clips, false) {
                    let unclipped = wrap_single_in_transform(active_transform, op.clone());
                    chunks.push(MultipassChunk::MultiClipDestructive {
                        clips,
                        unclipped_op: Box::new(unclipped),
                    });
                } else {
                    let wrapped = wrap_single_in_clips_and_transform(
                        active_clips,
                        active_transform,
                        op.clone(),
                    );
                    chunks.push(MultipassChunk::Normal(Box::new(wrapped)));
                }
            }
            SceneOp::ExternalImage { blend, .. }
            | SceneOp::ExternalPatternStroke { blend, .. }
            | SceneOp::FilteredImage { blend, .. } => {
                let clips = op_effective_clips_for_multipass(op, active_clips, active_transform);
                if *blend == SceneBlend::PlusDarker {
                    let normal_op = with_normal_blend(op);
                    chunks.push(MultipassChunk::PlusDarker {
                        clips: active_clips.to_vec(),
                        transform: active_transform,
                        children: vec![normal_op],
                    });
                } else if op_needs_clipped_multipass(*blend, &clips, true) {
                    let unclipped = wrap_single_in_transform(active_transform, op.clone());
                    chunks.push(MultipassChunk::MultiClipDestructive {
                        clips,
                        unclipped_op: Box::new(unclipped),
                    });
                } else {
                    let wrapped = wrap_single_in_clips_and_transform(
                        active_clips,
                        active_transform,
                        op.clone(),
                    );
                    chunks.push(MultipassChunk::Normal(Box::new(wrapped)));
                }
            }
            other => {
                let wrapped = wrap_single_in_clips_and_transform(
                    active_clips,
                    active_transform,
                    other.clone(),
                );
                chunks.push(MultipassChunk::Normal(Box::new(wrapped)));
            }
        }
    }
    chunks
}

fn with_normal_blend(op: &SceneOp) -> SceneOp {
    let mut cloned = op.clone();
    match &mut cloned {
        SceneOp::CachedImage { blend, .. }
        | SceneOp::ExternalImage { blend, .. }
        | SceneOp::ExternalPatternStroke { blend, .. }
        | SceneOp::FilteredImage { blend, .. } => {
            *blend = SceneBlend::Native(BlendMode::Normal);
        }
        _ => {}
    }
    cloned
}

fn wrap_in_transform(transform: Affine, children: Vec<SceneOp>) -> Vec<SceneOp> {
    if transform == Affine::IDENTITY {
        children
    } else {
        vec![SceneOp::Transform {
            transform,
            children,
        }]
    }
}

fn wrap_single_in_transform(transform: Affine, op: SceneOp) -> SceneOp {
    if transform == Affine::IDENTITY {
        op
    } else {
        SceneOp::Transform {
            transform,
            children: vec![op],
        }
    }
}

fn wrap_in_clips(clips: &[SceneShape], children: Vec<SceneOp>) -> Vec<SceneOp> {
    let mut current = children;
    for clip in clips.iter().rev() {
        current = vec![SceneOp::Clip {
            shape: clip.clone(),
            children: current,
        }];
    }
    current
}

fn wrap_single_in_clips_and_transform(
    clips: &[SceneShape],
    transform: Affine,
    op: SceneOp,
) -> SceneOp {
    let mut current = wrap_single_in_transform(transform, op);
    for clip in clips.iter().rev() {
        current = SceneOp::Clip {
            shape: clip.clone(),
            children: vec![current],
        };
    }
    current
}

fn collect_blur_sigmas(ops: &[SceneOp], out: &mut Vec<f32>) {
    for op in ops {
        match op {
            SceneOp::Group {
                blur_sigma,
                children,
                ..
            } => {
                if let Some(sigma) = blur_sigma {
                    out.push(*sigma);
                }
                collect_blur_sigmas(children, out);
            }
            SceneOp::Clip { children, .. }
            | SceneOp::Transform { children, .. }
            | SceneOp::ImageMask { children, .. } => collect_blur_sigmas(children, out),
            _ => {}
        }
    }
}

fn validate_fonts(
    ops: &[SceneOp],
    fonts: &HashMap<u64, Font>,
    rejected_fonts: &HashSet<u64>,
) -> Result<(), RenderRuntimeError> {
    for op in ops {
        match op {
            SceneOp::GlyphRun { font_id, .. } => {
                if !fonts.contains_key(font_id) && !rejected_fonts.contains(font_id) {
                    return Err(RenderRuntimeError::InvalidFont(*font_id));
                }
            }
            SceneOp::Clip { children, .. }
            | SceneOp::Transform { children, .. }
            | SceneOp::Group { children, .. }
            | SceneOp::ImageMask { children, .. } => {
                validate_fonts(children, fonts, rejected_fonts)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_cached_images(
    ops: &[SceneOp],
    cached_images: &mut CachedImageCache,
) -> Result<(), RenderRuntimeError> {
    for op in ops {
        match op {
            SceneOp::CachedImage {
                source: CachedImageSource::Live(image_id),
                ..
            } => {
                if cached_images.contains(*image_id) {
                    cached_images.touch(*image_id);
                } else if cached_images.was_evicted(*image_id) {
                    tracing::warn!(
                        image_id,
                        "skipping CachedImage draw for LRU-evicted or over-budget image"
                    );
                } else {
                    return Err(RenderRuntimeError::InvalidCachedImage(*image_id));
                }
            }
            SceneOp::Clip { children, .. }
            | SceneOp::Transform { children, .. }
            | SceneOp::Group { children, .. }
            | SceneOp::ImageMask { children, .. } => {
                validate_cached_images(children, cached_images)?;
            }
            _ => {}
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScissorRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PartialPresentMode {
    Replace(ScissorRect),
    ReplaceMulti(Vec<ScissorRect>),
    Blend(ScissorRect),
}

impl PartialPresentMode {
    fn bounding_scissor(&self) -> ScissorRect {
        match self {
            Self::Replace(s) | Self::Blend(s) => *s,
            Self::ReplaceMulti(rects) => union_scissors(rects),
        }
    }
}

fn union_scissors(rects: &[ScissorRect]) -> ScissorRect {
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for r in rects {
        if r.width == 0 || r.height == 0 {
            continue;
        }
        min_x = min_x.min(r.x);
        min_y = min_y.min(r.y);
        max_x = max_x.max(r.x.saturating_add(r.width));
        max_y = max_y.max(r.y.saturating_add(r.height));
    }
    if min_x >= max_x || min_y >= max_y {
        ScissorRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        }
    } else {
        ScissorRect {
            x: min_x,
            y: min_y,
            width: max_x - min_x,
            height: max_y - min_y,
        }
    }
}

fn scissor_to_rect(scissor: ScissorRect) -> Rect {
    Rect::new(
        f64::from(scissor.x),
        f64::from(scissor.y),
        f64::from(scissor.x.saturating_add(scissor.width)),
        f64::from(scissor.y.saturating_add(scissor.height)),
    )
}

fn scissors_are_pairwise_disjoint(rects: &[ScissorRect]) -> bool {
    for (i, a) in rects.iter().enumerate() {
        let ax1 = a.x.saturating_add(a.width);
        let ay1 = a.y.saturating_add(a.height);
        for b in &rects[i + 1..] {
            let bx1 = b.x.saturating_add(b.width);
            let by1 = b.y.saturating_add(b.height);
            let overlaps = a.x < bx1 && b.x < ax1 && a.y < by1 && b.y < ay1;
            if overlaps {
                return false;
            }
        }
    }
    true
}

fn blur_halo_pad_px(ops: &[SceneOp]) -> u32 {
    fn max_sigma(ops: &[SceneOp]) -> f32 {
        let mut best = 0.0_f32;
        for op in ops {
            match op {
                SceneOp::Group {
                    blur_sigma,
                    children,
                    ..
                } => {
                    if let Some(sigma) = blur_sigma {
                        best = best.max(*sigma);
                    }
                    best = best.max(max_sigma(children));
                }
                SceneOp::Clip { children, .. }
                | SceneOp::Transform { children, .. }
                | SceneOp::ImageMask { children, .. } => {
                    best = best.max(max_sigma(children));
                }
                _ => {}
            }
        }
        best
    }
    let sigma = max_sigma(ops);
    if sigma <= 0.0 || !sigma.is_finite() {
        0
    } else {
        (sigma * 4.0).ceil().to_u32().unwrap_or(u32::MAX)
    }
}

fn cropped_dirty_surface(
    scissor: ScissorRect,
    target_size: RenderSize,
    blur_pad: u32,
) -> Option<(RenderSize, (u32, u32))> {
    if blur_pad > 0 || scissor.width == 0 || scissor.height == 0 {
        return None;
    }
    let tw = target_size.width.get();
    let th = target_size.height.get();
    if scissor.x > u32::from(u16::MAX) || scissor.y > u32::from(u16::MAX) {
        return None;
    }
    let bucket = |v: u32, max_v: u32| -> u32 {
        let p = v.max(256).next_power_of_two();
        p.min(max_v)
    };
    let bw = bucket(scissor.width, tw);
    let bh = bucket(scissor.height, th);
    if u64::from(bw) * u64::from(bh) * 4 > u64::from(tw) * u64::from(th) * 3 {
        return None;
    }
    Some((
        RenderSize {
            width: NonZeroU32::new(bw)?,
            height: NonZeroU32::new(bh)?,
        },
        (scissor.x, scissor.y),
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ProgramOverwrite {
    Partial,
    LeadingFullClear,
    FullOpaqueFill,
    ScopedLeadingClear(ScissorRect),
    ScopedFullOpaqueFill(ScissorRect),
    MultiScopedReplace(Vec<ScissorRect>),
}

fn axis_aligned_device_rect(shape: &SceneShape, transform: Affine) -> Option<Rect> {
    let SceneShape::Rect(rect) = shape else {
        return None;
    };
    let coeffs = transform.as_coeffs();
    if coeffs[1].abs() > 1e-6 || coeffs[2].abs() > 1e-6 {
        return None;
    }
    let normalized = rect.abs();
    let p0 = transform * kurbo::Point::new(normalized.x0, normalized.y0);
    let p1 = transform * kurbo::Point::new(normalized.x1, normalized.y1);
    Some(Rect::new(
        p0.x.min(p1.x),
        p0.y.min(p1.y),
        p0.x.max(p1.x),
        p0.y.max(p1.y),
    ))
}

fn exact_integer_scissor(rect: Rect, target: Rect) -> Option<ScissorRect> {
    let clipped = rect.intersect(target);
    if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
        return None;
    }
    let x0 = clipped.x0.round();
    let y0 = clipped.y0.round();
    let x1 = clipped.x1.round();
    let y1 = clipped.y1.round();
    if (clipped.x0 - x0).abs() > 1e-4
        || (clipped.y0 - y0).abs() > 1e-4
        || (clipped.x1 - x1).abs() > 1e-4
        || (clipped.y1 - y1).abs() > 1e-4
    {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (x, y, width, height) = (
        x0.max(0.0) as u32,
        y0.max(0.0) as u32,
        (x1 - x0).max(0.0) as u32,
        (y1 - y0).max(0.0) as u32,
    );
    if width == 0 || height == 0 {
        return None;
    }
    Some(ScissorRect {
        x,
        y,
        width,
        height,
    })
}

fn unwrap_full_target_ops(ops: &[SceneOp], target_size: RenderSize) -> &[SceneOp] {
    let target_rect = Rect::new(
        0.0,
        0.0,
        f64::from(target_size.width.get()),
        f64::from(target_size.height.get()),
    );
    let mut slice = ops;
    loop {
        if slice.len() == 1 {
            match &slice[0] {
                SceneOp::Clip { shape, children }
                    if axis_aligned_rect_covers(shape, Affine::IDENTITY, target_rect) =>
                {
                    slice = children;
                    continue;
                }
                SceneOp::Transform {
                    transform,
                    children,
                } if *transform == Affine::IDENTITY => {
                    slice = children;
                    continue;
                }
                _ => {}
            }
        }
        break;
    }
    slice
}

fn rects_nearly_equal(a: Rect, b: Rect) -> bool {
    (a.x0 - b.x0).abs() <= 1e-4
        && (a.y0 - b.y0).abs() <= 1e-4
        && (a.x1 - b.x1).abs() <= 1e-4
        && (a.y1 - b.y1).abs() <= 1e-4
}

fn peel_leading_external_blits(
    ops: &[SceneOp],
    target_size: RenderSize,
) -> Option<(usize, &[SceneOp])> {
    let slice = unwrap_full_target_ops(ops, target_size);
    let full_rect = full_target_scissor(target_size);
    let target_rect = Rect::new(
        0.0,
        0.0,
        f64::from(target_size.width.get()),
        f64::from(target_size.height.get()),
    );
    let mut prefix = 0usize;
    while prefix < slice.len() {
        match &slice[prefix] {
            SceneOp::ExternalImage { .. } => {
                try_extract_external_blit(
                    &slice[prefix],
                    Affine::IDENTITY,
                    1.0,
                    target_rect,
                    full_rect,
                    target_rect,
                )?;
                prefix += 1;
            }
            SceneOp::Clear { shape, transform } if prefix + 1 < slice.len() => {
                let Some(clear_rect) = axis_aligned_device_rect(shape, *transform) else {
                    break;
                };
                let SceneOp::ExternalImage { clip, .. } = &slice[prefix + 1] else {
                    break;
                };
                let Some(ext_rect) = axis_aligned_device_rect(clip, Affine::IDENTITY) else {
                    break;
                };
                let clear_clamped = clear_rect.intersect(target_rect);
                let ext_clamped = ext_rect.intersect(target_rect);
                if !rects_nearly_equal(clear_clamped, ext_clamped)
                    || exact_integer_scissor(ext_clamped, target_rect).is_none()
                {
                    break;
                }
                try_extract_external_blit(
                    &slice[prefix + 1],
                    Affine::IDENTITY,
                    1.0,
                    target_rect,
                    full_rect,
                    target_rect,
                )?;
                prefix += 2;
            }
            _ => break,
        }
    }
    if prefix == 0 || prefix >= slice.len() {
        return None;
    }
    Some((prefix, &slice[prefix..]))
}

fn peel_leading_bg_and_inner_clip(
    ops: &[SceneOp],
    target_size: RenderSize,
) -> Option<(Option<WorkingColor>, ScissorRect, &[SceneOp])> {
    let full_rect = full_target_scissor(target_size);
    let target_rect = Rect::new(
        0.0,
        0.0,
        f64::from(target_size.width.get()),
        f64::from(target_size.height.get()),
    );
    let slice = unwrap_full_target_ops(ops, target_size);

    let (bg, mut rem) = match slice {
        [
            SceneOp::Fill {
                shape,
                transform,
                paint: Paint::Solid(color),
                blend: BlendMode::Normal,
            },
            rest @ SceneOp::Clip { .. },
        ] if color.components[3] >= 1.0 - 1e-6
            && axis_aligned_rect_covers(shape, *transform, target_rect) =>
        {
            (Some(*color), std::slice::from_ref(rest))
        }
        [SceneOp::Clip { .. }] => (None, slice),
        _ => return None,
    };

    let mut scissor = full_rect;
    let mut active_rect = target_rect;
    while let [SceneOp::Clip { shape, children }] = rem {
        let Some(device_rect) = axis_aligned_device_rect(shape, Affine::IDENTITY) else {
            break;
        };
        let Some(next) = exact_integer_scissor(device_rect, active_rect) else {
            break;
        };
        scissor = next;
        active_rect = Rect::new(
            f64::from(scissor.x),
            f64::from(scissor.y),
            f64::from(scissor.x + scissor.width),
            f64::from(scissor.y + scissor.height),
        );
        rem = children;
    }

    if scissor.width == 0
        || scissor.height == 0
        || (scissor.width == full_rect.width && scissor.height == full_rect.height)
    {
        return None;
    }
    if blur_halo_pad_px(rem) > 0 {
        return None;
    }
    Some((bg, scissor, rem))
}

fn outer_integer_clip_rect_ops(
    ops: &[SceneOp],
    active_transform: Affine,
    target: Rect,
) -> Option<ScissorRect> {
    if ops.len() != 1 {
        return None;
    }
    match &ops[0] {
        SceneOp::Transform {
            transform,
            children,
        } => outer_integer_clip_rect_ops(children, active_transform * *transform, target),
        SceneOp::Clip { shape, children } => {
            let device_rect = axis_aligned_device_rect(shape, active_transform)?;
            let clamped = device_rect.intersect(target);
            if let Some(inner) = outer_integer_clip_rect_ops(children, active_transform, clamped) {
                return Some(inner);
            }
            exact_integer_scissor(device_rect, target)
        }
        _ => None,
    }
}

fn outer_integer_clip_rect(ops: &[SceneOp], size: RenderSize) -> Option<ScissorRect> {
    let target = Rect::new(
        0.0,
        0.0,
        f64::from(size.width.get()),
        f64::from(size.height.get()),
    );
    outer_integer_clip_rect_ops(ops, Affine::IDENTITY, target)
}

fn axis_aligned_rect_covers(shape: &SceneShape, transform: Affine, target: Rect) -> bool {
    let Some(covered) = axis_aligned_device_rect(shape, transform) else {
        return false;
    };
    rect_contains_rect(covered, target)
}

fn paint_is_opaque(paint: &Paint) -> bool {
    match paint {
        Paint::Solid(color) => color.components[3] >= 1.0 - 1e-6,
        _ => false,
    }
}

#[allow(clippy::too_many_lines)]
fn analyze_ops_overwrite(
    ops: &[SceneOp],
    active_transform: Affine,
    target: Rect,
) -> ProgramOverwrite {
    let Some(first) = ops.first() else {
        return ProgramOverwrite::Partial;
    };
    match first {
        SceneOp::Clear { shape, transform } => {
            if axis_aligned_rect_covers(shape, active_transform * *transform, target) {
                ProgramOverwrite::LeadingFullClear
            } else {
                ProgramOverwrite::Partial
            }
        }
        SceneOp::Fill {
            shape,
            transform,
            paint,
            blend,
        } => {
            if *blend == BlendMode::Normal
                && paint_is_opaque(paint)
                && axis_aligned_rect_covers(shape, active_transform * *transform, target)
            {
                ProgramOverwrite::FullOpaqueFill
            } else {
                ProgramOverwrite::Partial
            }
        }
        SceneOp::Clip { shape, children } => {
            if axis_aligned_rect_covers(shape, active_transform, target) {
                analyze_ops_overwrite(children, active_transform, target)
            } else if ops.len() == 1
                && let Some(device_rect) = axis_aligned_device_rect(shape, active_transform)
                && let Some(scissor) = exact_integer_scissor(device_rect, target)
            {
                let clipped_target = Rect::new(
                    f64::from(scissor.x),
                    f64::from(scissor.y),
                    f64::from(scissor.x + scissor.width),
                    f64::from(scissor.y + scissor.height),
                );
                match analyze_ops_overwrite(children, active_transform, clipped_target) {
                    ProgramOverwrite::LeadingFullClear => {
                        ProgramOverwrite::ScopedLeadingClear(scissor)
                    }
                    ProgramOverwrite::FullOpaqueFill => {
                        ProgramOverwrite::ScopedFullOpaqueFill(scissor)
                    }
                    ProgramOverwrite::ScopedLeadingClear(inner) => {
                        ProgramOverwrite::ScopedLeadingClear(inner)
                    }
                    ProgramOverwrite::ScopedFullOpaqueFill(inner) => {
                        ProgramOverwrite::ScopedFullOpaqueFill(inner)
                    }
                    ProgramOverwrite::MultiScopedReplace(rects) => {
                        ProgramOverwrite::MultiScopedReplace(rects)
                    }
                    ProgramOverwrite::Partial => ProgramOverwrite::Partial,
                }
            } else if ops.len() >= 2 {
                let mut rects = Vec::with_capacity(ops.len());
                let mut all_scoped = true;
                for op in ops {
                    match analyze_ops_overwrite(std::slice::from_ref(op), active_transform, target)
                    {
                        ProgramOverwrite::ScopedLeadingClear(r)
                        | ProgramOverwrite::ScopedFullOpaqueFill(r) => rects.push(r),
                        ProgramOverwrite::MultiScopedReplace(mut sub) => rects.append(&mut sub),
                        _ => {
                            all_scoped = false;
                            break;
                        }
                    }
                }
                if all_scoped && !rects.is_empty() && scissors_are_pairwise_disjoint(&rects) {
                    ProgramOverwrite::MultiScopedReplace(rects)
                } else {
                    ProgramOverwrite::Partial
                }
            } else {
                ProgramOverwrite::Partial
            }
        }
        SceneOp::Transform {
            transform,
            children,
        } => {
            if ops.len() == 1 {
                analyze_ops_overwrite(children, active_transform * *transform, target)
            } else {
                let mut rects = Vec::with_capacity(ops.len());
                let mut all_scoped = true;
                for op in ops {
                    match analyze_ops_overwrite(std::slice::from_ref(op), active_transform, target)
                    {
                        ProgramOverwrite::ScopedLeadingClear(r)
                        | ProgramOverwrite::ScopedFullOpaqueFill(r) => rects.push(r),
                        ProgramOverwrite::MultiScopedReplace(mut sub) => rects.append(&mut sub),
                        _ => {
                            all_scoped = false;
                            break;
                        }
                    }
                }
                if all_scoped && !rects.is_empty() && scissors_are_pairwise_disjoint(&rects) {
                    ProgramOverwrite::MultiScopedReplace(rects)
                } else {
                    let result =
                        analyze_ops_overwrite(children, active_transform * *transform, target);
                    if matches!(
                        result,
                        ProgramOverwrite::ScopedLeadingClear(_)
                            | ProgramOverwrite::ScopedFullOpaqueFill(_)
                            | ProgramOverwrite::MultiScopedReplace(_)
                    ) {
                        ProgramOverwrite::Partial
                    } else {
                        result
                    }
                }
            }
        }
        _ => ProgramOverwrite::Partial,
    }
}

fn analyze_program_overwrite(ops: &[SceneOp], size: RenderSize) -> ProgramOverwrite {
    let target = Rect::new(
        0.0,
        0.0,
        f64::from(size.width.get()),
        f64::from(size.height.get()),
    );
    analyze_ops_overwrite(ops, Affine::IDENTITY, target)
}

fn strip_leading_full_clear_ops(
    ops: &[SceneOp],
    active_transform: Affine,
    target: Rect,
) -> Vec<SceneOp> {
    let Some((first, rest)) = ops.split_first() else {
        return Vec::new();
    };
    match first {
        SceneOp::Clear { shape, transform }
            if axis_aligned_rect_covers(shape, active_transform * *transform, target) =>
        {
            rest.to_vec()
        }
        SceneOp::Clip { shape, children }
            if axis_aligned_rect_covers(shape, active_transform, target) =>
        {
            let stripped_children =
                strip_leading_full_clear_ops(children, active_transform, target);
            let mut out = Vec::with_capacity(ops.len());
            if !stripped_children.is_empty() {
                out.push(SceneOp::Clip {
                    shape: shape.clone(),
                    children: stripped_children,
                });
            }
            out.extend_from_slice(rest);
            out
        }
        SceneOp::Transform {
            transform,
            children,
        } => {
            let stripped_children =
                strip_leading_full_clear_ops(children, active_transform * *transform, target);
            let mut out = Vec::with_capacity(ops.len());
            if !stripped_children.is_empty() {
                out.push(SceneOp::Transform {
                    transform: *transform,
                    children: stripped_children,
                });
            }
            out.extend_from_slice(rest);
            out
        }
        _ => ops.to_vec(),
    }
}

fn strip_leading_full_clear(ops: &[SceneOp], size: RenderSize) -> Vec<SceneOp> {
    let target = Rect::new(
        0.0,
        0.0,
        f64::from(size.width.get()),
        f64::from(size.height.get()),
    );
    strip_leading_full_clear_ops(ops, Affine::IDENTITY, target)
}

fn strip_leading_scoped_clear(ops: &[SceneOp], scissor: ScissorRect) -> Vec<SceneOp> {
    let target = Rect::new(
        f64::from(scissor.x),
        f64::from(scissor.y),
        f64::from(scissor.x + scissor.width),
        f64::from(scissor.y + scissor.height),
    );
    strip_leading_full_clear_ops(ops, Affine::IDENTITY, target)
}

fn strip_leading_multi_scoped_clears_ops(
    ops: &[SceneOp],
    active_transform: Affine,
    target: Rect,
) -> Vec<SceneOp> {
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        match op {
            SceneOp::Clip { shape, children } => {
                if let Some(device_rect) = axis_aligned_device_rect(shape, active_transform)
                    && let Some(scissor) = exact_integer_scissor(device_rect, target)
                {
                    let clipped_target = Rect::new(
                        f64::from(scissor.x),
                        f64::from(scissor.y),
                        f64::from(scissor.x + scissor.width),
                        f64::from(scissor.y + scissor.height),
                    );
                    let stripped_children =
                        strip_leading_full_clear_ops(children, active_transform, clipped_target);
                    if !stripped_children.is_empty() {
                        out.push(SceneOp::Clip {
                            shape: shape.clone(),
                            children: stripped_children,
                        });
                    }
                } else {
                    out.push(op.clone());
                }
            }
            SceneOp::Transform {
                transform,
                children,
            } => {
                let stripped_children = strip_leading_multi_scoped_clears_ops(
                    children,
                    active_transform * *transform,
                    target,
                );
                if !stripped_children.is_empty() {
                    out.push(SceneOp::Transform {
                        transform: *transform,
                        children: stripped_children,
                    });
                }
            }
            _ => out.push(op.clone()),
        }
    }
    out
}

fn strip_leading_multi_scoped_clears(ops: &[SceneOp], size: RenderSize) -> Vec<SceneOp> {
    let target = Rect::new(
        0.0,
        0.0,
        f64::from(size.width.get()),
        f64::from(size.height.get()),
    );
    strip_leading_multi_scoped_clears_ops(ops, Affine::IDENTITY, target)
}

fn is_pure_vector_op(op: &SceneOp) -> bool {
    match op {
        SceneOp::Shadow { .. } | SceneOp::CircularArc { .. } => true,
        SceneOp::Fill { blend, .. }
        | SceneOp::Stroke { blend, .. }
        | SceneOp::GlyphRun { blend, .. } => *blend == BlendMode::Normal,
        SceneOp::CachedImage { blend, .. } => {
            matches!(blend, SceneBlend::Native(BlendMode::Normal))
        }
        SceneOp::Clip { children, .. } | SceneOp::Transform { children, .. } => {
            is_pure_vector_slice(children)
        }
        SceneOp::Group {
            blend: SceneBlend::Native(BlendMode::Normal),
            children,
            ..
        } => is_pure_vector_slice(children),
        SceneOp::Clear { .. }
        | SceneOp::ClearStroke { .. }
        | SceneOp::Group { .. }
        | SceneOp::ImageMask { .. }
        | SceneOp::ExternalImage { .. }
        | SceneOp::ExternalPatternStroke { .. }
        | SceneOp::FilteredImage { .. } => false,
    }
}

fn is_pure_vector_slice(ops: &[SceneOp]) -> bool {
    ops.iter().all(is_pure_vector_op)
}

fn contains_gpu_cached_image_op(op: &SceneOp, cached_images: &CachedImageCache) -> bool {
    match op {
        SceneOp::CachedImage { source, .. } => match source {
            CachedImageSource::Live(id) => cached_images.is_gpu_texture(*id),
            CachedImageSource::CanvasSnapshot { .. } => true,
        },
        SceneOp::Clip { children, .. }
        | SceneOp::Transform { children, .. }
        | SceneOp::Group { children, .. }
        | SceneOp::ImageMask { children, .. } => {
            contains_gpu_cached_image_slice(children, cached_images)
        }
        _ => false,
    }
}

fn contains_gpu_cached_image_slice(ops: &[SceneOp], cached_images: &CachedImageCache) -> bool {
    ops.iter()
        .any(|op| contains_gpu_cached_image_op(op, cached_images))
}

fn is_src_over_op(op: &SceneOp) -> bool {
    match op {
        SceneOp::Shadow { .. } | SceneOp::CircularArc { .. } | SceneOp::FilteredImage { .. } => {
            true
        }
        SceneOp::Fill { blend, .. }
        | SceneOp::Stroke { blend, .. }
        | SceneOp::GlyphRun { blend, .. } => *blend == BlendMode::Normal,
        SceneOp::CachedImage { blend, .. } | SceneOp::ExternalImage { blend, .. } => {
            matches!(blend, SceneBlend::Native(BlendMode::Normal))
        }
        SceneOp::Clip { children, .. }
        | SceneOp::Transform { children, .. }
        | SceneOp::ImageMask { children, .. }
        | SceneOp::Group {
            blend: SceneBlend::Native(BlendMode::Normal),
            children,
            ..
        } => is_src_over_only(children),
        SceneOp::Clear { .. }
        | SceneOp::ClearStroke { .. }
        | SceneOp::Group { .. }
        | SceneOp::ExternalPatternStroke { .. } => false,
    }
}

fn is_src_over_only(ops: &[SceneOp]) -> bool {
    ops.iter().all(is_src_over_op)
}

fn fast_shape_control_bbox(shape: &SceneShape) -> Rect {
    match shape {
        SceneShape::Rect(rect) => rect.abs(),
        SceneShape::RoundedRect(rr) => rr.rect().abs(),
        SceneShape::Ellipse(ellipse) => ellipse.bounding_box(),
        SceneShape::Line(line) => Rect::from_points(line.p0, line.p1),
        SceneShape::Path { path, .. } => {
            let mut min_x = f64::INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            let mut push = |p: Point| {
                min_x = min_x.min(p.x);
                min_y = min_y.min(p.y);
                max_x = max_x.max(p.x);
                max_y = max_y.max(p.y);
            };
            for el in path.elements() {
                match *el {
                    PathEl::MoveTo(p) | PathEl::LineTo(p) => push(p),
                    PathEl::QuadTo(c, p) => {
                        push(c);
                        push(p);
                    }
                    PathEl::CurveTo(c1, c2, p) => {
                        push(c1);
                        push(c2);
                        push(p);
                    }
                    PathEl::ClosePath => {}
                }
            }
            if min_x.is_finite() {
                Rect::new(min_x, min_y, max_x, max_y)
            } else {
                Rect::ZERO
            }
        }
    }
}

fn simple_op_transform(op: &SceneOp) -> Option<Affine> {
    match op {
        SceneOp::Fill {
            transform,
            blend: BlendMode::Normal,
            ..
        }
        | SceneOp::Stroke {
            transform,
            blend: BlendMode::Normal,
            ..
        }
        | SceneOp::Shadow { transform, .. }
        | SceneOp::GlyphRun {
            transform,
            blend: BlendMode::Normal,
            ..
        } => Some(*transform),
        SceneOp::CircularArc { .. } => Some(Affine::IDENTITY),
        _ => None,
    }
}

fn record_simple_op_untransformed(
    r: &mut StaticRecorder,
    op: &SceneOp,
    fonts: &HashMap<u64, Font>,
) {
    match op {
        SceneOp::Fill { shape, paint, .. } => record_shape_fill(r, shape, paint.clone()),
        SceneOp::Stroke {
            shape,
            stroke,
            paint,
            ..
        } => record_shape_stroke(r, shape, stroke.clone(), paint.clone()),
        SceneOp::Shadow { shape, shadow, .. } => record_shape_shadow(r, shape, *shadow),
        SceneOp::CircularArc {
            center,
            radius,
            half_width,
            start_angle,
            sweep_angle,
            srgb,
            filled,
        } => record_circular_arc(
            r,
            *center,
            *radius,
            *half_width,
            *start_angle,
            *sweep_angle,
            *srgb,
            *filled,
        ),
        SceneOp::GlyphRun {
            font_id,
            size,
            glyphs,
            variations,
            oblique_skew,
            bold_px,
            paint,
            ..
        } => {
            let Some(font) = fonts.get(font_id) else {
                return;
            };
            let run = build_glyph_run(
                font.id(),
                *size,
                glyphs,
                variations,
                *oblique_skew,
                GlyphStyle::Fill,
            );
            r.glyphs(run, paint.clone());
            if *bold_px > 0.0 {
                let bold_run = build_glyph_run(
                    font.id(),
                    *size,
                    glyphs,
                    variations,
                    *oblique_skew,
                    GlyphStyle::Stroke(kurbo::Stroke::new(f64::from(*bold_px))),
                );
                r.glyphs(bold_run, paint.clone());
            }
        }
        _ => unreachable!("record_simple_op_untransformed only handles simple_op_transform ops"),
    }
}

#[allow(clippy::too_many_arguments)]
fn record_vector_op_slice(
    r: &mut StaticRecorder,
    ops: &[SceneOp],
    in_curved_clip: bool,
    surface_bounds: Option<Rect>,
    active_transform: Affine,
    fonts: &HashMap<u64, Font>,
    cached_images: &CachedImageCache,
    blur_map: &HashMap<u32, FilterId>,
) {
    let mut i = 0;
    while i < ops.len() {
        if let Some(transform) = simple_op_transform(&ops[i]) {
            if transform == Affine::IDENTITY {
                record_simple_op_untransformed(r, &ops[i], fonts);
                i += 1;
                continue;
            }
            let mut end = i + 1;
            while end < ops.len() && simple_op_transform(&ops[end]) == Some(transform) {
                end += 1;
            }
            r.transform(transform, |r| {
                for op in &ops[i..end] {
                    record_simple_op_untransformed(r, op, fonts);
                }
            });
            i = end;
            continue;
        }
        record_vector_op(
            r,
            &ops[i],
            in_curved_clip,
            surface_bounds,
            active_transform,
            fonts,
            cached_images,
            blur_map,
        );
        i += 1;
    }
}

fn record_vector_ops_offset(
    ops: &[SceneOp],
    src_origin: (u32, u32),
    visible_bounds: Rect,
    fonts: &HashMap<u64, Font>,
    cached_images: &CachedImageCache,
    blur_map: &HashMap<u32, FilterId>,
) -> Picture {
    let surface_bounds = Some(visible_bounds);
    if src_origin == (0, 0) {
        return Picture::record(|r| {
            record_vector_op_slice(
                r,
                ops,
                false,
                surface_bounds,
                Affine::IDENTITY,
                fonts,
                cached_images,
                blur_map,
            );
        });
    }
    let shift = Affine::translate((-f64::from(src_origin.0), -f64::from(src_origin.1)));
    Picture::record(|r| {
        r.transform(shift, |r| {
            record_vector_op_slice(
                r,
                ops,
                false,
                surface_bounds,
                Affine::IDENTITY,
                fonts,
                cached_images,
                blur_map,
            );
        });
    })
}

#[allow(clippy::too_many_arguments)]
fn record_vector_ops_in_clips(
    r: &mut StaticRecorder,
    ops: &[SceneOp],
    clips: &[SceneShape],
    in_curved_clip: bool,
    transform: Affine,
    fonts: &HashMap<u64, Font>,
    cached_images: &CachedImageCache,
    blur_map: &HashMap<u32, FilterId>,
) {
    if let Some((first, rest)) = clips.split_first() {
        if in_curved_clip && matches!(first, SceneShape::Path { .. }) {
            // Isolate path clips inside curved analytic clips (RoundedRect /
            // Ellipse) via DestIn vector masking so Cherenkov's `run_clipped`
            // never merges a ClipMask onto the curved analytic DeviceClip and
            // clobbers its aspect/exponent fields.
            r.group(Group::new(), |r| {
                record_vector_ops_in_clips(
                    r,
                    ops,
                    rest,
                    false,
                    transform,
                    fonts,
                    cached_images,
                    blur_map,
                );
                r.group(Group::new().blend(BlendMode::DestIn), |r| {
                    record_shape_fill(r, first, Paint::Solid(WorkingColor::WHITE));
                });
            });
        } else {
            let next_curved = in_curved_clip || is_curved_analytic_clip(first);
            record_shape_clip(r, first, |r| {
                record_vector_ops_in_clips(
                    r,
                    ops,
                    rest,
                    next_curved,
                    transform,
                    fonts,
                    cached_images,
                    blur_map,
                );
            });
        }
    } else if transform == Affine::IDENTITY {
        record_vector_op_slice(
            r,
            ops,
            in_curved_clip,
            None,
            Affine::IDENTITY,
            fonts,
            cached_images,
            blur_map,
        );
    } else {
        r.transform(transform, |r| {
            record_vector_op_slice(
                r,
                ops,
                in_curved_clip,
                None,
                Affine::IDENTITY,
                fonts,
                cached_images,
                blur_map,
            );
        });
    }
}

fn record_vector_ops_with_context(
    ops: &[SceneOp],
    clips: &[SceneShape],
    transform: Affine,
    fonts: &HashMap<u64, Font>,
    cached_images: &CachedImageCache,
    blur_map: &HashMap<u32, FilterId>,
) -> Picture {
    Picture::record(|r| {
        record_vector_ops_in_clips(
            r,
            ops,
            clips,
            false,
            transform,
            fonts,
            cached_images,
            blur_map,
        );
    })
}

/// Returns whether lowering `ops` directly into a wrapper `Clip` or `Transform`
/// Cherenkov `Layer` would emit an unisolated non-`Normal` child `Layer`.
///
/// In Cherenkov's `Surface` tree, any non-root `Layer` whose direct child has
/// `blend != BlendMode::Normal` sets `blends_within() == true` and isolates
/// itself into an empty scratch target. Wrapping non-`Normal` ops in a
/// `Clip`/`Transform` `Layer` would therefore steal the isolation boundary from
/// the enclosing transparency group and make blends like `DestIn` (CSS
/// `mask-image`) composite against transparent black instead of the group's
/// prior contents.
fn contains_unisolated_blend(ops: &[SceneOp]) -> bool {
    ops.iter().any(|op| match op {
        SceneOp::Fill { blend, .. }
        | SceneOp::Stroke { blend, .. }
        | SceneOp::GlyphRun { blend, .. } => *blend != BlendMode::Normal,
        SceneOp::Clear { .. } | SceneOp::ClearStroke { .. } => true,
        SceneOp::Group { blend, .. }
        | SceneOp::CachedImage { blend, .. }
        | SceneOp::ExternalImage { blend, .. }
        | SceneOp::ExternalPatternStroke { blend, .. }
        | SceneOp::FilteredImage { blend, .. } => !blend.is_default(),
        SceneOp::Clip { children, .. } | SceneOp::Transform { children, .. } => {
            contains_unisolated_blend(children)
        }
        SceneOp::Shadow { .. } | SceneOp::CircularArc { .. } | SceneOp::ImageMask { .. } => false,
    })
}

/// Returns whether `ops` contains any inner clip, group, or full-surface GPU
/// content producer that could allocate a nested isolation scratch larger than
/// an outer destructive clip region.
fn contains_nested_clip_or_gpu_content(ops: &[SceneOp]) -> bool {
    ops.iter().any(|op| match op {
        SceneOp::Clip { .. }
        | SceneOp::Group { .. }
        | SceneOp::ImageMask { .. }
        | SceneOp::ExternalImage { .. }
        | SceneOp::ExternalPatternStroke { .. }
        | SceneOp::FilteredImage { .. } => true,
        SceneOp::Transform { children, .. } => contains_nested_clip_or_gpu_content(children),
        SceneOp::Fill { .. }
        | SceneOp::Stroke { .. }
        | SceneOp::Shadow { .. }
        | SceneOp::CircularArc { .. }
        | SceneOp::GlyphRun { .. }
        | SceneOp::CachedImage { .. }
        | SceneOp::Clear { .. }
        | SceneOp::ClearStroke { .. } => false,
    })
}

enum SimplifiedClips {
    Empty,
    Shapes(Vec<SceneShape>),
}

fn shape_bounding_box(shape: &SceneShape) -> Rect {
    match shape {
        SceneShape::Rect(rect) => rect.abs(),
        SceneShape::RoundedRect(rr) => rr.rect().abs(),
        SceneShape::Ellipse(ellipse) => ellipse.bounding_box().abs(),
        SceneShape::Line(line) => line.bounding_box().abs(),
        SceneShape::Path { path, .. } => path.bounding_box().abs(),
    }
}

fn rect_contains_rect(outer: Rect, inner: Rect) -> bool {
    outer.x0 <= inner.x0 && outer.y0 <= inner.y0 && outer.x1 >= inner.x1 && outer.y1 >= inner.y1
}

fn polygon_has_only_isolated_tips(shape: &SceneShape, transform: Affine, interior: Rect) -> bool {
    let SceneShape::Path { path, .. } = shape else {
        return false;
    };
    let [PathEl::MoveTo(first), edges @ .., PathEl::ClosePath] = path.elements() else {
        return false;
    };
    // Cherenkov's analytic polygon representation has room for eight vertices.
    if !(2..=7).contains(&edges.len()) {
        return false;
    }
    let inside = |point| interior.contains_rect(Rect::from_points(point, point));
    let first_inside = inside(transform * *first);
    let mut previous_inside = first_inside;
    for edge in edges {
        let PathEl::LineTo(point) = edge else {
            return false;
        };
        let current_inside = inside(transform * *point);
        if !previous_inside && !current_inside {
            return false;
        }
        previous_inside = current_inside;
    }
    previous_inside || first_inside
}

fn clip_contains_draws(clip: Rect, transform: Affine, children: &[SceneOp]) -> bool {
    let [_, b, c, _, _, _] = transform.as_coeffs();
    if b != 0.0 || c != 0.0 || clip.is_zero_area() {
        return false;
    }
    // A separately sampled mask can still affect fractional edge pixels.
    let interior = clip.trunc();
    children.iter().all(|op| {
        match op {
            SceneOp::Fill {
                shape,
                transform: local,
                blend: BlendMode::Normal,
                ..
            } => {
                let device = transform * *local;
                let bounds = device.transform_rect_bbox(fast_shape_control_bbox(shape));
                // A contained polygon can touch the fractional edge at a
                // vertex without losing area. Keep clips along entire edges.
                interior.contains_rect(bounds)
                    || (clip.contains_rect(bounds)
                        && polygon_has_only_isolated_tips(shape, device, interior))
            }
            // An SVG viewport and its referenced symbol can impose the
            // same clip. The inner clip still applies to its own children.
            SceneOp::Clip {
                shape: SceneShape::Rect(inner),
                ..
            } => interior.contains_rect(transform.transform_rect_bbox(*inner)),
            _ => false,
        }
    })
}

/// Intersects axis-aligned rect clips and drops any rect clip that completely
/// encloses another clip shape.
fn simplify_clips(clips: &[SceneShape]) -> SimplifiedClips {
    let mut merged_rect: Option<Rect> = None;
    let mut non_rects: Vec<(SceneShape, Rect)> = Vec::new();
    for shape in clips {
        match shape {
            SceneShape::Rect(rect) => {
                let normalized = rect.abs();
                let next = merged_rect.map_or(normalized, |current| current.intersect(normalized));
                if next.width() <= 0.0 || next.height() <= 0.0 {
                    return SimplifiedClips::Empty;
                }
                merged_rect = Some(next);
            }
            other => {
                let bbox = fast_shape_control_bbox(other);
                if bbox.width() <= 0.0 || bbox.height() <= 0.0 {
                    return SimplifiedClips::Empty;
                }
                if !non_rects.iter().any(|(existing, _)| existing == other) {
                    non_rects.push((other.clone(), bbox));
                }
            }
        }
    }
    if let Some(mr) = merged_rect {
        let mut rect_is_redundant = false;
        for (_, bbox) in &non_rects {
            let inter = mr.intersect(*bbox);
            if inter.width() <= 0.0 || inter.height() <= 0.0 {
                return SimplifiedClips::Empty;
            }
            if rect_contains_rect(mr, *bbox) {
                rect_is_redundant = true;
            }
        }
        if !rect_is_redundant {
            let mut result = Vec::with_capacity(non_rects.len() + 1);
            result.push(SceneShape::Rect(mr));
            result.extend(non_rects.into_iter().map(|(s, _)| s));
            return SimplifiedClips::Shapes(result);
        }
    }
    SimplifiedClips::Shapes(non_rects.into_iter().map(|(s, _)| s).collect())
}

fn record_shape_fill(r: &mut StaticRecorder, shape: &SceneShape, paint: Paint) {
    match shape {
        SceneShape::Rect(rect) => r.fill(*rect, paint),
        SceneShape::RoundedRect(rr) => r.fill(*rr, paint),
        SceneShape::Ellipse(ellipse) => r.fill(*ellipse, paint),
        SceneShape::Line(line) => r.fill(*line, paint),
        SceneShape::Path { path, fill_rule } => match fill_rule {
            FillRule::NonZero => r.fill(path.clone(), paint),
            FillRule::EvenOdd => r.fill(EvenOdd(path.clone()), paint),
        },
    }
}

fn record_shape_stroke(
    r: &mut StaticRecorder,
    shape: &SceneShape,
    stroke: kurbo::Stroke,
    paint: Paint,
) {
    match shape {
        SceneShape::Rect(rect) => r.stroke(*rect, stroke, paint),
        SceneShape::RoundedRect(rr) => r.stroke(*rr, stroke, paint),
        SceneShape::Ellipse(ellipse) => r.stroke(*ellipse, stroke, paint),
        SceneShape::Line(line) => r.stroke(*line, stroke, paint),
        SceneShape::Path { path, .. } => r.stroke(path.clone(), stroke, paint),
    }
}

fn record_shape_shadow(r: &mut StaticRecorder, shape: &SceneShape, shadow: cherenkov::Shadow) {
    match shape {
        SceneShape::Rect(rect) => r.shadow(*rect, shadow),
        SceneShape::RoundedRect(rr) => r.shadow(*rr, shadow),
        SceneShape::Ellipse(ellipse) => r.shadow(*ellipse, shadow),
        SceneShape::Line(line) => r.shadow(*line, shadow),
        SceneShape::Path { path, fill_rule } => match fill_rule {
            FillRule::NonZero => r.shadow(path.clone(), shadow),
            FillRule::EvenOdd => r.shadow(EvenOdd(path.clone()), shadow),
        },
    }
}

fn record_shape_clip(
    r: &mut StaticRecorder,
    shape: &SceneShape,
    body: impl FnOnce(&mut StaticRecorder),
) {
    match shape {
        SceneShape::Rect(rect) => r.clip(*rect, body),
        SceneShape::RoundedRect(rr) => r.clip(*rr, body),
        SceneShape::Ellipse(ellipse) => r.clip(*ellipse, body),
        SceneShape::Line(line) => r.clip(*line, body),
        SceneShape::Path { path, fill_rule } => match fill_rule {
            FillRule::NonZero => r.clip(path.clone(), body),
            FillRule::EvenOdd => r.clip(EvenOdd(path.clone()), body),
        },
    }
}

fn apply_layer_clip(edit: &mut cherenkov::LayerEdit<Gpu>, shape: &SceneShape) {
    match shape {
        SceneShape::Rect(rect) => {
            edit.clip(*rect);
        }
        SceneShape::RoundedRect(rr) => {
            edit.clip(*rr);
        }
        SceneShape::Ellipse(ellipse) => {
            edit.clip(*ellipse);
        }
        SceneShape::Line(line) => {
            edit.clip(*line);
        }
        SceneShape::Path { path, fill_rule } => match fill_rule {
            FillRule::NonZero => {
                edit.clip(path.clone());
            }
            FillRule::EvenOdd => {
                edit.clip(EvenOdd(path.clone()));
            }
        },
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "normalized variation coordinates are clamped to -1.0..=1.0 before F2Dot14 scaling"
)]
fn build_glyph_run(
    font_id: cherenkov::FontId,
    size: f32,
    glyphs: &[PositionedGlyph],
    variations: &[VariationSetting],
    oblique_skew: f32,
    style: GlyphStyle,
) -> GlyphRun {
    let glyph_transform =
        (oblique_skew.abs() > f32::EPSILON).then(|| Affine::skew(f64::from(oblique_skew), 0.0));
    let packed_glyphs: Arc<[Glyph]> = glyphs
        .iter()
        .map(|g| Glyph {
            id: g.glyph_id,
            x: g.x,
            y: g.y,
            transform: glyph_transform,
        })
        .collect::<Vec<_>>()
        .into();
    let coords: Arc<[i16]> = variations
        .iter()
        .map(|v| (v.value.clamp(-1.0, 1.0) * 16_384.0).round() as i16)
        .collect::<Vec<_>>()
        .into();
    GlyphRun {
        font: font_id,
        size,
        coords,
        glyphs: packed_glyphs,
        style,
    }
}

#[allow(clippy::too_many_lines)]
fn try_collapse_clip_fill_rect<'a>(
    clip_shape: &SceneShape,
    children: &'a [SceneOp],
) -> Option<(Affine, &'a Paint)> {
    let mut slice = children;
    let mut inner_tf = Affine::IDENTITY;
    loop {
        if slice.len() != 1 {
            return None;
        }
        match &slice[0] {
            SceneOp::Transform {
                transform,
                children,
            } => {
                inner_tf *= *transform;
                slice = children;
            }
            SceneOp::Group {
                opacity,
                blend: SceneBlend::Native(BlendMode::Normal),
                blur_sigma: None,
                children,
            } if (*opacity - 1.0).abs() <= 1e-6 => {
                slice = children;
            }
            SceneOp::Fill {
                shape: fill_shape @ SceneShape::Rect(_),
                transform,
                paint,
                blend: BlendMode::Normal,
            } => {
                let total_tf = inner_tf * *transform;
                let clip_bbox = fast_shape_control_bbox(clip_shape);
                if let Some(covered) = axis_aligned_device_rect(fill_shape, total_tf) {
                    const EPS: f64 = 1e-5;
                    if covered.x0 <= clip_bbox.x0 + EPS
                        && covered.y0 <= clip_bbox.y0 + EPS
                        && covered.x1 >= clip_bbox.x1 - EPS
                        && covered.y1 >= clip_bbox.y1 - EPS
                    {
                        return Some((total_tf, paint));
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn record_vector_op(
    r: &mut StaticRecorder,
    op: &SceneOp,
    in_curved_clip: bool,
    surface_bounds: Option<Rect>,
    active_transform: Affine,
    fonts: &HashMap<u64, Font>,
    cached_images: &CachedImageCache,
    blur_map: &HashMap<u32, FilterId>,
) {
    match op {
        SceneOp::Fill {
            shape,
            transform,
            paint,
            blend,
        } => {
            let draw = |r: &mut StaticRecorder| {
                if *transform == Affine::IDENTITY {
                    record_shape_fill(r, shape, paint.clone());
                } else {
                    r.transform(*transform, |r| record_shape_fill(r, shape, paint.clone()));
                }
            };
            if *blend == BlendMode::Normal {
                draw(r);
            } else if blend.is_destructive() {
                let device_shape = shape.transformed(*transform);
                record_shape_clip(r, &device_shape, |r| {
                    r.group(Group::new().blend(*blend), draw);
                });
            } else {
                r.group(Group::new().blend(*blend), draw);
            }
        }
        SceneOp::Stroke {
            shape,
            transform,
            stroke,
            paint,
            blend,
        } => {
            let draw = |r: &mut StaticRecorder| {
                if *transform == Affine::IDENTITY {
                    record_shape_stroke(r, shape, stroke.clone(), paint.clone());
                } else {
                    r.transform(*transform, |r| {
                        record_shape_stroke(r, shape, stroke.clone(), paint.clone());
                    });
                }
            };
            if *blend == BlendMode::Normal {
                draw(r);
            } else {
                r.group(Group::new().blend(*blend), draw);
            }
        }
        SceneOp::CircularArc {
            center,
            radius,
            half_width,
            start_angle,
            sweep_angle,
            srgb,
            filled,
        } => record_circular_arc(
            r,
            *center,
            *radius,
            *half_width,
            *start_angle,
            *sweep_angle,
            *srgb,
            *filled,
        ),
        SceneOp::Shadow {
            shape,
            transform,
            shadow,
        } => {
            if *transform == Affine::IDENTITY {
                record_shape_shadow(r, shape, *shadow);
            } else {
                r.transform(*transform, |r| record_shape_shadow(r, shape, *shadow));
            }
        }
        SceneOp::GlyphRun {
            font_id,
            size,
            glyphs,
            variations,
            oblique_skew,
            bold_px,
            transform,
            paint,
            blend,
        } => {
            let Some(font) = fonts.get(font_id) else {
                return;
            };
            let draw = |r: &mut StaticRecorder| {
                let emit_glyphs = |r: &mut StaticRecorder| {
                    let run = build_glyph_run(
                        font.id(),
                        *size,
                        glyphs,
                        variations,
                        *oblique_skew,
                        GlyphStyle::Fill,
                    );
                    r.glyphs(run, paint.clone());
                    if *bold_px > 0.0 {
                        let bold_run = build_glyph_run(
                            font.id(),
                            *size,
                            glyphs,
                            variations,
                            *oblique_skew,
                            GlyphStyle::Stroke(kurbo::Stroke::new(f64::from(*bold_px))),
                        );
                        r.glyphs(bold_run, paint.clone());
                    }
                };
                if *transform == Affine::IDENTITY {
                    emit_glyphs(r);
                } else {
                    r.transform(*transform, emit_glyphs);
                }
            };
            if *blend == BlendMode::Normal {
                draw(r);
            } else {
                r.group(Group::new().blend(*blend), draw);
            }
        }
        SceneOp::Clear { shape, transform } => {
            r.group(Group::new().blend(BlendMode::DestOut), |r| {
                if *transform == Affine::IDENTITY {
                    record_shape_fill(r, shape, Paint::Solid(WorkingColor::WHITE));
                } else {
                    r.transform(*transform, |r| {
                        record_shape_fill(r, shape, Paint::Solid(WorkingColor::WHITE));
                    });
                }
            });
        }
        SceneOp::ClearStroke {
            shape,
            stroke,
            transform,
        } => {
            r.group(Group::new().blend(BlendMode::DestOut), |r| {
                if *transform == Affine::IDENTITY {
                    record_shape_stroke(
                        r,
                        shape,
                        stroke.clone(),
                        Paint::Solid(WorkingColor::WHITE),
                    );
                } else {
                    r.transform(*transform, |r| {
                        record_shape_stroke(
                            r,
                            shape,
                            stroke.clone(),
                            Paint::Solid(WorkingColor::WHITE),
                        );
                    });
                }
            });
        }
        SceneOp::Transform {
            transform,
            children,
        } => {
            let next_tf = active_transform * *transform;
            r.transform(*transform, |r| {
                record_vector_op_slice(
                    r,
                    children,
                    in_curved_clip,
                    surface_bounds,
                    next_tf,
                    fonts,
                    cached_images,
                    blur_map,
                );
            });
        }
        SceneOp::Clip { shape, children } => {
            if let Some((fill_tf, fill_paint)) = try_collapse_clip_fill_rect(shape, children) {
                if fill_tf == Affine::IDENTITY {
                    record_shape_fill(r, shape, fill_paint.clone());
                } else {
                    let det = fill_tf.determinant();
                    if det.is_finite() && det.abs() > 1e-12 {
                        let local_clip = shape.transformed(fill_tf.inverse());
                        r.transform(fill_tf, |r| {
                            record_shape_fill(r, &local_clip, fill_paint.clone());
                        });
                    }
                }
                return;
            }
            if let Some(bounds) = surface_bounds
                && let Some(clip_rect) = axis_aligned_device_rect(shape, active_transform)
            {
                let pad = f64::from(blur_halo_pad_px(children));
                let needed = if pad > 0.0 {
                    bounds.inflate(pad, pad)
                } else {
                    bounds
                };
                if rect_contains_rect(clip_rect, needed)
                    || clip_contains_draws(clip_rect, active_transform, children)
                {
                    record_vector_op_slice(
                        r,
                        children,
                        in_curved_clip,
                        surface_bounds,
                        active_transform,
                        fonts,
                        cached_images,
                        blur_map,
                    );
                    return;
                }
                let next_bounds = bounds.intersect(clip_rect);
                if next_bounds.is_zero_area() {
                    return;
                }
                record_shape_clip(r, shape, |r| {
                    record_vector_op_slice(
                        r,
                        children,
                        in_curved_clip,
                        Some(next_bounds),
                        active_transform,
                        fonts,
                        cached_images,
                        blur_map,
                    );
                });
                return;
            }
            if in_curved_clip && matches!(shape, SceneShape::Path { .. }) {
                r.group(Group::new(), |r| {
                    record_vector_op_slice(
                        r,
                        children,
                        false,
                        surface_bounds,
                        active_transform,
                        fonts,
                        cached_images,
                        blur_map,
                    );
                    r.group(Group::new().blend(BlendMode::DestIn), |r| {
                        record_shape_fill(r, shape, Paint::Solid(WorkingColor::WHITE));
                    });
                });
            } else {
                let next_curved = in_curved_clip || is_curved_analytic_clip(shape);
                record_shape_clip(r, shape, |r| {
                    record_vector_op_slice(
                        r,
                        children,
                        next_curved,
                        surface_bounds,
                        active_transform,
                        fonts,
                        cached_images,
                        blur_map,
                    );
                });
            }
        }
        SceneOp::Group {
            opacity,
            blend: SceneBlend::Native(blend),
            blur_sigma,
            children,
        } => {
            let mut group = Group::new().opacity(*opacity).blend(*blend);
            if let Some(sigma) = blur_sigma
                && let Some(&filter_id) = blur_map.get(&sigma.to_bits())
            {
                group = group.filter(filter_id);
            }
            let isolates = *opacity < 1.0 || *blend != BlendMode::Normal || blur_sigma.is_some();
            let child_curved = if isolates { false } else { in_curved_clip };
            let child_bounds = if blur_sigma.is_some() {
                None
            } else {
                surface_bounds
            };
            r.group(group, |r| {
                record_vector_op_slice(
                    r,
                    children,
                    child_curved,
                    child_bounds,
                    active_transform,
                    fonts,
                    cached_images,
                    blur_map,
                );
            });
        }
        SceneOp::CachedImage {
            source: CachedImageSource::Live(image_id),
            clip,
            image_to_device,
            extend_x,
            extend_y,
            sampling,
            alpha,
            blend: SceneBlend::Native(BlendMode::Normal),
        } => {
            let Some(cherenkov_id) = cached_images.get_id(*image_id) else {
                return;
            };
            let paint = Paint::Image(ImagePattern {
                image: cherenkov_id,
                transform: *image_to_device,
                extend_x: *extend_x,
                extend_y: *extend_y,
                sampling: *sampling,
            });
            if *alpha < 1.0 - 1e-6 {
                r.group(Group::new().opacity(*alpha), |r| {
                    record_shape_fill(r, clip, paint);
                });
            } else {
                record_shape_fill(r, clip, paint);
            }
        }
        _ => unreachable!("non-vector SceneOp reached record_vector_op"),
    }
}

struct LoweringContext<'a> {
    device: &'a wgpu::Device,
    engine: &'a Engine<Gpu>,
    fonts: &'a HashMap<u64, Font>,
    cached_images: &'a CachedImageCache,
    blur_map: &'a HashMap<u32, FilterId>,
    external_sampler: &'a Arc<ExternalSamplePipeline>,
    filtered_textures: &'a [wgpu::Texture],
    size: (u32, u32),
    visible_bounds: Rect,
    layers: &'a mut Vec<Layer>,
    producers: &'a mut Vec<GpuProducer<Gpu>>,
}

struct BlendedLayerSpec<'a> {
    blend: BlendMode,
    opacity: f32,
    blur_sigma: Option<f32>,
    clips: &'a [SceneShape],
    inner_blends: bool,
    allow_direct_clip_on_normal: bool,
    is_gpu_content: bool,
}

#[allow(clippy::too_many_arguments)]
fn wrap_layer_in_clips(
    surface: &Surface<Gpu>,
    tx: &mut cherenkov::Transaction<'_, Gpu>,
    parent: &Layer,
    clips: &[SceneShape],
    inner: Layer,
    is_gpu_content: bool,
    ctx: &mut LoweringContext<'_>,
    parent_children: &mut Vec<Layer>,
) {
    // Precompute whether each clip has an outer curved analytic clip
    // (RoundedRect / Ellipse). Cherenkov merges a Path ClipMask onto a curved
    // analytic DeviceClip and overwrites its aspect/exponent fields, so a Path
    // clip inside a curved clip must isolate via DestIn vector masking instead.
    // Likewise, Cherenkov's `layer_items` overwrites `inst.uv[2..4]` on a
    // GpuContent quad, clobbering any cached Path ClipMask atlas origin, so a
    // Path clip directly wrapping GpuContent must also isolate via DestIn.
    let mut has_outer_curved = Vec::with_capacity(clips.len());
    let mut seen_curved = false;
    for clip in clips {
        has_outer_curved.push(seen_curved);
        seen_curved |= is_curved_analytic_clip(clip);
    }

    let mut current = inner;
    let mut current_is_gpu_content = is_gpu_content;
    for (idx, clip) in clips.iter().enumerate().rev() {
        let needs_dest_in_mask = matches!(clip, SceneShape::Path { .. })
            && (current_is_gpu_content || has_outer_curved[idx]);
        if needs_dest_in_mask {
            let masked_group = surface.layer();
            let mask_pic = Picture::record(|r| {
                record_shape_fill(r, clip, Paint::Solid(WorkingColor::WHITE));
            });
            let mask_layer = surface.layer();
            tx[&mask_layer].blend(BlendMode::DestIn).content(mask_pic);
            tx[&masked_group].push(&current).push(&mask_layer);
            ctx.layers.push(current);
            ctx.layers.push(mask_layer);
            current = masked_group;
            current_is_gpu_content = false;
        } else {
            let clip_layer = surface.layer();
            apply_layer_clip(&mut tx[&clip_layer], clip);
            tx[&clip_layer].push(&current);
            ctx.layers.push(current);
            current = clip_layer;
        }
    }
    tx[parent].push(&current);
    parent_children.push(current);
}

fn make_full_surface_white_layer(
    surface: &Surface<Gpu>,
    tx: &mut cherenkov::Transaction<'_, Gpu>,
    size: (u32, u32),
) -> Layer {
    let rect = Rect::new(0.0, 0.0, f64::from(size.0), f64::from(size.1));
    let picture = Picture::record(|r| {
        r.fill(rect, Paint::Solid(WorkingColor::WHITE));
    });
    let layer = surface.layer();
    tx[&layer].content(picture);
    layer
}

fn apply_optional_blur(
    edit: &mut cherenkov::LayerEdit<Gpu>,
    blur_sigma: Option<f32>,
    blur_map: &HashMap<u32, FilterId>,
) {
    if let Some(sigma) = blur_sigma
        && let Some(&filter_id) = blur_map.get(&sigma.to_bits())
    {
        edit.filter(filter_id);
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass lowering preserves exact clipped Porter-Duff and group isolation semantics"
)]
fn emit_blended_layer<F>(
    surface: &Surface<Gpu>,
    tx: &mut cherenkov::Transaction<'_, Gpu>,
    parent: &Layer,
    spec: &BlendedLayerSpec<'_>,
    ctx: &mut LoweringContext<'_>,
    parent_children: &mut Vec<Layer>,
    populate: F,
) where
    F: FnOnce(
        &Surface<Gpu>,
        &mut cherenkov::Transaction<'_, Gpu>,
        &Layer,
        &mut LoweringContext<'_>,
        &mut Vec<Layer>,
    ),
{
    let SimplifiedClips::Shapes(shapes) = simplify_clips(spec.clips) else {
        return;
    };

    let direct_path_on_gpu =
        spec.is_gpu_content && shapes.len() == 1 && matches!(shapes[0], SceneShape::Path { .. });

    if spec.blend == BlendMode::Normal {
        let inner = surface.layer();
        tx[&inner].opacity(spec.opacity).blend(BlendMode::Normal);
        apply_optional_blur(&mut tx[&inner], spec.blur_sigma, ctx.blur_map);
        let mut nested = Vec::new();
        populate(surface, tx, &inner, ctx, &mut nested);
        ctx.layers.extend(nested);
        if spec.allow_direct_clip_on_normal
            && shapes.len() == 1
            && spec.blur_sigma.is_none()
            && !spec.inner_blends
            && !direct_path_on_gpu
        {
            apply_layer_clip(&mut tx[&inner], &shapes[0]);
            tx[parent].push(&inner);
            parent_children.push(inner);
        } else {
            // Keep ancestor clips outside the Normal group layer so the group's
            // own isolation starts with an unclipped scratch and never collides
            // with inner rounded-rect / path clips (e.g. CSS mask-image inside
            // overflow:hidden + border-radius).
            wrap_layer_in_clips(
                surface,
                tx,
                parent,
                &shapes,
                inner,
                spec.is_gpu_content,
                ctx,
                parent_children,
            );
        }
        return;
    }

    if !spec.blend.is_destructive() {
        // Non-destructive blends satisfy blend(0, dst) == dst, so clipping the
        // source inside the blended layer's own scratch preserves dst outside
        // the intersection of all active clips while attaching the blended
        // layer directly to `parent` so `parent.blends_within()` isolates it.
        let outer = surface.layer();
        if shapes.is_empty() {
            tx[&outer].opacity(spec.opacity).blend(spec.blend);
            apply_optional_blur(&mut tx[&outer], spec.blur_sigma, ctx.blur_map);
            let mut nested = Vec::new();
            populate(surface, tx, &outer, ctx, &mut nested);
            ctx.layers.extend(nested);
        } else if shapes.len() == 1
            && spec.blur_sigma.is_none()
            && !spec.inner_blends
            && !direct_path_on_gpu
        {
            apply_layer_clip(&mut tx[&outer], &shapes[0]);
            tx[&outer].opacity(spec.opacity).blend(spec.blend);
            let mut nested = Vec::new();
            populate(surface, tx, &outer, ctx, &mut nested);
            ctx.layers.extend(nested);
        } else {
            tx[&outer].blend(spec.blend);
            let inner = surface.layer();
            tx[&inner].opacity(spec.opacity);
            apply_optional_blur(&mut tx[&inner], spec.blur_sigma, ctx.blur_map);
            let mut nested = Vec::new();
            populate(surface, tx, &inner, ctx, &mut nested);
            ctx.layers.extend(nested);
            let mut clipped = Vec::new();
            wrap_layer_in_clips(
                surface,
                tx,
                &outer,
                &shapes,
                inner,
                spec.is_gpu_content,
                ctx,
                &mut clipped,
            );
            ctx.layers.extend(clipped);
        }
        tx[parent].push(&outer);
        parent_children.push(outer);
        return;
    }

    // Destructive blends (Clear, Src, SrcIn, SrcOut, DestIn, DestAtop) modify
    // destination pixels even where source alpha is zero. When there is at most
    // one clip shape and no nested blends inside the scratch, Cherenkov applies
    // that clip natively to the destructive composite on `outer`.
    if shapes.is_empty() {
        let outer = surface.layer();
        tx[&outer].opacity(spec.opacity).blend(spec.blend);
        apply_optional_blur(&mut tx[&outer], spec.blur_sigma, ctx.blur_map);
        let mut nested = Vec::new();
        populate(surface, tx, &outer, ctx, &mut nested);
        ctx.layers.extend(nested);
        tx[parent].push(&outer);
        parent_children.push(outer);
        return;
    }

    if shapes.len() == 1 && spec.blur_sigma.is_none() && !spec.inner_blends && !direct_path_on_gpu {
        let outer = surface.layer();
        apply_layer_clip(&mut tx[&outer], &shapes[0]);
        tx[&outer].opacity(spec.opacity).blend(spec.blend);
        let mut nested = Vec::new();
        populate(surface, tx, &outer, ctx, &mut nested);
        ctx.layers.extend(nested);
        tx[parent].push(&outer);
        parent_children.push(outer);
        return;
    }

    match spec.blend {
        BlendMode::DestIn => {
            // Exact single-pass clipped DestIn identity for arbitrary clip
            // intersections C = C_1 intersect ... intersect C_K:
            //   clip_C(DestIn(src, dst)) = DestIn((1 - alpha_C) + alpha_C * src, dst).
            let outer = surface.layer();
            tx[&outer].blend(BlendMode::DestIn);

            let base_white = make_full_surface_white_layer(surface, tx, ctx.size);
            tx[&outer].push(&base_white);
            ctx.layers.push(base_white);

            let punch = surface.layer();
            tx[&punch].blend(BlendMode::DestOut);
            let punch_white = make_full_surface_white_layer(surface, tx, ctx.size);
            let mut punch_children = Vec::new();
            wrap_layer_in_clips(
                surface,
                tx,
                &punch,
                &shapes,
                punch_white,
                false,
                ctx,
                &mut punch_children,
            );
            ctx.layers.extend(punch_children);
            tx[&outer].push(&punch);
            ctx.layers.push(punch);

            let masked_src = surface.layer();
            tx[&masked_src].blend(BlendMode::PlusLighter);
            let inner = surface.layer();
            tx[&inner].opacity(spec.opacity);
            apply_optional_blur(&mut tx[&inner], spec.blur_sigma, ctx.blur_map);
            let mut nested = Vec::new();
            populate(surface, tx, &inner, ctx, &mut nested);
            ctx.layers.extend(nested);
            let mut masked_children = Vec::new();
            wrap_layer_in_clips(
                surface,
                tx,
                &masked_src,
                &shapes,
                inner,
                spec.is_gpu_content,
                ctx,
                &mut masked_children,
            );
            ctx.layers.extend(masked_children);
            tx[&outer].push(&masked_src);
            ctx.layers.push(masked_src);

            tx[parent].push(&outer);
            parent_children.push(outer);
        }
        BlendMode::Clear => {
            let clear_layer = surface.layer();
            tx[&clear_layer].blend(BlendMode::DestOut);
            let white = make_full_surface_white_layer(surface, tx, ctx.size);
            let mut clipped = Vec::new();
            wrap_layer_in_clips(
                surface,
                tx,
                &clear_layer,
                &shapes,
                white,
                false,
                ctx,
                &mut clipped,
            );
            ctx.layers.extend(clipped);
            tx[parent].push(&clear_layer);
            parent_children.push(clear_layer);
        }
        BlendMode::Src => {
            let clear_layer = surface.layer();
            tx[&clear_layer].blend(BlendMode::DestOut);
            let white = make_full_surface_white_layer(surface, tx, ctx.size);
            let mut clear_clipped = Vec::new();
            wrap_layer_in_clips(
                surface,
                tx,
                &clear_layer,
                &shapes,
                white,
                false,
                ctx,
                &mut clear_clipped,
            );
            ctx.layers.extend(clear_clipped);
            tx[parent].push(&clear_layer);
            parent_children.push(clear_layer);

            let add_layer = surface.layer();
            tx[&add_layer].blend(BlendMode::PlusLighter);
            let inner = surface.layer();
            tx[&inner].opacity(spec.opacity);
            apply_optional_blur(&mut tx[&inner], spec.blur_sigma, ctx.blur_map);
            let mut nested = Vec::new();
            populate(surface, tx, &inner, ctx, &mut nested);
            ctx.layers.extend(nested);
            let mut add_clipped = Vec::new();
            wrap_layer_in_clips(
                surface,
                tx,
                &add_layer,
                &shapes,
                inner,
                spec.is_gpu_content,
                ctx,
                &mut add_clipped,
            );
            ctx.layers.extend(add_clipped);
            tx[parent].push(&add_layer);
            parent_children.push(add_layer);
        }
        BlendMode::SrcIn | BlendMode::SrcOut | BlendMode::DestAtop => {
            assert!(
                shapes.len() == 1 && !direct_path_on_gpu,
                "multi-clip or path-clipped GPU-content {:?} must be split by render_ops_with_multipass",
                spec.blend
            );
            let outer = surface.layer();
            apply_layer_clip(&mut tx[&outer], &shapes[0]);
            tx[&outer].blend(spec.blend);
            let inner = surface.layer();
            tx[&inner].opacity(spec.opacity);
            apply_optional_blur(&mut tx[&inner], spec.blur_sigma, ctx.blur_map);
            let mut nested = Vec::new();
            populate(surface, tx, &inner, ctx, &mut nested);
            ctx.layers.extend(nested);
            tx[&outer].push(&inner);
            ctx.layers.push(inner);
            tx[parent].push(&outer);
            parent_children.push(outer);
        }
        other => unreachable!("non-destructive blend {other:?} reached destructive branch"),
    }
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn lower_ops_into_layer(
    surface: &Surface<Gpu>,
    tx: &mut cherenkov::Transaction<'_, Gpu>,
    parent: &Layer,
    ops: &[SceneOp],
    active_clips: &[SceneShape],
    active_transform: Affine,
    ctx: &mut LoweringContext<'_>,
    parent_children: &mut Vec<Layer>,
) {
    let mut index = 0;
    while index < ops.len() {
        if is_pure_vector_op(&ops[index])
            && !contains_gpu_cached_image_op(&ops[index], ctx.cached_images)
        {
            let start = index;
            while index < ops.len()
                && is_pure_vector_op(&ops[index])
                && !contains_gpu_cached_image_op(&ops[index], ctx.cached_images)
            {
                index += 1;
            }
            let surface_bounds = ctx.visible_bounds;
            let picture = if active_clips.is_empty() && active_transform == Affine::IDENTITY {
                Picture::record(|r| {
                    record_vector_op_slice(
                        r,
                        &ops[start..index],
                        false,
                        Some(surface_bounds),
                        Affine::IDENTITY,
                        ctx.fonts,
                        ctx.cached_images,
                        ctx.blur_map,
                    );
                })
            } else {
                let SimplifiedClips::Shapes(shapes) = simplify_clips(active_clips) else {
                    continue;
                };
                let pad = f64::from(blur_halo_pad_px(&ops[start..index]));
                let needed = if pad > 0.0 {
                    surface_bounds.inflate(pad, pad)
                } else {
                    surface_bounds
                };
                let filtered_shapes: Vec<SceneShape> = shapes
                    .into_iter()
                    .filter(|shape| !axis_aligned_rect_covers(shape, Affine::IDENTITY, needed))
                    .collect();
                record_vector_ops_with_context(
                    &ops[start..index],
                    &filtered_shapes,
                    active_transform,
                    ctx.fonts,
                    ctx.cached_images,
                    ctx.blur_map,
                )
            };
            let child = surface.layer();
            tx[&child].content(picture);
            tx[parent].push(&child);
            parent_children.push(child);
            continue;
        }

        match &ops[index] {
            SceneOp::Fill {
                shape,
                transform,
                paint,
                blend,
            } => {
                let total_transform = active_transform * *transform;
                let picture = Picture::record(|r| {
                    if total_transform == Affine::IDENTITY {
                        record_shape_fill(r, shape, paint.clone());
                    } else {
                        r.transform(total_transform, |r| {
                            record_shape_fill(r, shape, paint.clone());
                        });
                    }
                });
                let mut effective_clips = active_clips.to_vec();
                if blend.is_destructive() {
                    effective_clips.push(shape.transformed(total_transform));
                }
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: *blend,
                        opacity: 1.0,
                        blur_sigma: None,
                        clips: &effective_clips,
                        inner_blends: false,
                        allow_direct_clip_on_normal: true,
                        is_gpu_content: false,
                    },
                    ctx,
                    parent_children,
                    |_surface, tx, target, _ctx, _nested| {
                        tx[target].content(picture);
                    },
                );
            }
            SceneOp::Stroke {
                shape,
                transform,
                stroke,
                paint,
                blend,
            } => {
                let total_transform = active_transform * *transform;
                let picture = Picture::record(|r| {
                    if total_transform == Affine::IDENTITY {
                        record_shape_stroke(r, shape, stroke.clone(), paint.clone());
                    } else {
                        r.transform(total_transform, |r| {
                            record_shape_stroke(r, shape, stroke.clone(), paint.clone());
                        });
                    }
                });
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: *blend,
                        opacity: 1.0,
                        blur_sigma: None,
                        clips: active_clips,
                        inner_blends: false,
                        allow_direct_clip_on_normal: true,
                        is_gpu_content: false,
                    },
                    ctx,
                    parent_children,
                    |_surface, tx, target, _ctx, _nested| {
                        tx[target].content(picture);
                    },
                );
            }
            SceneOp::CircularArc {
                center,
                radius,
                half_width,
                start_angle,
                sweep_angle,
                srgb,
                filled,
            } => {
                let picture = Picture::record(|r| {
                    if active_transform == Affine::IDENTITY {
                        record_circular_arc(
                            r,
                            *center,
                            *radius,
                            *half_width,
                            *start_angle,
                            *sweep_angle,
                            *srgb,
                            *filled,
                        );
                    } else {
                        r.transform(active_transform, |r| {
                            record_circular_arc(
                                r,
                                *center,
                                *radius,
                                *half_width,
                                *start_angle,
                                *sweep_angle,
                                *srgb,
                                *filled,
                            );
                        });
                    }
                });
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: BlendMode::Normal,
                        opacity: 1.0,
                        blur_sigma: None,
                        clips: active_clips,
                        inner_blends: false,
                        allow_direct_clip_on_normal: true,
                        is_gpu_content: false,
                    },
                    ctx,
                    parent_children,
                    |_surface, tx, target, _ctx, _nested| {
                        tx[target].content(picture);
                    },
                );
            }
            SceneOp::GlyphRun {
                font_id,
                size,
                glyphs,
                variations,
                oblique_skew,
                bold_px,
                transform,
                paint,
                blend,
            } => {
                let total_transform = active_transform * *transform;
                let Some(font) = ctx.fonts.get(font_id) else {
                    index += 1;
                    continue;
                };
                let picture = Picture::record(|r| {
                    let emit_glyphs = |r: &mut StaticRecorder| {
                        let run = build_glyph_run(
                            font.id(),
                            *size,
                            glyphs,
                            variations,
                            *oblique_skew,
                            GlyphStyle::Fill,
                        );
                        r.glyphs(run, paint.clone());
                        if *bold_px > 0.0 {
                            let bold_run = build_glyph_run(
                                font.id(),
                                *size,
                                glyphs,
                                variations,
                                *oblique_skew,
                                GlyphStyle::Stroke(kurbo::Stroke::new(f64::from(*bold_px))),
                            );
                            r.glyphs(bold_run, paint.clone());
                        }
                    };
                    if total_transform == Affine::IDENTITY {
                        emit_glyphs(r);
                    } else {
                        r.transform(total_transform, emit_glyphs);
                    }
                });
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: *blend,
                        opacity: 1.0,
                        blur_sigma: None,
                        clips: active_clips,
                        inner_blends: false,
                        allow_direct_clip_on_normal: true,
                        is_gpu_content: false,
                    },
                    ctx,
                    parent_children,
                    |_surface, tx, target, _ctx, _nested| {
                        tx[target].content(picture);
                    },
                );
            }
            SceneOp::Clear { shape, transform } => {
                let total_transform = active_transform * *transform;
                let picture = Picture::record(|r| {
                    if total_transform == Affine::IDENTITY {
                        record_shape_fill(r, shape, Paint::Solid(WorkingColor::WHITE));
                    } else {
                        r.transform(total_transform, |r| {
                            record_shape_fill(r, shape, Paint::Solid(WorkingColor::WHITE));
                        });
                    }
                });
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: BlendMode::DestOut,
                        opacity: 1.0,
                        blur_sigma: None,
                        clips: active_clips,
                        inner_blends: false,
                        allow_direct_clip_on_normal: true,
                        is_gpu_content: false,
                    },
                    ctx,
                    parent_children,
                    |_surface, tx, target, _ctx, _nested| {
                        tx[target].content(picture);
                    },
                );
            }
            SceneOp::ClearStroke {
                shape,
                stroke,
                transform,
            } => {
                let total_transform = active_transform * *transform;
                let picture = Picture::record(|r| {
                    if total_transform == Affine::IDENTITY {
                        record_shape_stroke(
                            r,
                            shape,
                            stroke.clone(),
                            Paint::Solid(WorkingColor::WHITE),
                        );
                    } else {
                        r.transform(total_transform, |r| {
                            record_shape_stroke(
                                r,
                                shape,
                                stroke.clone(),
                                Paint::Solid(WorkingColor::WHITE),
                            );
                        });
                    }
                });
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: BlendMode::DestOut,
                        opacity: 1.0,
                        blur_sigma: None,
                        clips: active_clips,
                        inner_blends: false,
                        allow_direct_clip_on_normal: true,
                        is_gpu_content: false,
                    },
                    ctx,
                    parent_children,
                    |_surface, tx, target, _ctx, _nested| {
                        tx[target].content(picture);
                    },
                );
            }
            SceneOp::Clip { shape, children } => {
                let device_shape = shape.transformed(active_transform);
                let surface_bounds =
                    Rect::new(0.0, 0.0, f64::from(ctx.size.0), f64::from(ctx.size.1));
                let pad = f64::from(blur_halo_pad_px(children));
                let needed = if pad > 0.0 {
                    surface_bounds.inflate(pad, pad)
                } else {
                    surface_bounds
                };
                if axis_aligned_rect_covers(&device_shape, Affine::IDENTITY, needed) {
                    lower_ops_into_layer(
                        surface,
                        tx,
                        parent,
                        children,
                        active_clips,
                        active_transform,
                        ctx,
                        parent_children,
                    );
                    index += 1;
                    continue;
                }
                if active_clips.is_empty()
                    && active_transform == Affine::IDENTITY
                    && !contains_unisolated_blend(children)
                    && !(matches!(device_shape, SceneShape::Path { .. })
                        && contains_gpu_content(children))
                    && !(is_curved_analytic_clip(&device_shape) && contains_path_clip(children))
                {
                    let child = surface.layer();
                    apply_layer_clip(&mut tx[&child], &device_shape);
                    let mut nested = Vec::new();
                    lower_ops_into_layer(
                        surface,
                        tx,
                        &child,
                        children,
                        &[],
                        Affine::IDENTITY,
                        ctx,
                        &mut nested,
                    );
                    ctx.layers.extend(nested);
                    tx[parent].push(&child);
                    parent_children.push(child);
                } else {
                    let mut next_clips = Vec::with_capacity(active_clips.len() + 1);
                    next_clips.extend_from_slice(active_clips);
                    next_clips.push(device_shape);
                    if let SimplifiedClips::Shapes(simplified) = simplify_clips(&next_clips) {
                        lower_ops_into_layer(
                            surface,
                            tx,
                            parent,
                            children,
                            &simplified,
                            active_transform,
                            ctx,
                            parent_children,
                        );
                    }
                }
            }
            SceneOp::Transform {
                transform,
                children,
            } => {
                let next_transform = active_transform * *transform;
                if active_clips.is_empty() && !contains_unisolated_blend(children) {
                    let child = surface.layer();
                    tx[&child].transform(next_transform);
                    let mut nested = Vec::new();
                    lower_ops_into_layer(
                        surface,
                        tx,
                        &child,
                        children,
                        &[],
                        Affine::IDENTITY,
                        ctx,
                        &mut nested,
                    );
                    ctx.layers.extend(nested);
                    tx[parent].push(&child);
                    parent_children.push(child);
                } else {
                    lower_ops_into_layer(
                        surface,
                        tx,
                        parent,
                        children,
                        active_clips,
                        next_transform,
                        ctx,
                        parent_children,
                    );
                }
            }
            SceneOp::Group {
                opacity,
                blend: SceneBlend::Native(blend),
                blur_sigma,
                children,
            } => {
                let inner_blends = contains_unisolated_blend(children)
                    || (blend.is_destructive() && contains_nested_clip_or_gpu_content(children));
                let is_gpu_content = contains_gpu_content(children);
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: *blend,
                        opacity: *opacity,
                        blur_sigma: *blur_sigma,
                        clips: active_clips,
                        inner_blends,
                        allow_direct_clip_on_normal: false,
                        is_gpu_content,
                    },
                    ctx,
                    parent_children,
                    |surface, tx, target, ctx, nested| {
                        lower_ops_into_layer(
                            surface,
                            tx,
                            target,
                            children,
                            &[],
                            active_transform,
                            ctx,
                            nested,
                        );
                    },
                );
            }
            SceneOp::ImageMask {
                image,
                image_transform,
                clip,
                children,
            } => {
                let mut mask_clips = Vec::with_capacity(active_clips.len() + 1);
                mask_clips.extend_from_slice(active_clips);
                mask_clips.push(clip.transformed(active_transform));
                if let SimplifiedClips::Shapes(shapes) = simplify_clips(&mask_clips) {
                    let group = surface.layer();
                    let mut nested = Vec::new();
                    lower_ops_into_layer(
                        surface,
                        tx,
                        &group,
                        children,
                        &[],
                        active_transform,
                        ctx,
                        &mut nested,
                    );

                    let imported = import_external_image(ctx.device, image);
                    let src_rect = Rect::new(
                        0.0,
                        0.0,
                        f64::from(image.width.get()),
                        f64::from(image.height.get()),
                    );
                    let producer = make_fullscreen_sample_producer(
                        ctx.engine,
                        ctx.external_sampler,
                        imported.texture().clone(),
                        source_kind_for_external(image.format),
                        active_transform * *image_transform,
                        src_rect,
                        (src_rect.width(), src_rect.height()),
                        false,
                        false,
                        true,
                        1.0,
                    );
                    let mask_layer = surface.layer();
                    tx[&mask_layer]
                        .blend(BlendMode::DestIn)
                        .content(producer.at(ctx.size));
                    tx[&group].push(&mask_layer);
                    ctx.producers.push(producer);
                    ctx.layers.extend(nested);
                    ctx.layers.push(mask_layer);
                    wrap_layer_in_clips(
                        surface,
                        tx,
                        parent,
                        &shapes,
                        group,
                        false,
                        ctx,
                        parent_children,
                    );
                }
            }
            SceneOp::CachedImage {
                source,
                clip,
                image_to_device,
                extend_x,
                extend_y,
                sampling,
                alpha,
                blend: SceneBlend::Native(blend),
            } => {
                let total_transform = active_transform * *image_to_device;
                let device_clip = clip.transformed(active_transform);
                let gpu_image = match source {
                    CachedImageSource::CanvasSnapshot {
                        texture,
                        source_kind,
                    } => Some((texture, *source_kind)),
                    CachedImageSource::Live(id) => ctx.cached_images.get_gpu_texture(*id),
                };
                if let Some((gpu_texture, source_kind)) = gpu_image {
                    let src_w = f64::from(gpu_texture.width());
                    let src_h = f64::from(gpu_texture.height());
                    let src_rect = Rect::new(0.0, 0.0, src_w, src_h);
                    let repeat_x = !matches!(extend_x, cherenkov::Extend::Pad);
                    let repeat_y = !matches!(extend_y, cherenkov::Extend::Pad);
                    let bilinear = !matches!(sampling, cherenkov::Sampling::Nearest);
                    let producer = make_fullscreen_sample_producer(
                        ctx.engine,
                        ctx.external_sampler,
                        gpu_texture.clone(),
                        source_kind,
                        total_transform,
                        src_rect,
                        (src_w, src_h),
                        repeat_x,
                        repeat_y,
                        bilinear,
                        1.0,
                    );
                    let mut effective_clips = Vec::with_capacity(active_clips.len() + 1);
                    effective_clips.extend_from_slice(active_clips);
                    effective_clips.push(device_clip);
                    emit_blended_layer(
                        surface,
                        tx,
                        parent,
                        &BlendedLayerSpec {
                            blend: *blend,
                            opacity: *alpha,
                            blur_sigma: None,
                            clips: &effective_clips,
                            inner_blends: false,
                            allow_direct_clip_on_normal: false,
                            is_gpu_content: true,
                        },
                        ctx,
                        parent_children,
                        |_surface, tx, target, ctx, _nested| {
                            tx[target].content(producer.at(ctx.size));
                            ctx.producers.push(producer);
                        },
                    );
                    index += 1;
                    continue;
                }
                let CachedImageSource::Live(image_id) = source else {
                    unreachable!("canvas snapshots are GPU textures")
                };
                let Some(cherenkov_id) = ctx.cached_images.get_id(*image_id) else {
                    index += 1;
                    continue;
                };
                let paint = Paint::Image(ImagePattern {
                    image: cherenkov_id,
                    transform: total_transform,
                    extend_x: *extend_x,
                    extend_y: *extend_y,
                    sampling: *sampling,
                });
                let picture = Picture::record(|r| {
                    record_shape_fill(r, &device_clip, paint);
                });
                let mut effective_clips = active_clips.to_vec();
                if blend.is_destructive() {
                    effective_clips.push(device_clip);
                }
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: *blend,
                        opacity: *alpha,
                        blur_sigma: None,
                        clips: &effective_clips,
                        inner_blends: false,
                        allow_direct_clip_on_normal: true,
                        is_gpu_content: false,
                    },
                    ctx,
                    parent_children,
                    |_surface, tx, target, _ctx, _nested| {
                        tx[target].content(picture);
                    },
                );
            }
            SceneOp::ExternalImage {
                image,
                clip,
                image_to_device,
                src_rect,
                cell_size,
                repeat_x,
                repeat_y,
                interpolation_quality,
                alpha,
                blend: SceneBlend::Native(blend),
            } => {
                let mut effective_clips = Vec::with_capacity(active_clips.len() + 1);
                effective_clips.extend_from_slice(active_clips);
                effective_clips.push(clip.transformed(active_transform));
                let SimplifiedClips::Shapes(simplified_clips) = simplify_clips(&effective_clips)
                else {
                    index += 1;
                    continue;
                };
                let imported = import_external_image(ctx.device, image);
                let bilinear = *interpolation_quality != 1 && *interpolation_quality != 3;
                let total_image_to_device = active_transform * *image_to_device;

                // Bound non-destructive ExternalImage GpuProducers to the clipped
                // device bounding box so small canvases/sprites avoid full-surface
                // fragment shading.
                let mut producer_origin = (0_u32, 0_u32);
                let mut producer_size = ctx.size;
                if !blend.is_destructive() {
                    let target_rect =
                        Rect::new(0.0, 0.0, f64::from(ctx.size.0), f64::from(ctx.size.1));
                    let mut tight = target_rect;
                    for shape in &simplified_clips {
                        tight = tight.intersect(shape_bounding_box(shape));
                    }
                    if tight.width() <= 0.0 || tight.height() <= 0.0 {
                        index += 1;
                        continue;
                    }
                    let x0 = tight
                        .x0
                        .floor()
                        .clamp(0.0, f64::from(ctx.size.0))
                        .to_u32()
                        .unwrap_or(0);
                    let y0 = tight
                        .y0
                        .floor()
                        .clamp(0.0, f64::from(ctx.size.1))
                        .to_u32()
                        .unwrap_or(0);
                    let x1 = tight
                        .x1
                        .ceil()
                        .clamp(0.0, f64::from(ctx.size.0))
                        .to_u32()
                        .unwrap_or(ctx.size.0);
                    let y1 = tight
                        .y1
                        .ceil()
                        .clamp(0.0, f64::from(ctx.size.1))
                        .to_u32()
                        .unwrap_or(ctx.size.1);
                    let w = x1.saturating_sub(x0);
                    let h = y1.saturating_sub(y0);
                    if w == 0 || h == 0 {
                        index += 1;
                        continue;
                    }
                    producer_origin = (x0, y0);
                    producer_size = (w, h);
                }

                let shifted_transform = if producer_origin == (0, 0) {
                    total_image_to_device
                } else {
                    Affine::translate((
                        -f64::from(producer_origin.0),
                        -f64::from(producer_origin.1),
                    )) * total_image_to_device
                };
                let producer = make_fullscreen_sample_producer(
                    ctx.engine,
                    ctx.external_sampler,
                    imported.texture().clone(),
                    source_kind_for_external(image.format),
                    shifted_transform,
                    *src_rect,
                    *cell_size,
                    *repeat_x,
                    *repeat_y,
                    bilinear,
                    *alpha,
                );
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: *blend,
                        opacity: 1.0,
                        blur_sigma: None,
                        clips: &simplified_clips,
                        inner_blends: false,
                        allow_direct_clip_on_normal: true,
                        is_gpu_content: true,
                    },
                    ctx,
                    parent_children,
                    |surface, tx, target, ctx, nested| {
                        if producer_origin == (0, 0) {
                            tx[target].content(producer.at(producer_size));
                        } else {
                            let placed = surface.layer();
                            tx[&placed]
                                .transform(Affine::translate((
                                    f64::from(producer_origin.0),
                                    f64::from(producer_origin.1),
                                )))
                                .content(producer.at(producer_size));
                            tx[target].push(&placed);
                            nested.push(placed);
                        }
                        ctx.producers.push(producer);
                    },
                );
            }
            SceneOp::ExternalPatternStroke {
                image,
                image_to_device,
                repeat_x,
                repeat_y,
                interpolation_quality,
                shape,
                stroke,
                transform,
                alpha,
                blend: SceneBlend::Native(blend),
            } => {
                let total_transform = active_transform * *transform;
                let imported = import_external_image(ctx.device, image);
                let bilinear = *interpolation_quality != 1 && *interpolation_quality != 3;
                let src_rect = Rect::new(
                    0.0,
                    0.0,
                    f64::from(image.width.get()),
                    f64::from(image.height.get()),
                );
                let producer = make_fullscreen_sample_producer(
                    ctx.engine,
                    ctx.external_sampler,
                    imported.texture().clone(),
                    source_kind_for_external(image.format),
                    active_transform * *image_to_device,
                    src_rect,
                    (src_rect.width(), src_rect.height()),
                    *repeat_x,
                    *repeat_y,
                    bilinear,
                    *alpha,
                );
                let mask_pic = Picture::record(|r| {
                    if total_transform == Affine::IDENTITY {
                        record_shape_stroke(
                            r,
                            shape,
                            stroke.clone(),
                            Paint::Solid(WorkingColor::WHITE),
                        );
                    } else {
                        r.transform(total_transform, |r| {
                            record_shape_stroke(
                                r,
                                shape,
                                stroke.clone(),
                                Paint::Solid(WorkingColor::WHITE),
                            );
                        });
                    }
                });
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: *blend,
                        opacity: 1.0,
                        blur_sigma: None,
                        clips: active_clips,
                        inner_blends: true,
                        allow_direct_clip_on_normal: false,
                        is_gpu_content: false,
                    },
                    ctx,
                    parent_children,
                    |surface, tx, target, ctx, nested| {
                        let pattern_layer = surface.layer();
                        tx[&pattern_layer].content(producer.at(ctx.size));
                        let stroke_mask = surface.layer();
                        tx[&stroke_mask].blend(BlendMode::DestIn).content(mask_pic);
                        tx[target].push(&pattern_layer).push(&stroke_mask);
                        ctx.producers.push(producer);
                        nested.push(pattern_layer);
                        nested.push(stroke_mask);
                    },
                );
            }
            SceneOp::FilteredImage {
                index: filter_index,
                clip,
                output_transform,
                alpha,
                blend: SceneBlend::Native(blend),
            } => {
                let mut effective_clips = Vec::with_capacity(active_clips.len() + 1);
                effective_clips.extend_from_slice(active_clips);
                if let Some(clip_shape) = clip {
                    effective_clips.push(clip_shape.transformed(active_transform));
                }
                let texture = ctx.filtered_textures[*filter_index].clone();
                let src_rect = Rect::new(
                    0.0,
                    0.0,
                    f64::from(texture.width()),
                    f64::from(texture.height()),
                );
                let producer = make_fullscreen_sample_producer(
                    ctx.engine,
                    ctx.external_sampler,
                    texture,
                    SOURCE_KIND_PREMUL_SRGB,
                    active_transform * *output_transform,
                    src_rect,
                    (src_rect.width(), src_rect.height()),
                    false,
                    false,
                    false,
                    *alpha,
                );
                emit_blended_layer(
                    surface,
                    tx,
                    parent,
                    &BlendedLayerSpec {
                        blend: *blend,
                        opacity: 1.0,
                        blur_sigma: None,
                        clips: &effective_clips,
                        inner_blends: false,
                        allow_direct_clip_on_normal: true,
                        is_gpu_content: true,
                    },
                    ctx,
                    parent_children,
                    |_surface, tx, target, ctx, _nested| {
                        tx[target].content(producer.at(ctx.size));
                        ctx.producers.push(producer);
                    },
                );
            }
            _ => unreachable!("PlusDarker should be split before single-pass lowering"),
        }
        index += 1;
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    reason = "uniform parameters are packed directly from validated scene geometry"
)]
fn make_fullscreen_sample_producer(
    engine: &Engine<Gpu>,
    pipeline: &Arc<ExternalSamplePipeline>,
    source_texture: wgpu::Texture,
    source_kind: u32,
    image_to_device: Affine,
    src_rect: Rect,
    cell_size: (f64, f64),
    repeat_x: bool,
    repeat_y: bool,
    bilinear: bool,
    alpha: f32,
) -> GpuProducer<Gpu> {
    let inv = image_to_device.inverse().as_coeffs();
    let params = ExternalSampleParams {
        inv_row0: [inv[0] as f32, inv[2] as f32, inv[4] as f32, 0.0],
        inv_row1: [inv[1] as f32, inv[3] as f32, inv[5] as f32, 0.0],
        src_rect: [
            src_rect.x0 as f32,
            src_rect.y0 as f32,
            src_rect.width() as f32,
            src_rect.height() as f32,
        ],
        tile_size: [
            cell_size.0 as f32,
            cell_size.1 as f32,
            source_texture
                .width()
                .to_f32()
                .expect("external texture width fits f32"),
            source_texture
                .height()
                .to_f32()
                .expect("external texture height fits f32"),
        ],
        flags: [
            u32::from(repeat_x),
            u32::from(repeat_y),
            source_kind,
            u32::from(bilinear),
        ],
        extra: [alpha, 0.0, 0.0, 0.0],
    };
    engine.gpu_producer(GpuContentBox::new(ExternalSampleProducer {
        pipeline: Arc::clone(pipeline),
        source_texture,
        params,
    }))
}

fn convert_to_premul_rgba8_in_place(
    pixels: &mut [u8],
    format: PixelFormat,
    premultiplied: bool,
) -> Result<(), RenderRuntimeError> {
    let needs_premul = match format {
        PixelFormat::Rgba8 => !premultiplied,
        PixelFormat::Rgba8Unpremultiplied => true,
        PixelFormat::Bgra8 => {
            for px in pixels.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
            !premultiplied
        }
        PixelFormat::Bgrx8 => {
            for px in pixels.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
                px[3] = 255;
            }
            false
        }
        PixelFormat::Rgb10 | PixelFormat::Rgb10A8 | PixelFormat::Rgba16F => {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "unsupported 8-bit Canvas2D pixel upload format {format:?}"
            )));
        }
    };
    if needs_premul {
        for px in pixels.as_chunks_mut::<4>().0 {
            let a = u16::from(px[3]);
            if a == 0 {
                px[0] = 0;
                px[1] = 0;
                px[2] = 0;
            } else if a < 255 {
                px[0] = u8::try_from((u16::from(px[0]) * a + 127) / 255).unwrap_or(255);
                px[1] = u8::try_from((u16::from(px[1]) * a + 127) / 255).unwrap_or(255);
                px[2] = u8::try_from((u16::from(px[2]) * a + 127) / 255).unwrap_or(255);
            }
        }
    }
    Ok(())
}

fn convert_from_premul_rgba8_in_place(
    pixels: &mut [u8],
    format: PixelFormat,
    unpremultiplied: bool,
) -> Result<(), RenderRuntimeError> {
    let do_unpremul = unpremultiplied || matches!(format, PixelFormat::Rgba8Unpremultiplied);
    if do_unpremul {
        for px in pixels.as_chunks_mut::<4>().0 {
            let a = u32::from(px[3]);
            if a == 0 {
                px[0] = 0;
                px[1] = 0;
                px[2] = 0;
            } else if a < 255 {
                px[0] =
                    u8::try_from(((u32::from(px[0]) * 255 + a / 2) / a).min(255)).unwrap_or(255);
                px[1] =
                    u8::try_from(((u32::from(px[1]) * 255 + a / 2) / a).min(255)).unwrap_or(255);
                px[2] =
                    u8::try_from(((u32::from(px[2]) * 255 + a / 2) / a).min(255)).unwrap_or(255);
            }
        }
    }
    match format {
        PixelFormat::Rgba8 | PixelFormat::Rgba8Unpremultiplied => Ok(()),
        PixelFormat::Bgra8 => {
            for px in pixels.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
            Ok(())
        }
        PixelFormat::Bgrx8 => {
            for px in pixels.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
                px[3] = 255;
            }
            Ok(())
        }
        PixelFormat::Rgb10 | PixelFormat::Rgb10A8 | PixelFormat::Rgba16F => {
            Err(RenderRuntimeError::ExternalImage(format!(
                "unsupported 8-bit Canvas2D readback format {format:?}"
            )))
        }
    }
}

fn retained_layer_local_affine(node: &RetainedLayerNode) -> Affine {
    let props = &node.properties;
    let w = props.bounds.width();
    let h = props.bounds.height();
    let ax = props.anchor_point[0] * w;
    let ay = props.anchor_point[1] * h;
    let t = node.effective_transform;
    let local = Affine::new([t.a, t.b, t.c, t.d, t.e, t.f]);
    Affine::translate((
        props.bounds.x0 + ax - node.async_scroll_delta[0],
        props.bounds.y0 + ay - node.async_scroll_delta[1],
    )) * local
        * Affine::translate((-ax, -ay))
}

struct DirtyRetainedLayerWork {
    layer_id: u64,
    submission: Arc<SceneSubmission>,
    logical_w: f64,
    logical_h: f64,
    phys_w: u32,
    phys_h: u32,
    use_sdr_direct: bool,
}

struct PassthroughCachedImage {
    image_id: u64,
    picture_rect: Rect,
    image_to_picture: Affine,
    alpha: f32,
    nearest: bool,
    black_backdrop: Option<Rect>,
}

fn retained_picture_logical_size(content_size: [u32; 2], bounds: Rect) -> Option<(f64, f64)> {
    let logical_w = if content_size[0] > 0 {
        f64::from(content_size[0])
    } else {
        bounds.width()
    };
    let logical_h = if content_size[1] > 0 {
        f64::from(content_size[1])
    } else {
        bounds.height()
    };
    if !logical_w.is_finite() || !logical_h.is_finite() || logical_w <= 0.0 || logical_h <= 0.0 {
        return None;
    }
    Some((logical_w, logical_h))
}

fn retained_picture_phys_size(
    content_size: [u32; 2],
    bounds: Rect,
    scale: f32,
    max_dim: u32,
) -> Option<(u32, u32)> {
    let (logical_w, logical_h) = retained_picture_logical_size(content_size, bounds)?;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let phys_w = (logical_w * f64::from(scale))
        .round()
        .clamp(1.0, f64::from(max_dim)) as u32;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let phys_h = (logical_h * f64::from(scale))
        .round()
        .clamp(1.0, f64::from(max_dim)) as u32;
    Some((phys_w, phys_h))
}

fn scale_group_blur_sigmas_in_place(ops: &mut [SceneOp], sigma_scale: f32) {
    for op in ops {
        match op {
            SceneOp::Group {
                blur_sigma,
                children,
                ..
            } => {
                if let Some(sigma) = blur_sigma {
                    *sigma *= sigma_scale;
                }
                scale_group_blur_sigmas_in_place(children, sigma_scale);
            }
            SceneOp::Clip { children, .. }
            | SceneOp::Transform { children, .. }
            | SceneOp::ImageMask { children, .. } => {
                scale_group_blur_sigmas_in_place(children, sigma_scale);
            }
            _ => {}
        }
    }
}

fn scale_submission_for_retained_layer(
    submission: &SceneSubmission,
    logical_w: f64,
    logical_h: f64,
    phys_w: u32,
    phys_h: u32,
) -> Cow<'_, SceneSubmission> {
    let sx = f64::from(phys_w) / logical_w;
    let sy = f64::from(phys_h) / logical_h;
    if (sx - 1.0).abs() <= 1e-6 && (sy - 1.0).abs() <= 1e-6 {
        return Cow::Borrowed(submission);
    }
    let mut children = submission.program.ops.clone();
    #[allow(clippy::cast_possible_truncation)]
    let sigma_scale = (sx.hypot(sy) / std::f64::consts::SQRT_2) as f32;
    if sigma_scale.is_finite() && sigma_scale > 0.0 && (sigma_scale - 1.0).abs() > 1e-6 {
        scale_group_blur_sigmas_in_place(&mut children, sigma_scale);
    }
    let extent = PageExtent::new(f64::from(phys_w), f64::from(phys_h)).unwrap_or(submission.extent);
    Cow::Owned(SceneSubmission {
        extent,
        program: SceneProgram {
            ops: vec![SceneOp::Transform {
                transform: Affine::scale_non_uniform(sx, sy),
                children,
            }],
        },
        filtered_images: submission.filtered_images.clone(),
    })
}

#[allow(clippy::too_many_lines)]
fn try_extract_passthrough_cached_image(
    submission: &SceneSubmission,
    logical_w: f64,
    logical_h: f64,
    cached_images: &CachedImageCache,
) -> Option<PassthroughCachedImage> {
    if !submission.filtered_images.is_empty() {
        return None;
    }
    let mut ops = submission.program.ops.as_slice();
    let mut active_transform = Affine::IDENTITY;
    let mut active_alpha = 1.0_f32;
    let mut active_clip = Rect::new(0.0, 0.0, logical_w, logical_h);
    let mut black_backdrop: Option<Rect> = None;

    loop {
        if ops.len() == 2 && black_backdrop.is_none() {
            if let SceneOp::Fill {
                shape,
                transform,
                paint: Paint::Solid(color),
                blend: BlendMode::Normal,
            } = &ops[0]
                && let Some(bg_rect) =
                    axis_aligned_device_rect(shape, active_transform * *transform)
            {
                let bg_clipped = bg_rect.intersect(active_clip);
                let is_transparent = color.components[3] <= 1e-6;
                let is_opaque_black = color.components[0].abs() <= 1e-4
                    && color.components[1].abs() <= 1e-4
                    && color.components[2].abs() <= 1e-4
                    && (color.components[3] - 1.0).abs() <= 1e-4;
                if is_transparent {
                    ops = &ops[1..];
                    continue;
                }
                if is_opaque_black && bg_clipped.width() > 0.0 && bg_clipped.height() > 0.0 {
                    black_backdrop = Some(bg_clipped);
                    ops = &ops[1..];
                    continue;
                }
            }
            return None;
        }
        if ops.len() != 1 {
            return None;
        }
        match &ops[0] {
            SceneOp::Transform {
                transform,
                children,
            } => {
                active_transform *= *transform;
                ops = children;
            }
            SceneOp::Clip { shape, children } => {
                let r = axis_aligned_device_rect(shape, active_transform)?;
                active_clip = active_clip.intersect(r);
                ops = children;
            }
            SceneOp::Group {
                blend: SceneBlend::Native(BlendMode::Normal),
                opacity,
                blur_sigma: None,
                children,
            } => {
                active_alpha *= *opacity;
                ops = children;
            }
            SceneOp::CachedImage {
                source: CachedImageSource::Live(image_id),
                clip,
                image_to_device,
                extend_x,
                extend_y,
                sampling,
                alpha,
                blend,
            } => {
                if *blend != SceneBlend::Native(BlendMode::Normal)
                    || !matches!(extend_x, cherenkov::Extend::Pad)
                    || !matches!(extend_y, cherenkov::Extend::Pad)
                {
                    return None;
                }
                let (src_w, src_h) =
                    if let Some((tex, _)) = cached_images.get_gpu_texture(*image_id) {
                        (f64::from(tex.width()), f64::from(tex.height()))
                    } else {
                        let blit = cached_images.get_blit(*image_id)?;
                        (f64::from(blit.width), f64::from(blit.height))
                    };
                let total_alpha = active_alpha * *alpha;
                if !total_alpha.is_finite() || total_alpha <= 0.0 {
                    return None;
                }
                let image_to_picture = active_transform * *image_to_device;
                let det = image_to_picture.determinant();
                if !det.is_finite() || det.abs() <= 1e-12 {
                    return None;
                }
                let picture_rect =
                    axis_aligned_device_rect(clip, active_transform)?.intersect(active_clip);
                if picture_rect.width() <= 0.0 || picture_rect.height() <= 0.0 {
                    return None;
                }
                let inv = image_to_picture.inverse();
                for corner in [
                    Point::new(picture_rect.x0, picture_rect.y0),
                    Point::new(picture_rect.x1, picture_rect.y0),
                    Point::new(picture_rect.x0, picture_rect.y1),
                    Point::new(picture_rect.x1, picture_rect.y1),
                ] {
                    let src = inv * corner;
                    if !src.x.is_finite()
                        || !src.y.is_finite()
                        || src.x < -1e-3
                        || src.y < -1e-3
                        || src.x > src_w + 1e-3
                        || src.y > src_h + 1e-3
                    {
                        return None;
                    }
                }
                return Some(PassthroughCachedImage {
                    image_id: *image_id,
                    picture_rect,
                    image_to_picture,
                    alpha: total_alpha.clamp(0.0, 1.0),
                    nearest: matches!(sampling, cherenkov::Sampling::Nearest),
                    black_backdrop,
                });
            }
            _ => return None,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct DeviceRoundedClip {
    rect: Rect,
    radii: [f32; 4], // top_left, top_right, bottom_right, bottom_left in device px
}

impl DeviceRoundedClip {
    fn inner_straight_rect(&self) -> Option<Rect> {
        let max_r = f64::from(
            self.radii[0]
                .max(self.radii[1])
                .max(self.radii[2])
                .max(self.radii[3]),
        );
        let x0 = self.rect.x0 + max_r;
        let y0 = self.rect.y0 + max_r;
        let x1 = self.rect.x1 - max_r;
        let y1 = self.rect.y1 - max_r;
        (x1 > x0 && y1 > y0).then_some(Rect::new(x0, y0, x1, y1))
    }

    #[allow(clippy::cast_possible_truncation)]
    const fn to_shader_params(self) -> ([f32; 4], [f32; 4]) {
        (
            [
                self.rect.x0 as f32,
                self.rect.y0 as f32,
                self.rect.x1 as f32,
                self.rect.y1 as f32,
            ],
            self.radii,
        )
    }
}

#[allow(clippy::cast_possible_truncation)]
fn device_rounded_clip_from_local(
    local_rect: Rect,
    radii: kurbo::RoundedRectRadii,
    layer_to_device: Affine,
) -> Result<Option<DeviceRoundedClip>, &'static str> {
    let c = layer_to_device.as_coeffs();
    if !c.iter().all(|v| v.is_finite()) {
        return Err("non_finite_rounded_clip");
    }
    // Require axis-aligned, non-flipped transform for analytical SDF clipping.
    if c[1].abs() > 1e-6 || c[2].abs() > 1e-6 || c[0] <= 0.0 || c[3] <= 0.0 {
        return Err("rotated_rounded_clip");
    }
    let sx = c[0];
    let sy = c[3];
    let dev_rect = axis_aligned_device_rect(&SceneShape::Rect(local_rect), layer_to_device)
        .ok_or("rotated_rounded_clip")?;
    let max_local_r = radii
        .top_left
        .max(radii.top_right)
        .max(radii.bottom_right)
        .max(radii.bottom_left);
    if !max_local_r.is_finite() || max_local_r <= 0.0 {
        // Pure rectangular clip: already covered by active_clip intersection.
        return Ok(None);
    }
    if (sx - sy).abs() > 1e-3 * sx.max(sy).max(1.0) {
        // Non-uniformly scaled rounded corners become elliptical; use Cherenkov.
        return Err("non_uniform_rounded_clip");
    }
    let dev_radii = [
        (radii.top_left * sx).max(0.0) as f32,
        (radii.top_right * sx).max(0.0) as f32,
        (radii.bottom_right * sx).max(0.0) as f32,
        (radii.bottom_left * sx).max(0.0) as f32,
    ];
    if dev_radii.iter().all(|r| *r <= 0.0) {
        return Ok(None);
    }
    Ok(Some(DeviceRoundedClip {
        rect: dev_rect,
        radii: dev_radii,
    }))
}

fn merge_device_rounded_clips(
    parent: Option<DeviceRoundedClip>,
    child: Option<DeviceRoundedClip>,
) -> Result<Option<DeviceRoundedClip>, &'static str> {
    match (parent, child) {
        (None, c) => Ok(c),
        (p, None) => Ok(p),
        (Some(p), Some(c)) => {
            if (p.rect.x0 - c.rect.x0).abs() <= 0.5
                && (p.rect.y0 - c.rect.y0).abs() <= 0.5
                && (p.rect.x1 - c.rect.x1).abs() <= 0.5
                && (p.rect.y1 - c.rect.y1).abs() <= 0.5
            {
                return Ok(Some(DeviceRoundedClip {
                    rect: p.rect.intersect(c.rect),
                    radii: [
                        p.radii[0].max(c.radii[0]),
                        p.radii[1].max(c.radii[1]),
                        p.radii[2].max(c.radii[2]),
                        p.radii[3].max(c.radii[3]),
                    ],
                }));
            }
            if p.inner_straight_rect()
                .is_some_and(|inner| rect_contains_rect(inner, c.rect))
            {
                return Ok(Some(c));
            }
            if c.inner_straight_rect()
                .is_some_and(|inner| rect_contains_rect(inner, p.rect))
            {
                return Ok(Some(p));
            }
            Err("nested_rounded_clip")
        }
    }
}

fn push_device_rounded_clip(
    active: [Option<DeviceRoundedClip>; 2],
    child: Option<DeviceRoundedClip>,
) -> Result<[Option<DeviceRoundedClip>; 2], &'static str> {
    let Some(c) = child else {
        return Ok(active);
    };
    if let Some(p0) = active[0]
        && let Ok(merged) = merge_device_rounded_clips(Some(p0), Some(c))
    {
        return Ok([merged, active[1]]);
    }
    if let Some(p1) = active[1]
        && let Ok(merged) = merge_device_rounded_clips(Some(p1), Some(c))
    {
        return Ok([active[0], merged]);
    }
    if active[0].is_none() {
        return Ok([Some(c), active[1]]);
    }
    if active[1].is_none() {
        return Ok([active[0], Some(c)]);
    }
    Err("nested_rounded_clip")
}

fn shader_params_for_rounded_clips(
    clips: [Option<DeviceRoundedClip>; 2],
    quad_bbox: Rect,
) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
    let mut rects = [[0.0_f32; 4]; 2];
    let mut radii = [[0.0_f32; 4]; 2];
    let mut slot = 0usize;
    for rc in clips.into_iter().flatten() {
        if rc
            .inner_straight_rect()
            .is_some_and(|inner| rect_contains_rect(inner, quad_bbox))
        {
            continue;
        }
        let (r, rad) = rc.to_shader_params();
        rects[slot] = r;
        radii[slot] = rad;
        slot += 1;
        if slot == 2 {
            break;
        }
    }
    (rects[0], radii[0], rects[1], radii[1])
}

fn transformed_rect_device_bbox(r: Rect, affine: Affine) -> Rect {
    let p00 = affine * Point::new(r.x0, r.y0);
    let p10 = affine * Point::new(r.x1, r.y0);
    let p01 = affine * Point::new(r.x0, r.y1);
    let p11 = affine * Point::new(r.x1, r.y1);
    Rect::new(
        p00.x.min(p10.x).min(p01.x).min(p11.x),
        p00.y.min(p10.y).min(p01.y).min(p11.y),
        p00.x.max(p10.x).max(p01.x).max(p11.x),
        p00.y.max(p10.y).max(p01.y).max(p11.y),
    )
}

fn estimate_retained_subtree_device_bbox(
    tree: &RetainedLayerTree,
    layer_id: u64,
    parent_to_device: Affine,
    visited: &mut HashSet<u64>,
) -> Option<Rect> {
    if !visited.insert(layer_id) {
        return None;
    }
    let node = tree.nodes.get(&layer_id)?;
    let props = &node.properties;
    if node.effective_opacity <= 0.0 {
        return None;
    }
    let layer_to_device = parent_to_device * retained_layer_local_affine(node);
    if !layer_to_device.as_coeffs().iter().all(|c| c.is_finite()) {
        return None;
    }
    let local_bounds = Rect::new(0.0, 0.0, props.bounds.width(), props.bounds.height());
    let mut acc: Option<Rect> = None;
    if local_bounds.width() > 0.0
        && local_bounds.height() > 0.0
        && !matches!(node.content, RetainedLayerContent::None)
    {
        acc = Some(transformed_rect_device_bbox(local_bounds, layer_to_device));
    }
    let child_to_device =
        layer_to_device * Affine::translate((-props.scroll_offset[0], -props.scroll_offset[1]));
    for &child_id in &node.children {
        if let Some(child_bbox) =
            estimate_retained_subtree_device_bbox(tree, child_id, child_to_device, visited)
        {
            acc = Some(acc.map_or(child_bbox, |cur| cur.union(child_bbox)));
        }
    }
    if props.masks_to_bounds && local_bounds.width() > 0.0 && local_bounds.height() > 0.0 {
        let mask_bbox = transformed_rect_device_bbox(local_bounds, layer_to_device);
        acc = acc.map(|r| r.intersect(mask_bbox));
    }
    if let Some((clip_rect, _)) = props.rounded_clip {
        let clip_bbox = transformed_rect_device_bbox(clip_rect, layer_to_device);
        acc = acc.map(|r| r.intersect(clip_bbox));
    }
    acc.filter(|r| r.width() > 0.0 && r.height() > 0.0)
}

#[allow(clippy::too_many_arguments)]
fn push_retained_quad_op(
    steps: &mut Vec<RetainedDrawStep>,
    source: impl Into<RetainedInput>,
    pipeline: RetainedBlitPipeline,
    opaque_src: f32,
    tex_width: u32,
    tex_height: u32,
    local_rect: Rect,
    rect_to_device: Affine,
    image_to_device: Affine,
    active_clip: Rect,
    active_rounded_clips: [Option<DeviceRoundedClip>; 2],
    target_rect: Rect,
    target_size: RenderSize,
    alpha: f32,
) -> Result<(), &'static str> {
    if !alpha.is_finite() || alpha <= 0.0 {
        return Ok(());
    }
    let det = image_to_device.determinant();
    if !det.is_finite() || det.abs() <= 1e-12 {
        return Ok(());
    }
    let full_scissor = full_target_scissor(target_size);
    let (quad_px, quad_bbox, scissor) = if let Some(dev_rect) =
        axis_aligned_device_rect(&SceneShape::Rect(local_rect), rect_to_device)
    {
        let clipped = dev_rect.intersect(active_clip);
        if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
            return Ok(());
        }
        (
            [
                Point::new(clipped.x0, clipped.y0),
                Point::new(clipped.x1, clipped.y0),
                Point::new(clipped.x0, clipped.y1),
                Point::new(clipped.x1, clipped.y1),
            ],
            clipped,
            full_scissor,
        )
    } else {
        let p00 = rect_to_device * Point::new(local_rect.x0, local_rect.y0);
        let p10 = rect_to_device * Point::new(local_rect.x1, local_rect.y0);
        let p01 = rect_to_device * Point::new(local_rect.x0, local_rect.y1);
        let p11 = rect_to_device * Point::new(local_rect.x1, local_rect.y1);
        let bbox = Rect::new(
            p00.x.min(p10.x).min(p01.x).min(p11.x),
            p00.y.min(p10.y).min(p01.y).min(p11.y),
            p00.x.max(p10.x).max(p01.x).max(p11.x),
            p00.y.max(p10.y).max(p01.y).max(p11.y),
        );
        let inter = bbox.intersect(active_clip);
        if inter.width() <= 0.0 || inter.height() <= 0.0 {
            return Ok(());
        }
        let scissor = if rect_contains_rect(active_clip, bbox) {
            full_scissor
        } else {
            exact_integer_scissor(active_clip, target_rect).ok_or("fractional_rotated_scissor")?
        };
        ([p00, p10, p01, p11], inter, scissor)
    };
    let (clip_rect, clip_radii, clip_rect2, clip_radii2) =
        shader_params_for_rounded_clips(active_rounded_clips, quad_bbox);
    steps.push(RetainedDrawStep::Quad(RetainedBlitOp {
        source: source.into(),
        pipeline,
        opaque_src,
        tex_width,
        tex_height,
        quad_px,
        device_to_image: image_to_device.inverse(),
        scissor,
        alpha: alpha.clamp(0.0, 1.0),
        clip_rect,
        clip_radii,
        clip_rect2,
        clip_radii2,
    }));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_retained_picture_direct_blit(
    layer_id: u64,
    node: &RetainedLayerNode,
    submission: &SceneSubmission,
    content_size: [u32; 2],
    cached_images: &CachedImageCache,
    local_bounds: Rect,
    layer_to_device: Affine,
    node_clip: Rect,
    node_rounded_clips: [Option<DeviceRoundedClip>; 2],
    effective_alpha: f32,
    target_rect: Rect,
    target_size: RenderSize,
    target_format: PixelFormat,
    output_space: ColorSpace,
    steps: &mut Vec<RetainedDrawStep>,
) -> Result<(), &'static str> {
    if let Some(cached_blit) = &node.cached_blit {
        let (pipeline, opaque_src) =
            select_retained_blit_pipeline(target_format, output_space, cached_blit.source_kind)
                .ok_or("unsupported_picture_pipeline")?;
        let image_to_device = layer_to_device
            * Affine::scale_non_uniform(
                local_bounds.width() / f64::from(cached_blit.width.max(1)),
                local_bounds.height() / f64::from(cached_blit.height.max(1)),
            );
        return push_retained_quad_op(
            steps,
            RetainedBlitSource::RetainedLayer {
                layer_id,
                nearest: false,
            },
            pipeline,
            opaque_src,
            cached_blit.width,
            cached_blit.height,
            local_bounds,
            layer_to_device,
            image_to_device,
            node_clip,
            node_rounded_clips,
            target_rect,
            target_size,
            effective_alpha,
        );
    }
    let Some((logical_w, logical_h)) = retained_picture_logical_size(content_size, local_bounds)
    else {
        return Ok(());
    };
    let Some(passthrough) =
        try_extract_passthrough_cached_image(submission, logical_w, logical_h, cached_images)
    else {
        return Ok(());
    };
    let blit = cached_images
        .get_blit(passthrough.image_id)
        .ok_or("missing_passthrough_blit")?;
    let (pipeline, opaque_src) =
        select_retained_blit_pipeline(target_format, output_space, blit.source_kind)
            .ok_or("unsupported_passthrough_pipeline")?;
    let pic_to_local = Affine::scale_non_uniform(
        local_bounds.width() / logical_w,
        local_bounds.height() / logical_h,
    );
    let pic_to_device = layer_to_device * pic_to_local;
    if let Some(bg_rect) = passthrough.black_backdrop {
        let (bg_pipeline, bg_opaque) = select_retained_blit_pipeline(
            target_format,
            output_space,
            source_kind_for_preserved(PixelFormat::Rgba8, ColorSpace::Srgb),
        )
        .ok_or("unsupported_passthrough_bg_pipeline")?;
        let bg_to_device = pic_to_device
            * Affine::translate((bg_rect.x0, bg_rect.y0))
            * Affine::scale_non_uniform(bg_rect.width().max(1.0), bg_rect.height().max(1.0));
        push_retained_quad_op(
            steps,
            RetainedBlitSource::SolidBlack,
            bg_pipeline,
            bg_opaque,
            1,
            1,
            bg_rect,
            pic_to_device,
            bg_to_device,
            node_clip,
            node_rounded_clips,
            target_rect,
            target_size,
            effective_alpha,
        )?;
    }
    let image_to_device = pic_to_device * passthrough.image_to_picture;
    push_retained_quad_op(
        steps,
        RetainedBlitSource::CachedImage {
            image_id: passthrough.image_id,
            nearest: passthrough.nearest,
        },
        pipeline,
        opaque_src,
        blit.width,
        blit.height,
        passthrough.picture_rect,
        pic_to_device,
        image_to_device,
        node_clip,
        node_rounded_clips,
        target_rect,
        target_size,
        effective_alpha * passthrough.alpha,
    )
}

#[allow(clippy::too_many_arguments)]
fn collect_retained_external_slot_direct_blit(
    image_id: u64,
    src_size: [u32; 2],
    sampling: InterpolationQuality,
    cached_images: &CachedImageCache,
    local_bounds: Rect,
    layer_to_device: Affine,
    node_clip: Rect,
    node_rounded_clips: [Option<DeviceRoundedClip>; 2],
    effective_alpha: f32,
    target_rect: Rect,
    target_size: RenderSize,
    target_format: PixelFormat,
    output_space: ColorSpace,
    steps: &mut Vec<RetainedDrawStep>,
) -> Result<(), &'static str> {
    if !cached_images.contains(image_id) {
        return Ok(());
    }
    let blit = cached_images
        .get_blit(image_id)
        .ok_or("missing_external_slot_blit")?;
    let (pipeline, opaque_src) =
        select_retained_blit_pipeline(target_format, output_space, blit.source_kind)
            .ok_or("unsupported_external_slot_pipeline")?;
    let nearest = matches!(sampling, InterpolationQuality::Nearest);
    let _ = src_size;
    let image_to_device = layer_to_device
        * Affine::scale_non_uniform(
            local_bounds.width() / f64::from(blit.width.max(1)),
            local_bounds.height() / f64::from(blit.height.max(1)),
        );
    push_retained_quad_op(
        steps,
        RetainedBlitSource::CachedImage { image_id, nearest },
        pipeline,
        opaque_src,
        blit.width,
        blit.height,
        local_bounds,
        layer_to_device,
        image_to_device,
        node_clip,
        node_rounded_clips,
        target_rect,
        target_size,
        effective_alpha,
    )
}

#[allow(clippy::too_many_arguments)]
fn collect_retained_direct_blit_content(
    layer_id: u64,
    node: &RetainedLayerNode,
    cached_images: &CachedImageCache,
    local_bounds: Rect,
    layer_to_device: Affine,
    node_clip: Rect,
    node_rounded_clips: [Option<DeviceRoundedClip>; 2],
    effective_alpha: f32,
    target_rect: Rect,
    target_size: RenderSize,
    target_format: PixelFormat,
    output_space: ColorSpace,
    steps: &mut Vec<RetainedDrawStep>,
) -> Result<(), &'static str> {
    if local_bounds.width() <= 0.0 || local_bounds.height() <= 0.0 {
        return Ok(());
    }
    match &node.content {
        RetainedLayerContent::None => Ok(()),
        RetainedLayerContent::Picture {
            submission,
            content_size,
        } => collect_retained_picture_direct_blit(
            layer_id,
            node,
            submission,
            *content_size,
            cached_images,
            local_bounds,
            layer_to_device,
            node_clip,
            node_rounded_clips,
            effective_alpha,
            target_rect,
            target_size,
            target_format,
            output_space,
            steps,
        ),
        RetainedLayerContent::ExternalSlot {
            image_id,
            src_size,
            sampling,
        } => collect_retained_external_slot_direct_blit(
            *image_id,
            *src_size,
            *sampling,
            cached_images,
            local_bounds,
            layer_to_device,
            node_clip,
            node_rounded_clips,
            effective_alpha,
            target_rect,
            target_size,
            target_format,
            output_space,
            steps,
        ),
    }
}

fn retained_layer_props_direct_eligible(props: &RetainedLayerProps) -> Result<(), &'static str> {
    if SceneBlend::from_webcore(2 /* SourceOver */, props.blend_mode)
        != SceneBlend::Native(BlendMode::Normal)
    {
        return Err("blend_mode");
    }
    Ok(())
}

fn retained_layer_allows_flat_opacity(
    tree: &RetainedLayerTree,
    node: &RetainedLayerNode,
    local_bounds: Rect,
    sorted_children: &[u64],
    opacity: f32,
) -> bool {
    if opacity >= 1.0 {
        return true;
    }
    let has_own_content = !matches!(node.content, RetainedLayerContent::None)
        && local_bounds.width() > 0.0
        && local_bounds.height() > 0.0;
    let visible_children = sorted_children
        .iter()
        .filter(|child_id| {
            tree.nodes
                .get(child_id)
                .is_some_and(|child| child.effective_opacity > 0.0)
        })
        .count();
    !((has_own_content && visible_children > 0) || visible_children > 1)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn collect_retained_direct_blit_node(
    tree: &RetainedLayerTree,
    cached_images: &CachedImageCache,
    layer_id: u64,
    parent_to_device: Affine,
    scale: f32,
    active_clip: Rect,
    active_rounded_clips: [Option<DeviceRoundedClip>; 2],
    parent_alpha: f32,
    target_rect: Rect,
    target_size: RenderSize,
    target_format: PixelFormat,
    output_space: ColorSpace,
    group_depth: u8,
    visited: &mut HashSet<u64>,
    steps: &mut Vec<RetainedDrawStep>,
) -> Result<(), &'static str> {
    if !visited.insert(layer_id) {
        return Ok(());
    }
    let Some(node) = tree.nodes.get(&layer_id) else {
        return Ok(());
    };
    let props = &node.properties;
    let opacity = node.effective_opacity;
    if opacity <= 0.0 {
        return Ok(());
    }

    let layer_to_device = parent_to_device * retained_layer_local_affine(node);
    if !layer_to_device.as_coeffs().iter().all(|c| c.is_finite()) {
        return Err("non_finite_transform");
    }
    let child_to_device =
        layer_to_device * Affine::translate((-props.scroll_offset[0], -props.scroll_offset[1]));
    let local_bounds = Rect::new(0.0, 0.0, props.bounds.width(), props.bounds.height());

    let mut sorted_children = node.children.clone();
    sorted_children.sort_by_key(|child_id| {
        tree.nodes
            .get(child_id)
            .map_or(0, |child| child.properties.z_order)
    });
    let has_visible_children = sorted_children.iter().any(|child_id| {
        tree.nodes
            .get(child_id)
            .is_some_and(|child| child.effective_opacity > 0.0)
    });

    let mut node_clip =
        if props.masks_to_bounds && local_bounds.width() > 0.0 && local_bounds.height() > 0.0 {
            if let Some(dev_mask) =
                axis_aligned_device_rect(&SceneShape::Rect(local_bounds), layer_to_device)
            {
                let clipped = active_clip.intersect(dev_mask);
                if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                    return Ok(());
                }
                clipped
            } else if !has_visible_children {
                // Leaf rotated layer: its own textured quad is already bounded to local_bounds.
                let dev_bbox = transformed_rect_device_bbox(local_bounds, layer_to_device);
                let clipped = active_clip.intersect(dev_bbox);
                if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                    return Ok(());
                }
                active_clip
            } else {
                return Err("rotated_masks_to_bounds");
            }
        } else {
            active_clip
        };

    let local_rc = if let Some((clip_rect, radii)) = props.rounded_clip {
        let dev_clip_rect = axis_aligned_device_rect(&SceneShape::Rect(clip_rect), layer_to_device)
            .ok_or("rotated_rounded_clip")?;
        node_clip = node_clip.intersect(dev_clip_rect);
        if node_clip.width() <= 0.0 || node_clip.height() <= 0.0 {
            return Ok(());
        }
        device_rounded_clip_from_local(clip_rect, radii, layer_to_device)?
    } else {
        None
    };

    // Only reject blend after visibility culling so offscreen
    // clipped layers do not force a fullscreen Cherenkov fallback.
    retained_layer_props_direct_eligible(props)?;

    if let Some(sigma) = props
        .backdrop_blur_sigma
        .filter(|s| s.is_finite() && *s > 0.0)
    {
        let visible = transformed_rect_device_bbox(local_bounds, layer_to_device)
            .intersect(node_clip)
            .intersect(target_rect);
        if visible.width() > 0.0 && visible.height() > 0.0 {
            let sigma = sigma * scale;
            // The horizontal kernel reads directly from the target. Only the
            // vertical pass needs extra rows of horizontal results.
            let halo = f64::from((sigma * 2.5).ceil());
            let region = visible.inflate(0.0, halo).expand().intersect(target_rect);
            let size = RenderSize {
                width: NonZeroU32::new(region.width() as u32).ok_or("empty backdrop width")?,
                height: NonZeroU32::new(region.height() as u32).ok_or("empty backdrop height")?,
            };
            let source_kind = source_kind_for_preserved(target_format, output_space);
            let (pipeline, opaque_src) =
                select_retained_blit_pipeline(target_format, output_space, source_kind)
                    .ok_or("backdrop format")?;
            push_retained_quad_op(
                steps,
                RetainedInput::Backdrop {
                    origin: [region.x0 as u32, region.y0 as u32],
                    size,
                    sigma,
                    source_kind,
                },
                pipeline,
                opaque_src,
                size.width.get(),
                size.height.get(),
                local_bounds,
                layer_to_device,
                Affine::translate((region.x0, region.y0)),
                node_clip,
                push_device_rounded_clip(active_rounded_clips, local_rc)?,
                target_rect,
                target_size,
                parent_alpha * opacity,
            )?;
        }
    }

    let blur_sigma_dev = props
        .blur_sigma
        .filter(|sigma| sigma.is_finite() && *sigma > 0.0)
        .map(|sigma| sigma * scale)
        .filter(|sigma| sigma.is_finite() && *sigma > 0.0);
    let needs_group_opacity =
        !retained_layer_allows_flat_opacity(tree, node, local_bounds, &sorted_children, opacity);

    if blur_sigma_dev.is_some() || needs_group_opacity {
        if group_depth >= 4 {
            return Err("deep_group_nesting");
        }
        let mut bbox_visited = HashSet::new();
        let Some(raw_bbox) = estimate_retained_subtree_device_bbox(
            tree,
            layer_id,
            parent_to_device,
            &mut bbox_visited,
        ) else {
            return Ok(());
        };
        let blur_pad = blur_sigma_dev.map_or(0.0, |s| (f64::from(s) * 2.5).ceil());
        let scratch_bound_clip = active_clip.inflate(blur_pad, blur_pad);
        let scratch_raw = raw_bbox
            .inflate(blur_pad, blur_pad)
            .intersect(scratch_bound_clip)
            .intersect(target_rect.inflate(blur_pad, blur_pad));
        let sx0 = scratch_raw.x0.floor();
        let sy0 = scratch_raw.y0.floor();
        let sx1 = scratch_raw.x1.ceil();
        let sy1 = scratch_raw.y1.ceil();
        let scratch_width_dev = sx1 - sx0;
        let scratch_height_dev = sy1 - sy0;
        if scratch_width_dev <= 0.0 || scratch_height_dev <= 0.0 {
            return Ok(());
        }
        let scratch_rect = Rect::new(sx0, sy0, sx1, sy1);
        let dst_rect = scratch_rect.intersect(active_clip);
        if dst_rect.width() <= 0.0 || dst_rect.height() <= 0.0 {
            return Ok(());
        }

        // Downscale large Gaussian blurs (sigma > 8px) by power-of-2 so the separable
        // compute pass stays bounded to <= 41 taps while preserving identical smooth output.
        let mut ds = 1.0_f64;
        if let Some(sigma) = blur_sigma_dev {
            while f64::from(sigma) / ds > 8.0 && ds < 16.0 {
                ds *= 2.0;
            }
        }
        let scratch_w = ((scratch_width_dev / ds).ceil() as u32).clamp(1, 4096);
        let scratch_h = ((scratch_height_dev / ds).ceil() as u32).clamp(1, 4096);
        let scratch_size = RenderSize {
            width: NonZeroU32::new(scratch_w).expect("clamped nonzero scratch width"),
            height: NonZeroU32::new(scratch_h).expect("clamped nonzero scratch height"),
        };
        let scratch_target_rect = Rect::new(0.0, 0.0, f64::from(scratch_w), f64::from(scratch_h));
        let (scratch_wgpu_format, scratch_format, scratch_space, scratch_source_kind) =
            if blur_sigma_dev.is_some() {
                (
                    wgpu::TextureFormat::Rgba8Unorm,
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                    SOURCE_KIND_PREMUL_SRGB,
                )
            } else if target_format == PixelFormat::Rgba16F {
                (
                    wgpu::TextureFormat::Rgba16Float,
                    PixelFormat::Rgba16F,
                    ColorSpace::LinearDisplayP3,
                    SOURCE_KIND_PREMUL_LINEAR_P3,
                )
            } else if output_space == ColorSpace::DisplayP3 {
                (
                    wgpu::TextureFormat::Rgba8Unorm,
                    PixelFormat::Rgba8,
                    ColorSpace::DisplayP3,
                    SOURCE_KIND_PREMUL_ENCODED_P3,
                )
            } else {
                (
                    wgpu::TextureFormat::Rgba8Unorm,
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                    SOURCE_KIND_PREMUL_SRGB,
                )
            };
        let (composite_pipeline, composite_opaque_src) =
            select_retained_blit_pipeline(target_format, output_space, scratch_source_kind)
                .ok_or("unsupported_group_pipeline")?;

        let to_scratch = Affine::scale(1.0 / ds) * Affine::translate((-sx0, -sy0));
        let scratch_layer_to_device = to_scratch * layer_to_device;
        let scratch_child_to_device = to_scratch * child_to_device;
        let scratch_scale = (f64::from(scale) / ds) as f32;
        let scratch_node_clip =
            transformed_rect_device_bbox(node_clip, to_scratch).intersect(scratch_target_rect);
        let scratch_local_rc = if let Some((clip_rect, radii)) = props.rounded_clip {
            device_rounded_clip_from_local(clip_rect, radii, scratch_layer_to_device)?
        } else {
            None
        };
        let scratch_rounded_clips = [scratch_local_rc, None];

        let mut child_steps = Vec::with_capacity(sorted_children.len() + 1);
        collect_retained_direct_blit_content(
            layer_id,
            node,
            cached_images,
            local_bounds,
            scratch_layer_to_device,
            scratch_node_clip,
            scratch_rounded_clips,
            1.0,
            scratch_target_rect,
            scratch_size,
            scratch_format,
            scratch_space,
            &mut child_steps,
        )?;
        for child_id in sorted_children {
            collect_retained_direct_blit_node(
                tree,
                cached_images,
                child_id,
                scratch_child_to_device,
                scratch_scale,
                scratch_node_clip,
                scratch_rounded_clips,
                1.0,
                scratch_target_rect,
                scratch_size,
                scratch_format,
                scratch_space,
                group_depth + 1,
                visited,
                &mut child_steps,
            )?;
        }
        if child_steps.is_empty() {
            return Ok(());
        }

        let (clip_rect, clip_radii, clip_rect2, clip_radii2) =
            shader_params_for_rounded_clips(active_rounded_clips, dst_rect);
        let quad_px = [
            Point::new(dst_rect.x0, dst_rect.y0),
            Point::new(dst_rect.x1, dst_rect.y0),
            Point::new(dst_rect.x0, dst_rect.y1),
            Point::new(dst_rect.x1, dst_rect.y1),
        ];
        steps.push(RetainedDrawStep::Group {
            scratch_size,
            scratch_wgpu_format,
            blur_sigma_scratch: blur_sigma_dev.map(|s| (f64::from(s) / ds) as f32),
            pipeline: composite_pipeline,
            opaque_src: composite_opaque_src,
            quad_px,
            device_to_image: to_scratch,
            scissor: full_target_scissor(target_size),
            alpha: (parent_alpha * opacity).clamp(0.0, 1.0),
            clip_rect,
            clip_radii,
            clip_rect2,
            clip_radii2,
            steps: child_steps,
        });
        return Ok(());
    }

    let node_rounded_clips = push_device_rounded_clip(active_rounded_clips, local_rc)?;
    let effective_alpha = parent_alpha * opacity;
    collect_retained_direct_blit_content(
        layer_id,
        node,
        cached_images,
        local_bounds,
        layer_to_device,
        node_clip,
        node_rounded_clips,
        effective_alpha,
        target_rect,
        target_size,
        target_format,
        output_space,
        steps,
    )?;

    for child_id in sorted_children {
        collect_retained_direct_blit_node(
            tree,
            cached_images,
            child_id,
            child_to_device,
            scale,
            node_clip,
            node_rounded_clips,
            effective_alpha,
            target_rect,
            target_size,
            target_format,
            output_space,
            group_depth,
            visited,
            steps,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn emit_retained_layer_node(
    tree: &RetainedLayerTree,
    layer_id: u64,
    surface: &Surface<Gpu>,
    tx: &mut cherenkov::Transaction<'_, Gpu>,
    parent: &Layer,
    parent_clips: &[SceneShape],
    parent_to_device: Affine,
    scale: f32,
    layer_source_kind: u32,
    visited: &mut HashSet<u64>,
    ctx: &mut LoweringContext<'_>,
    parent_children: &mut Vec<Layer>,
) {
    if !visited.insert(layer_id) {
        return;
    }
    let Some(node) = tree.nodes.get(&layer_id) else {
        return;
    };
    let props = &node.properties;
    let opacity = node.effective_opacity;
    if opacity <= 0.0 {
        return;
    }

    let layer_to_device = parent_to_device * retained_layer_local_affine(node);
    let child_to_device =
        layer_to_device * Affine::translate((-props.scroll_offset[0], -props.scroll_offset[1]));
    let local_bounds = Rect::new(0.0, 0.0, props.bounds.width(), props.bounds.height());
    let transformed_rect_bbox = |r: Rect| {
        let p00 = layer_to_device * Point::new(r.x0, r.y0);
        let p10 = layer_to_device * Point::new(r.x1, r.y0);
        let p01 = layer_to_device * Point::new(r.x0, r.y1);
        let p11 = layer_to_device * Point::new(r.x1, r.y1);
        Rect::new(
            p00.x.min(p10.x).min(p01.x).min(p11.x),
            p00.y.min(p10.y).min(p01.y).min(p11.y),
            p00.x.max(p10.x).max(p01.x).max(p11.x),
            p00.y.max(p10.y).max(p01.y).max(p11.y),
        )
    };
    if props.masks_to_bounds && local_bounds.width() > 0.0 && local_bounds.height() > 0.0 {
        let vis = transformed_rect_bbox(local_bounds).intersect(ctx.visible_bounds);
        if vis.width() <= 0.0 || vis.height() <= 0.0 {
            return;
        }
    }
    if let Some((clip_rect, _)) = props.rounded_clip {
        let vis = transformed_rect_bbox(clip_rect).intersect(ctx.visible_bounds);
        if vis.width() <= 0.0 || vis.height() <= 0.0 {
            return;
        }
    }

    let mut layer_clips = parent_clips.to_vec();
    if props.masks_to_bounds && local_bounds.width() > 0.0 && local_bounds.height() > 0.0 {
        layer_clips.push(SceneShape::Rect(local_bounds).transformed(layer_to_device));
    }
    if let Some((clip_rect, radii)) = props.rounded_clip {
        layer_clips.push(
            SceneShape::RoundedRect(kurbo::RoundedRect::from_rect(clip_rect, radii))
                .transformed(layer_to_device),
        );
    }

    let blend = match SceneBlend::from_webcore(2 /* SourceOver */, props.blend_mode) {
        SceneBlend::Native(mode) => mode,
        SceneBlend::PlusDarker => BlendMode::Normal,
    };
    let blur_sigma = props
        .blur_sigma
        .filter(|sigma| sigma.is_finite() && *sigma > 0.0)
        .map(|sigma| sigma * scale)
        .filter(|sigma| sigma.is_finite() && *sigma > 0.0);

    let mut sorted_children = node.children.clone();
    sorted_children.sort_by_key(|child_id| {
        tree.nodes
            .get(child_id)
            .map_or(0, |child| child.properties.z_order)
    });

    emit_blended_layer(
        surface,
        tx,
        parent,
        &BlendedLayerSpec {
            blend,
            opacity,
            blur_sigma,
            clips: &layer_clips,
            inner_blends: !sorted_children.is_empty(),
            allow_direct_clip_on_normal: false,
            is_gpu_content: true,
        },
        ctx,
        parent_children,
        |surface, tx, target, ctx, nested| {
            emit_retained_layer_content(
                node,
                local_bounds,
                layer_to_device,
                layer_source_kind,
                surface,
                tx,
                target,
                ctx,
                nested,
            );
            for child_id in sorted_children {
                emit_retained_layer_node(
                    tree,
                    child_id,
                    surface,
                    tx,
                    target,
                    &[],
                    child_to_device,
                    scale,
                    layer_source_kind,
                    visited,
                    ctx,
                    nested,
                );
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_sampled_layer_texture_with_transform(
    texture: wgpu::Texture,
    source_kind: u32,
    src_w: f64,
    src_h: f64,
    image_to_device: Affine,
    device_clip: SceneShape,
    bilinear: bool,
    opacity: f32,
    surface: &Surface<Gpu>,
    tx: &mut cherenkov::Transaction<'_, Gpu>,
    target: &Layer,
    ctx: &mut LoweringContext<'_>,
    nested: &mut Vec<Layer>,
) {
    let producer = make_fullscreen_sample_producer(
        ctx.engine,
        ctx.external_sampler,
        texture,
        source_kind,
        image_to_device,
        Rect::new(0.0, 0.0, src_w, src_h),
        (src_w, src_h),
        false,
        false,
        bilinear,
        opacity,
    );
    emit_blended_layer(
        surface,
        tx,
        target,
        &BlendedLayerSpec {
            blend: BlendMode::Normal,
            opacity: 1.0,
            blur_sigma: None,
            clips: &[device_clip],
            inner_blends: false,
            allow_direct_clip_on_normal: false,
            is_gpu_content: true,
        },
        ctx,
        nested,
        |_surface, tx, child_target, ctx, _inner| {
            tx[child_target].content(producer.at(ctx.size));
            ctx.producers.push(producer);
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_sampled_layer_texture(
    texture: wgpu::Texture,
    source_kind: u32,
    src_w: f64,
    src_h: f64,
    local_bounds: Rect,
    device_clip: SceneShape,
    layer_to_device: Affine,
    bilinear: bool,
    surface: &Surface<Gpu>,
    tx: &mut cherenkov::Transaction<'_, Gpu>,
    target: &Layer,
    ctx: &mut LoweringContext<'_>,
    nested: &mut Vec<Layer>,
) {
    let image_to_device = layer_to_device
        * Affine::scale_non_uniform(local_bounds.width() / src_w, local_bounds.height() / src_h);
    emit_sampled_layer_texture_with_transform(
        texture,
        source_kind,
        src_w,
        src_h,
        image_to_device,
        device_clip,
        bilinear,
        1.0,
        surface,
        tx,
        target,
        ctx,
        nested,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_retained_external_slot(
    image_id: u64,
    src_size: [u32; 2],
    sampling: InterpolationQuality,
    local_bounds: Rect,
    device_clip: SceneShape,
    layer_to_device: Affine,
    surface: &Surface<Gpu>,
    tx: &mut cherenkov::Transaction<'_, Gpu>,
    target: &Layer,
    ctx: &mut LoweringContext<'_>,
    nested: &mut Vec<Layer>,
) {
    let bilinear = !matches!(sampling, InterpolationQuality::Nearest);
    if let Some((gpu_tex, source_kind)) = ctx.cached_images.get_gpu_texture(image_id) {
        let src_w = f64::from(if src_size[0] > 0 {
            src_size[0]
        } else {
            gpu_tex.width()
        });
        let src_h = f64::from(if src_size[1] > 0 {
            src_size[1]
        } else {
            gpu_tex.height()
        });
        emit_sampled_layer_texture(
            gpu_tex.clone(),
            source_kind,
            src_w,
            src_h,
            local_bounds,
            device_clip,
            layer_to_device,
            bilinear,
            surface,
            tx,
            target,
            ctx,
            nested,
        );
    } else if let Some(blit) = ctx.cached_images.get_blit(image_id) {
        let src_w = f64::from(if src_size[0] > 0 {
            src_size[0]
        } else {
            blit.width
        });
        let src_h = f64::from(if src_size[1] > 0 {
            src_size[1]
        } else {
            blit.height
        });
        emit_sampled_layer_texture(
            blit.texture.clone(),
            blit.source_kind,
            src_w,
            src_h,
            local_bounds,
            device_clip,
            layer_to_device,
            bilinear,
            surface,
            tx,
            target,
            ctx,
            nested,
        );
    } else if let Some(cherenkov_id) = ctx.cached_images.get_id(image_id) {
        let src_w = f64::from(src_size[0].max(1));
        let src_h = f64::from(src_size[1].max(1));
        let image_to_device = layer_to_device
            * Affine::scale_non_uniform(
                local_bounds.width() / src_w,
                local_bounds.height() / src_h,
            );
        let paint = Paint::Image(ImagePattern {
            image: cherenkov_id,
            transform: image_to_device,
            extend_x: cherenkov::Extend::Pad,
            extend_y: cherenkov::Extend::Pad,
            sampling: if bilinear {
                cherenkov::Sampling::Linear
            } else {
                cherenkov::Sampling::Nearest
            },
        });
        let picture = Picture::record(|r| {
            record_shape_fill(r, &device_clip, paint);
        });
        let content_layer = surface.layer();
        tx[&content_layer].content(picture);
        tx[target].push(&content_layer);
        nested.push(content_layer);
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn emit_retained_layer_content(
    node: &RetainedLayerNode,
    local_bounds: Rect,
    layer_to_device: Affine,
    layer_source_kind: u32,
    surface: &Surface<Gpu>,
    tx: &mut cherenkov::Transaction<'_, Gpu>,
    target: &Layer,
    ctx: &mut LoweringContext<'_>,
    nested: &mut Vec<Layer>,
) {
    if local_bounds.width() <= 0.0 || local_bounds.height() <= 0.0 {
        return;
    }
    let device_clip = SceneShape::Rect(local_bounds).transformed(layer_to_device);

    match &node.content {
        RetainedLayerContent::None => {}
        RetainedLayerContent::Picture {
            submission,
            content_size,
        } => {
            if let Some(cached_tex) = &node.cached_texture {
                let node_source_kind = node
                    .cached_blit
                    .as_ref()
                    .map_or(layer_source_kind, |blit| blit.source_kind);
                emit_sampled_layer_texture(
                    cached_tex.texture().clone(),
                    node_source_kind,
                    f64::from(cached_tex.size().width.get()),
                    f64::from(cached_tex.size().height.get()),
                    local_bounds,
                    device_clip,
                    layer_to_device,
                    true,
                    surface,
                    tx,
                    target,
                    ctx,
                    nested,
                );
            } else if let Some((logical_w, logical_h)) =
                retained_picture_logical_size(*content_size, local_bounds)
                && let Some(passthrough) = try_extract_passthrough_cached_image(
                    submission,
                    logical_w,
                    logical_h,
                    ctx.cached_images,
                )
            {
                let pic_to_local = Affine::scale_non_uniform(
                    local_bounds.width() / logical_w,
                    local_bounds.height() / logical_h,
                );
                let pic_to_device = layer_to_device * pic_to_local;
                if let Some(bg_rect) = passthrough.black_backdrop {
                    let bg_clip = SceneShape::Rect(bg_rect).transformed(pic_to_device);
                    let picture = Picture::record(|r| {
                        record_shape_fill(
                            r,
                            &bg_clip,
                            Paint::Solid(WorkingColor::new([0.0, 0.0, 0.0, 1.0])),
                        );
                    });
                    let bg_layer = surface.layer();
                    tx[&bg_layer].content(picture);
                    tx[target].push(&bg_layer);
                    nested.push(bg_layer);
                }
                let passthrough_clip =
                    SceneShape::Rect(passthrough.picture_rect).transformed(pic_to_device);
                let image_to_device = pic_to_device * passthrough.image_to_picture;
                if let Some((gpu_tex, source_kind)) =
                    ctx.cached_images.get_gpu_texture(passthrough.image_id)
                {
                    emit_sampled_layer_texture_with_transform(
                        gpu_tex.clone(),
                        source_kind,
                        f64::from(gpu_tex.width()),
                        f64::from(gpu_tex.height()),
                        image_to_device,
                        passthrough_clip,
                        !passthrough.nearest,
                        passthrough.alpha,
                        surface,
                        tx,
                        target,
                        ctx,
                        nested,
                    );
                } else if let Some(blit) = ctx.cached_images.get_blit(passthrough.image_id) {
                    emit_sampled_layer_texture_with_transform(
                        blit.texture.clone(),
                        blit.source_kind,
                        f64::from(blit.width),
                        f64::from(blit.height),
                        image_to_device,
                        passthrough_clip,
                        !passthrough.nearest,
                        passthrough.alpha,
                        surface,
                        tx,
                        target,
                        ctx,
                        nested,
                    );
                }
            }
        }
        RetainedLayerContent::ExternalSlot {
            image_id,
            src_size,
            sampling,
        } => {
            emit_retained_external_slot(
                *image_id,
                *src_size,
                *sampling,
                local_bounds,
                device_clip,
                layer_to_device,
                surface,
                tx,
                target,
                ctx,
                nested,
            );
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExternalSampleParams {
    inv_row0: [f32; 4],
    inv_row1: [f32; 4],
    src_rect: [f32; 4],
    tile_size: [f32; 4],
    flags: [u32; 4],
    extra: [f32; 4],
}

struct ExternalSamplePipeline {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    linear_sampler: wgpu::Sampler,
}

impl ExternalSamplePipeline {
    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel external sample layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel external sample pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let module = shader_module(
            device,
            "Monel external sample shader",
            include_str!("shaders/external_sample.wgsl"),
        );
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Monel external sample pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Monel external sample linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            bind_group_layout,
            pipeline,
            linear_sampler,
        }
    }
}

struct ExternalSampleProducer {
    pipeline: Arc<ExternalSamplePipeline>,
    source_texture: wgpu::Texture,
    params: ExternalSampleParams,
}

impl GpuContent for ExternalSampleProducer {
    async fn setup(&mut self, _context: &interop_wgpu::Context<'_>) {}

    fn render(&mut self, frame: &mut interop_wgpu::Frame<'_>) {
        let uniform = frame
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Monel external sample params"),
                contents: bytemuck::bytes_of(&self.params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = self
            .source_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = frame.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel external sample bind group"),
            layout: &self.pipeline.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.pipeline.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let mut encoder = frame
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Monel external sample encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel external sample pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        frame.queue.submit([encoder.finish()]);
    }
}

struct PlusDarkerPass {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl PlusDarkerPass {
    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel PlusDarker layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel PlusDarker pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel PlusDarker shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/plus_darker.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Monel PlusDarker pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            bind_group_layout,
            pipeline,
        }
    }

    fn apply(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dst: &wgpu::Texture,
        src: &wgpu::Texture,
        size: RenderSize,
    ) -> wgpu::Texture {
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Monel PlusDarker output"),
            size: wgpu::Extent3d {
                width: size.width.get(),
                height: size.height.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
        let src_view = src.create_view(&wgpu::TextureViewDescriptor::default());
        let out_view = output.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel PlusDarker bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel PlusDarker encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel PlusDarker pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        output
    }
}

fn import_external_image(device: &wgpu::Device, image: &ExternalImage) -> PageTexture {
    import_external_handle(
        device,
        &image.native_handle,
        image.width,
        image.height,
        image.format,
    )
}

fn import_external_handle(
    device: &wgpu::Device,
    handle: &crate::scene::ExternalImageHandle,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
) -> PageTexture {
    #[cfg(target_os = "android")]
    {
        unsafe {
            android_hardware_buffer::import(device, handle.hardware_buffer(), width, height, format)
        }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe { import_iosurface(device, handle.surface().as_ptr(), width, height, format) }
    }
    #[cfg(target_os = "linux")]
    {
        unsafe {
            import_dma_buf_with_usage(
                device,
                handle.descriptor(),
                handle.dma_buf_layout(),
                width,
                height,
                format,
                VulkanTextureUsage {
                    api: wgpu::TextureUsages::TEXTURE_BINDING,
                    hal: wgpu::TextureUses::RESOURCE,
                },
            )
        }
    }
    #[cfg(target_os = "windows")]
    {
        unsafe {
            import_d3d12_shared_texture_with_usage(
                device,
                handle.shared_handle(),
                width,
                height,
                format,
                wgpu::TextureUsages::TEXTURE_BINDING,
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE,
            )
        }
    }
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_lines)]
pub(crate) unsafe fn import_macos_iosurface(
    device: &wgpu::Device,
    surface: &objc2_io_surface::IOSurfaceRef,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
    usage: wgpu::TextureUsages,
    label: &'static str,
) -> Result<wgpu::Texture, RenderRuntimeError> {
    use objc2::rc::Retained;
    use objc2_metal::{
        MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor, MTLTextureType,
        MTLTextureUsage,
    };
    use wgpu_hal::api::Metal;

    let max_dim = device.limits().max_texture_dimension_2d;
    if width.get() > max_dim || height.get() > max_dim {
        return Err(RenderRuntimeError::ExternalImage(format!(
            "IOSurface dimensions {}x{} exceed GPU max_texture_dimension_2d ({max_dim})",
            width.get(),
            height.get(),
        )));
    }
    let actual_width = surface.width();
    let actual_height = surface.height();
    if actual_width != width.get() as usize || actual_height != height.get() as usize {
        return Err(RenderRuntimeError::ExternalImage(format!(
            "IOSurface dimensions {actual_width}x{actual_height} did not match requested {}x{}",
            width.get(),
            height.get(),
        )));
    }
    let actual_pixel_format = surface.pixel_format();
    let format_matches = match format {
        PixelFormat::Rgba8 | PixelFormat::Rgba8Unpremultiplied => {
            actual_pixel_format == u32::from_be_bytes(*b"RGBA")
        }
        PixelFormat::Bgrx8 | PixelFormat::Bgra8 => {
            actual_pixel_format == u32::from_be_bytes(*b"BGRA")
        }
        PixelFormat::Rgb10 | PixelFormat::Rgb10A8 => matches!(
            &actual_pixel_format.to_be_bytes(),
            b"l10r" | b"w30r" | b"R10k" | b"b3a8"
        ),
        PixelFormat::Rgba16F => actual_pixel_format == u32::from_be_bytes(*b"RGhA"),
    };
    if !format_matches {
        return Err(RenderRuntimeError::ExternalImage(format!(
            "IOSurface pixel format 0x{actual_pixel_format:08x} did not match requested {format:?}"
        )));
    }

    let wgpu_format = format.wgpu_format();
    let metal_format = match format {
        PixelFormat::Rgba8 | PixelFormat::Rgba8Unpremultiplied => MTLPixelFormat::RGBA8Unorm,
        PixelFormat::Bgrx8 | PixelFormat::Bgra8 => MTLPixelFormat::BGRA8Unorm,
        PixelFormat::Rgb10 | PixelFormat::Rgb10A8 => MTLPixelFormat::RGB10A2Unorm,
        PixelFormat::Rgba16F => MTLPixelFormat::RGBA16Float,
    };
    let mut metal_usage = MTLTextureUsage::ShaderRead;
    if usage.contains(wgpu::TextureUsages::STORAGE_BINDING) {
        metal_usage |= MTLTextureUsage::ShaderWrite;
    }
    if usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        metal_usage |= MTLTextureUsage::RenderTarget;
    }
    let descriptor = wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.get(),
            height: height.get(),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let metal_descriptor = MTLTextureDescriptor::new();
    unsafe {
        metal_descriptor.setWidth(width.get() as usize);
        metal_descriptor.setHeight(height.get() as usize);
        metal_descriptor.setArrayLength(1);
        metal_descriptor.setMipmapLevelCount(1);
        metal_descriptor.setSampleCount(1);
        metal_descriptor.setTextureType(MTLTextureType::Type2D);
        metal_descriptor.setPixelFormat(metal_format);
        metal_descriptor.setUsage(metal_usage);
        metal_descriptor.setStorageMode(MTLStorageMode::Shared);
    }

    let texture = {
        let hal_device = unsafe { device.as_hal::<Metal>() }.ok_or_else(|| {
            RenderRuntimeError::ExternalImage(
                "Monel IOSurface import requires the wgpu Metal backend".to_owned(),
            )
        })?;
        let raw = hal_device
            .raw_device()
            .newTextureWithDescriptor_iosurface_plane(&metal_descriptor, surface, 0)
            .ok_or_else(|| {
                RenderRuntimeError::ExternalImage(
                    "Metal rejected the Monel IOSurface texture import".to_owned(),
                )
            })?;
        unsafe {
            <Metal as wgpu_hal::Api>::Device::texture_from_raw(
                Retained::cast_unchecked(raw),
                descriptor.format,
                MTLTextureType::Type2D,
                1,
                1,
                wgpu_hal::CopyExtent {
                    width: width.get(),
                    height: height.get(),
                    depth: 1,
                },
                None,
            )
        }
    };
    let texture = unsafe {
        device.create_texture_from_hal::<Metal>(
            texture,
            &descriptor,
            wgpu::TextureUses::RESOURCE,
            true,
        )
    };
    Ok(texture)
}

#[cfg(target_os = "macos")]
unsafe fn import_iosurface(
    device: &wgpu::Device,
    surface: *mut objc2_io_surface::IOSurfaceRef,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
) -> PageTexture {
    let surface = std::ptr::NonNull::new(surface)
        .expect("WebCore supplied a null IOSurface to the Monel renderer");
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT
        | wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::COPY_DST;
    if !matches!(format, PixelFormat::Rgb10 | PixelFormat::Rgb10A8) {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    let texture = unsafe {
        import_macos_iosurface(
            device,
            surface.as_ref(),
            width,
            height,
            format,
            usage,
            "Monel Cherenkov IOSurface",
        )
    }
    .expect("Metal rejected the Monel IOSurface render target");
    PageTexture::from_imported(texture, RenderSize { width, height })
}

#[cfg(target_os = "windows")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) unsafe fn import_windows_dxgi(
    device: &wgpu::Device,
    handle: std::os::windows::io::BorrowedHandle<'_>,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
    usage: wgpu::TextureUsages,
    required_flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    label: &'static str,
) -> Result<wgpu::Texture, RenderRuntimeError> {
    use std::os::windows::io::AsRawHandle;
    use wgpu_hal::api::Dx12;
    use windows::Win32::{
        Foundation::HANDLE,
        Graphics::{
            Direct3D12::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, ID3D12Resource},
            Dxgi::Common::{
                DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
            },
        },
    };

    let max_dim = device.limits().max_texture_dimension_2d;
    if width.get() > max_dim || height.get() > max_dim {
        return Err(RenderRuntimeError::ExternalImage(format!(
            "D3D12 shared texture dimensions {}x{} exceed GPU max_texture_dimension_2d ({max_dim})",
            width.get(),
            height.get(),
        )));
    }
    let wgpu_format = format.wgpu_format();
    let native_format = match format {
        PixelFormat::Rgba8 | PixelFormat::Rgba8Unpremultiplied => DXGI_FORMAT_R8G8B8A8_UNORM,
        PixelFormat::Bgrx8 | PixelFormat::Bgra8 => DXGI_FORMAT_B8G8R8A8_UNORM,
        PixelFormat::Rgb10 | PixelFormat::Rgb10A8 => DXGI_FORMAT_R10G10B10A2_UNORM,
        PixelFormat::Rgba16F => DXGI_FORMAT_R16G16B16A16_FLOAT,
    };
    let descriptor = wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.get(),
            height: height.get(),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let texture = {
        let hal_device = unsafe { device.as_hal::<Dx12>() }.ok_or_else(|| {
            RenderRuntimeError::ExternalImage(
                "Monel D3D12 shared texture import requires the wgpu D3D12 backend".to_owned(),
            )
        })?;
        let mut resource = None;
        unsafe {
            hal_device
                .raw_device()
                .OpenSharedHandle::<ID3D12Resource>(
                    HANDLE(handle.as_raw_handle()),
                    &raw mut resource,
                )
                .map_err(|err| {
                    RenderRuntimeError::ExternalImage(format!(
                        "D3D12 OpenSharedHandle failed: {err}"
                    ))
                })?;
        }
        let resource = resource.ok_or_else(|| {
            RenderRuntimeError::ExternalImage(
                "D3D12 returned a null shared texture resource".to_owned(),
            )
        })?;
        let native_descriptor = unsafe { resource.GetDesc() };
        if native_descriptor.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || native_descriptor.Width != u64::from(width.get())
            || native_descriptor.Height != height.get()
            || native_descriptor.DepthOrArraySize != 1
            || native_descriptor.Format != native_format
            || native_descriptor.MipLevels != 1
            || native_descriptor.SampleDesc.Count != 1
            || !native_descriptor.Flags.contains(required_flags)
        {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "D3D12 shared resource metadata ({:?}, {}x{}x{}, {:?}, mips={}, samples={}) did not match requested {}x{} {format:?}",
                native_descriptor.Dimension,
                native_descriptor.Width,
                native_descriptor.Height,
                native_descriptor.DepthOrArraySize,
                native_descriptor.Format,
                native_descriptor.MipLevels,
                native_descriptor.SampleDesc.Count,
                width.get(),
                height.get(),
            )));
        }
        unsafe {
            wgpu_hal::dx12::Device::texture_from_raw(
                resource,
                wgpu_format,
                wgpu::TextureDimension::D2,
                descriptor.size,
                descriptor.mip_level_count,
                descriptor.sample_count,
                None,
            )
        }
    };
    let texture = unsafe {
        device.create_texture_from_hal::<Dx12>(
            texture,
            &descriptor,
            wgpu::TextureUses::RESOURCE,
            true,
        )
    };
    Ok(texture)
}

#[cfg(target_os = "windows")]
unsafe fn import_d3d12_shared_texture_with_usage(
    device: &wgpu::Device,
    handle: std::os::windows::io::BorrowedHandle<'_>,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
    usage: wgpu::TextureUsages,
    required_flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
) -> PageTexture {
    let texture = unsafe {
        import_windows_dxgi(
            device,
            handle,
            width,
            height,
            format,
            usage,
            required_flags,
            "Monel Cherenkov D3D12 shared texture",
        )
    }
    .expect("D3D12 rejected the Monel shared texture handle");
    PageTexture::from_imported(texture, RenderSize { width, height })
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn import_linux_dma_buf_texture(
    device: &wgpu::Device,
    dma_buf: std::os::fd::BorrowedFd<'_>,
    modifier: u64,
    stride: u64,
    offset: u64,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
    api_usage: wgpu::TextureUsages,
    hal_usage: wgpu::TextureUses,
    label: &'static str,
) -> Result<wgpu::Texture, RenderRuntimeError> {
    use wgpu_hal::api::Vulkan;

    let max_dim = device.limits().max_texture_dimension_2d;
    if width.get() > max_dim || height.get() > max_dim {
        return Err(RenderRuntimeError::ExternalImage(format!(
            "DMA-BUF dimensions {}x{} exceed GPU max_texture_dimension_2d ({max_dim})",
            width.get(),
            height.get(),
        )));
    }
    let min_stride = u64::from(width.get())
        .checked_mul(format.bytes_per_pixel())
        .ok_or_else(|| {
            RenderRuntimeError::ExternalImage("DMA-BUF row stride overflowed u64".to_owned())
        })?;
    if stride < min_stride {
        return Err(RenderRuntimeError::ExternalImage(format!(
            "DMA-BUF stride {stride} is smaller than minimum row size {min_stride}"
        )));
    }

    let wgpu_format = format.wgpu_format();
    let descriptor = wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.get(),
            height: height.get(),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage: api_usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let texture = {
        let hal_device = unsafe { device.as_hal::<Vulkan>() }.ok_or_else(|| {
            RenderRuntimeError::ExternalImage(
                "Monel DMA-BUF import requires the wgpu Vulkan backend".to_owned(),
            )
        })?;
        let owned_descriptor = dma_buf.try_clone_to_owned().map_err(|err| {
            RenderRuntimeError::ExternalImage(format!(
                "Monel failed to duplicate DMA-BUF descriptor for Vulkan import: {err}"
            ))
        })?;
        let hal_descriptor = wgpu_hal::TextureDescriptor {
            label: descriptor.label,
            size: descriptor.size,
            mip_level_count: descriptor.mip_level_count,
            sample_count: descriptor.sample_count,
            dimension: descriptor.dimension,
            format: descriptor.format,
            usage: hal_usage,
            memory_flags: wgpu_hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
            texture_binding_view_dimension: None,
        };
        unsafe {
            hal_device.texture_from_dmabuf_fd(
                owned_descriptor,
                &hal_descriptor,
                modifier,
                stride,
                offset,
            )
        }
        .map_err(|err| {
            RenderRuntimeError::ExternalImage(format!(
                "Vulkan rejected the Monel DMA-BUF image: {err:?}"
            ))
        })?
    };
    let texture = unsafe {
        device.create_texture_from_hal::<Vulkan>(
            texture,
            &descriptor,
            wgpu::TextureUses::RESOURCE,
            true,
        )
    };
    Ok(texture)
}

#[cfg(target_os = "linux")]
unsafe fn import_dma_buf_with_usage(
    device: &wgpu::Device,
    dma_buf: std::os::fd::BorrowedFd<'_>,
    layout: crate::scene::DmaBufLayout,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
    usage: VulkanTextureUsage,
) -> PageTexture {
    let texture = unsafe {
        import_linux_dma_buf_texture(
            device,
            dma_buf,
            layout.modifier(),
            layout.stride(),
            layout.offset(),
            width,
            height,
            format,
            usage.api,
            usage.hal,
            "Monel Cherenkov DMA-BUF",
        )
    }
    .expect("Vulkan rejected the Monel DMA-BUF image");
    PageTexture::from_imported(texture, RenderSize { width, height })
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_lines)]
fn allocate_linux_dma_buf(
    device: &wgpu::Device,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
) -> Result<AllocatedDmaBuf, RenderRuntimeError> {
    use std::os::fd::FromRawFd;

    use ash::vk;
    use wgpu_hal::api::Vulkan;

    const DRM_FORMAT_MOD_LINEAR: u64 = 0;

    let max_dim = device.limits().max_texture_dimension_2d;
    if width.get() > max_dim || height.get() > max_dim {
        return Err(RenderRuntimeError::ExternalImage(format!(
            "external image dimensions {}x{} exceed GPU max_texture_dimension_2d ({max_dim})",
            width.get(),
            height.get(),
        )));
    }

    let vk_format = match format {
        PixelFormat::Rgba8 | PixelFormat::Rgba8Unpremultiplied => vk::Format::R8G8B8A8_UNORM,
        PixelFormat::Bgra8 | PixelFormat::Bgrx8 => vk::Format::B8G8R8A8_UNORM,
        PixelFormat::Rgb10 | PixelFormat::Rgb10A8 => vk::Format::A2B10G10R10_UNORM_PACK32,
        PixelFormat::Rgba16F => vk::Format::R16G16B16A16_SFLOAT,
    };

    let hal_device = unsafe { device.as_hal::<Vulkan>() }.ok_or_else(|| {
        RenderRuntimeError::ExternalImage(
            "Linux DMA-BUF allocation requires the wgpu Vulkan backend".to_owned(),
        )
    })?;
    let enabled = hal_device.enabled_device_extensions();
    if !enabled.contains(&ash::khr::external_memory_fd::NAME)
        || !enabled.contains(&ash::ext::external_memory_dma_buf::NAME)
    {
        return Err(RenderRuntimeError::ExternalImage(
            "Vulkan device lacks VK_KHR_external_memory_fd or VK_EXT_external_memory_dma_buf"
                .to_owned(),
        ));
    }
    let has_modifier_ext = enabled.contains(&ash::ext::image_drm_format_modifier::NAME);
    let raw_device = hal_device.raw_device();
    let raw_instance = hal_device.shared_instance().raw_instance();
    let physical = hal_device.raw_physical_device();

    let mut external = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let modifiers = [DRM_FORMAT_MOD_LINEAR];
    let mut modifier_list =
        vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&modifiers);
    let mut image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk_format)
        .extent(vk::Extent3D {
            width: width.get(),
            height: height.get(),
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(if has_modifier_ext {
            vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT
        } else {
            vk::ImageTiling::LINEAR
        })
        .usage(
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut external);
    if has_modifier_ext {
        image_info = image_info.push_next(&mut modifier_list);
    }

    let image = unsafe { raw_device.create_image(&image_info, None) }.map_err(|err| {
        RenderRuntimeError::ExternalImage(format!("vkCreateImage for DMA-BUF failed: {err}"))
    })?;
    let requirements = unsafe { raw_device.get_image_memory_requirements(image) };
    let mem_props = unsafe { raw_instance.get_physical_device_memory_properties(physical) };
    let memory_type_index = (0..mem_props.memory_type_count)
        .find(|index| {
            (requirements.memory_type_bits & (1 << index)) != 0
                && mem_props.memory_types[*index as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .or_else(|| {
            (0..mem_props.memory_type_count)
                .find(|index| (requirements.memory_type_bits & (1 << index)) != 0)
        })
        .ok_or_else(|| {
            unsafe { raw_device.destroy_image(image, None) };
            RenderRuntimeError::ExternalImage(
                "no compatible Vulkan memory type for exportable DMA-BUF image".to_owned(),
            )
        })?;

    let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(memory_type_index)
        .push_next(&mut export_alloc)
        .push_next(&mut dedicated);
    let memory = unsafe { raw_device.allocate_memory(&alloc_info, None) }.map_err(|err| {
        unsafe { raw_device.destroy_image(image, None) };
        RenderRuntimeError::ExternalImage(format!("vkAllocateMemory for DMA-BUF failed: {err}"))
    })?;
    if let Err(err) = unsafe { raw_device.bind_image_memory(image, memory, 0) } {
        unsafe {
            raw_device.free_memory(memory, None);
            raw_device.destroy_image(image, None);
        }
        return Err(RenderRuntimeError::ExternalImage(format!(
            "vkBindImageMemory for DMA-BUF failed: {err}"
        )));
    }

    let aspect = if has_modifier_ext {
        vk::ImageAspectFlags::MEMORY_PLANE_0_EXT
    } else {
        vk::ImageAspectFlags::COLOR
    };
    let layout = unsafe {
        raw_device.get_image_subresource_layout(
            image,
            vk::ImageSubresource::default()
                .aspect_mask(aspect)
                .mip_level(0)
                .array_layer(0),
        )
    };
    let ext_fd = ash::khr::external_memory_fd::Device::new(raw_instance, raw_device);
    let fd_info = vk::MemoryGetFdInfoKHR::default()
        .memory(memory)
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let raw_fd = unsafe { ext_fd.get_memory_fd(&fd_info) };
    unsafe {
        raw_device.destroy_image(image, None);
        raw_device.free_memory(memory, None);
    }
    let raw_fd = raw_fd.map_err(|err| {
        RenderRuntimeError::ExternalImage(format!("vkGetMemoryFdKHR for DMA-BUF failed: {err}"))
    })?;
    let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(raw_fd) };
    Ok(AllocatedDmaBuf {
        fd,
        width,
        height,
        format,
        modifier: DRM_FORMAT_MOD_LINEAR,
        stride: layout.row_pitch,
        offset: layout.offset,
    })
}

#[cfg(target_os = "android")]
pub(crate) unsafe fn import_android_hardware_buffer(
    device: &wgpu::Device,
    buffer: &ndk::hardware_buffer::HardwareBuffer,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
    usage: wgpu::TextureUsages,
    label: &'static str,
) -> Result<wgpu::Texture, RenderRuntimeError> {
    unsafe {
        android_hardware_buffer::import_texture(device, buffer, width, height, format, usage, label)
    }
}

#[cfg(target_os = "android")]
mod android_hardware_buffer {
    use std::num::NonZeroU32;

    use ash::vk;
    use ndk::{
        hardware_buffer::{HardwareBuffer, HardwareBufferUsage},
        hardware_buffer_format::HardwareBufferFormat,
    };
    use wgpu_hal::api::Vulkan;

    use super::RenderRuntimeError;
    use crate::{
        renderer::{PageTexture, RenderSize},
        scene::PixelFormat,
    };

    struct BufferProperties {
        allocation_size: u64,
        memory_type_bits: u32,
        format: vk::Format,
    }

    #[derive(Clone, Copy)]
    struct ImportUsage {
        native: HardwareBufferUsage,
        api: wgpu::TextureUsages,
        hal: wgpu::TextureUses,
        vk_usage: vk::ImageUsageFlags,
    }

    fn map_usage(usage: wgpu::TextureUsages) -> ImportUsage {
        let mut native = HardwareBufferUsage::GPU_SAMPLED_IMAGE;
        let mut hal = wgpu::TextureUses::RESOURCE;
        let mut vk_usage = vk::ImageUsageFlags::SAMPLED;
        if usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
            native |= HardwareBufferUsage::GPU_FRAMEBUFFER;
            hal |= wgpu::TextureUses::COLOR_TARGET;
            vk_usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if usage.contains(wgpu::TextureUsages::COPY_SRC) {
            hal |= wgpu::TextureUses::COPY_SRC;
            vk_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        if usage.contains(wgpu::TextureUsages::COPY_DST) {
            hal |= wgpu::TextureUses::COPY_DST;
            vk_usage |= vk::ImageUsageFlags::TRANSFER_DST;
        }
        ImportUsage {
            native,
            api: usage | wgpu::TextureUsages::TEXTURE_BINDING,
            hal,
            vk_usage,
        }
    }

    pub(super) unsafe fn import_texture(
        device: &wgpu::Device,
        buffer: &HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: PixelFormat,
        usage: wgpu::TextureUsages,
        label: &'static str,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        let max_dim = device.limits().max_texture_dimension_2d;
        if width.get() > max_dim || height.get() > max_dim {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "AHardwareBuffer dimensions {}x{} exceed GPU max_texture_dimension_2d ({max_dim})",
                width.get(),
                height.get(),
            )));
        }
        let mapped = map_usage(usage);
        validate_description(buffer, width, height, format, mapped.native)?;
        let descriptor = texture_descriptor(label, width, height, format.wgpu_format(), mapped.api);
        let hal_texture = {
            let hal_device = unsafe { device.as_hal::<Vulkan>() }.ok_or_else(|| {
                RenderRuntimeError::ExternalImage(
                    "Monel AHardwareBuffer import requires the wgpu Vulkan backend".to_owned(),
                )
            })?;
            validate_extension(&hal_device)?;
            let properties = unsafe { query_properties(&hal_device, buffer, format)? };
            let image = unsafe {
                create_external_image(&hal_device, &descriptor, properties.format, mapped.vk_usage)?
            };
            let memory = match unsafe { import_memory(&hal_device, buffer, image, &properties) } {
                Ok(memory) => memory,
                Err(err) => {
                    unsafe { hal_device.raw_device().destroy_image(image, None) };
                    return Err(err);
                }
            };
            unsafe { wrap_texture(&hal_device, image, memory, &descriptor, mapped.hal) }
        };
        let texture = unsafe {
            device.create_texture_from_hal::<Vulkan>(
                hal_texture,
                &descriptor,
                wgpu::TextureUses::RESOURCE,
                true,
            )
        };
        Ok(texture)
    }

    pub(super) unsafe fn import(
        device: &wgpu::Device,
        buffer: &HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: PixelFormat,
    ) -> PageTexture {
        let texture = unsafe {
            import_texture(
                device,
                buffer,
                width,
                height,
                format,
                wgpu::TextureUsages::TEXTURE_BINDING,
                "Monel Cherenkov Android hardware buffer",
            )
        }
        .expect("Vulkan rejected the Monel AHardwareBuffer image");
        PageTexture::from_imported(texture, RenderSize { width, height })
    }

    pub(super) unsafe fn import_render_target(
        device: &wgpu::Device,
        buffer: &HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: PixelFormat,
    ) -> PageTexture {
        let texture = unsafe {
            import_texture(
                device,
                buffer,
                width,
                height,
                format,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                "Monel Cherenkov Android hardware buffer",
            )
        }
        .expect("Vulkan rejected the Monel AHardwareBuffer render target");
        PageTexture::from_imported(texture, RenderSize { width, height })
    }

    fn validate_description(
        buffer: &HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: PixelFormat,
        required_usage: HardwareBufferUsage,
    ) -> Result<(), RenderRuntimeError> {
        let expected_ahb = match format {
            PixelFormat::Rgba8 | PixelFormat::Rgba8Unpremultiplied => {
                HardwareBufferFormat::R8G8B8A8_UNORM
            }
            PixelFormat::Rgb10 | PixelFormat::Rgb10A8 => HardwareBufferFormat::R10G10B10A2_UNORM,
            PixelFormat::Rgba16F => HardwareBufferFormat::R16G16B16A16_FLOAT,
            PixelFormat::Bgrx8 | PixelFormat::Bgra8 => {
                return Err(RenderRuntimeError::ExternalImage(
                    "Monel Android external images do not support BGRA AHardwareBuffer storage"
                        .to_owned(),
                ));
            }
        };
        let description = buffer.describe();
        if description.width != width.get()
            || description.height != height.get()
            || description.layers != 1
            || description.format != expected_ahb
            || !description.usage.contains(required_usage)
        {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "AHardwareBuffer metadata ({}x{} layers={} format={:?} usage={:?}) did not match requested {}x{} {format:?}",
                description.width,
                description.height,
                description.layers,
                description.format,
                description.usage,
                width.get(),
                height.get(),
            )));
        }
        Ok(())
    }

    fn texture_descriptor(
        label: &'static str,
        width: NonZeroU32,
        height: NonZeroU32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::TextureDescriptor<'static> {
        wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.get(),
                height: height.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        }
    }

    fn validate_extension(device: &wgpu_hal::vulkan::Device) -> Result<(), RenderRuntimeError> {
        if !device
            .enabled_device_extensions()
            .contains(&ash::android::external_memory_android_hardware_buffer::NAME)
        {
            return Err(RenderRuntimeError::ExternalImage(
                "Monel Vulkan device lacks VK_ANDROID_external_memory_android_hardware_buffer"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    unsafe fn query_properties(
        device: &wgpu_hal::vulkan::Device,
        buffer: &HardwareBuffer,
        expected_format: PixelFormat,
    ) -> Result<BufferProperties, RenderRuntimeError> {
        let external_memory = ash::android::external_memory_android_hardware_buffer::Device::new(
            device.shared_instance().raw_instance(),
            device.raw_device(),
        );
        let (allocation_size, memory_type_bits, format) = {
            let mut format_properties = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
            let mut properties = vk::AndroidHardwareBufferPropertiesANDROID::default()
                .push_next(&mut format_properties);
            unsafe {
                external_memory
                    .get_android_hardware_buffer_properties(buffer.as_ptr().cast(), &mut properties)
            }
            .map_err(|err| {
                RenderRuntimeError::ExternalImage(format!(
                    "Vulkan rejected the Monel AHardwareBuffer properties query: {err}"
                ))
            })?;
            (
                properties.allocation_size,
                properties.memory_type_bits,
                format_properties.format,
            )
        };
        let expected_vk = match expected_format {
            PixelFormat::Rgba8 | PixelFormat::Rgba8Unpremultiplied => vk::Format::R8G8B8A8_UNORM,
            PixelFormat::Rgb10 | PixelFormat::Rgb10A8 => vk::Format::A2B10G10R10_UNORM_PACK32,
            PixelFormat::Rgba16F => vk::Format::R16G16B16A16_SFLOAT,
            PixelFormat::Bgrx8 | PixelFormat::Bgra8 => {
                return Err(RenderRuntimeError::ExternalImage(
                    "Monel Android external images do not support BGRA AHardwareBuffer storage"
                        .to_owned(),
                ));
            }
        };
        if format != expected_vk {
            return Err(RenderRuntimeError::ExternalImage(format!(
                "Vulkan reported AHardwareBuffer format {format:?}, expected {expected_vk:?}"
            )));
        }
        Ok(BufferProperties {
            allocation_size,
            memory_type_bits,
            format,
        })
    }

    unsafe fn create_external_image(
        device: &wgpu_hal::vulkan::Device,
        descriptor: &wgpu::TextureDescriptor<'_>,
        format: vk::Format,
        vk_usage: vk::ImageUsageFlags,
    ) -> Result<vk::Image, RenderRuntimeError> {
        let mut external = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: descriptor.size.width,
                height: descriptor.size.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external);
        unsafe { device.raw_device().create_image(&info, None) }.map_err(|err| {
            RenderRuntimeError::ExternalImage(format!(
                "Vulkan failed to create the Monel AHardwareBuffer image: {err}"
            ))
        })
    }

    unsafe fn import_memory(
        device: &wgpu_hal::vulkan::Device,
        buffer: &HardwareBuffer,
        image: vk::Image,
        properties: &BufferProperties,
    ) -> Result<vk::DeviceMemory, RenderRuntimeError> {
        let requirements = unsafe { device.raw_device().get_image_memory_requirements(image) };
        let compatible_types = requirements.memory_type_bits & properties.memory_type_bits;
        let memory_type_index = unsafe { memory_type_index(device, compatible_types)? };
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut import =
            vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(buffer.as_ptr().cast());
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(properties.allocation_size)
            .memory_type_index(memory_type_index)
            .push_next(&mut import)
            .push_next(&mut dedicated);
        let memory =
            unsafe { device.raw_device().allocate_memory(&info, None) }.map_err(|err| {
                RenderRuntimeError::ExternalImage(format!(
                    "Vulkan failed to import the Monel AHardwareBuffer memory: {err}"
                ))
            })?;
        if let Err(err) = unsafe { device.raw_device().bind_image_memory(image, memory, 0) } {
            unsafe { device.raw_device().free_memory(memory, None) };
            return Err(RenderRuntimeError::ExternalImage(format!(
                "Vulkan failed to bind the Monel AHardwareBuffer image: {err}"
            )));
        }
        Ok(memory)
    }

    unsafe fn memory_type_index(
        device: &wgpu_hal::vulkan::Device,
        compatible_types: u32,
    ) -> Result<u32, RenderRuntimeError> {
        let properties = unsafe {
            device
                .shared_instance()
                .raw_instance()
                .get_physical_device_memory_properties(device.raw_physical_device())
        };
        (0..properties.memory_type_count)
            .find(|index| {
                compatible_types & (1 << index) != 0
                    && properties.memory_types[*index as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or_else(|| {
                RenderRuntimeError::ExternalImage(
                    "Monel AHardwareBuffer has no device-local Vulkan memory type".to_owned(),
                )
            })
    }

    unsafe fn wrap_texture(
        device: &wgpu_hal::vulkan::Device,
        image: vk::Image,
        memory: vk::DeviceMemory,
        descriptor: &wgpu::TextureDescriptor<'_>,
        usage: wgpu::TextureUses,
    ) -> wgpu_hal::vulkan::Texture {
        let hal_descriptor = wgpu_hal::TextureDescriptor {
            label: descriptor.label,
            size: descriptor.size,
            mip_level_count: descriptor.mip_level_count,
            sample_count: descriptor.sample_count,
            dimension: descriptor.dimension,
            format: descriptor.format,
            usage,
            memory_flags: wgpu_hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
            texture_binding_view_dimension: None,
        };
        unsafe {
            device.texture_from_raw(
                image,
                &hal_descriptor,
                None,
                wgpu_hal::vulkan::TextureMemory::Dedicated(memory),
            )
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImageFilterParameters {
    source_rect: [f32; 4],
    destination_rect: [f32; 4],
}

struct ImageFilterKernel {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
}

impl ImageFilterKernel {
    const WORKGROUP_SIZE: u32 = 8;

    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel FEImage"),
            entries: &[
                texture_binding(0, true),
                storage_texture_binding(1),
                buffer_binding(2, wgpu::BufferBindingType::Uniform),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel FEImage pipeline"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel FEImage shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/filter_image.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Monel FEImage pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("apply"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Monel FEImage sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        Self {
            bind_group_layout,
            pipeline,
            sampler,
        }
    }

    fn apply(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        size: RenderSize,
        source_rect: Rect,
        destination_rect: Rect,
    ) -> wgpu::Texture {
        let rect = |rect: Rect, label: &str| {
            [
                rect.x0.to_f32().expect(label),
                rect.y0.to_f32().expect(label),
                rect.width().to_f32().expect(label),
                rect.height().to_f32().expect(label),
            ]
        };
        let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Monel FEImage parameters"),
            contents: bytemuck::bytes_of(&ImageFilterParameters {
                source_rect: rect(source_rect, "FEImage source rectangle exceeds f32"),
                destination_rect: rect(
                    destination_rect,
                    "FEImage destination rectangle exceeds f32",
                ),
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let destination = rgba_storage_texture(device, size, "Monel FEImage result");
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel FEImage bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: parameters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel FEImage encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Monel FEImage pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                size.width.get().div_ceil(Self::WORKGROUP_SIZE),
                size.height.get().div_ceil(Self::WORKGROUP_SIZE),
                1,
            );
        }
        queue.submit([encoder.finish()]);
        destination
    }
}

struct LightingSpec {
    specular: bool,
    light_type: u8,
    lighting_color: Rgba8,
    surface_scale: f32,
    constant: f32,
    specular_exponent: f32,
    light_position: [f32; 3],
    light_direction: [f32; 3],
    light_specular_exponent: f32,
    limiting_cone_angle: f32,
    bounds: Rect,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightingParameters {
    header: [u32; 4],
    lighting_color: [f32; 4],
    coefficients: [f32; 4],
    light_position: [f32; 4],
    light_direction: [f32; 4],
    bounds: [f32; 4],
}

struct LightingKernel {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl LightingKernel {
    const WORKGROUP_SIZE: u32 = 8;

    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel SVG lighting"),
            entries: &[
                texture_binding(0, false),
                storage_texture_binding(1),
                buffer_binding(2, wgpu::BufferBindingType::Uniform),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel SVG lighting pipeline"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel SVG lighting shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lighting.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Monel SVG lighting pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("apply"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            bind_group_layout,
            pipeline,
        }
    }

    fn apply(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &wgpu::Texture,
        size: RenderSize,
        spec: &LightingSpec,
    ) -> wgpu::Texture {
        let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Monel SVG lighting parameters"),
            contents: bytemuck::bytes_of(&LightingParameters {
                header: [u32::from(spec.specular), u32::from(spec.light_type), 0, 0],
                lighting_color: [
                    f32::from(spec.lighting_color.red) / 255.0,
                    f32::from(spec.lighting_color.green) / 255.0,
                    f32::from(spec.lighting_color.blue) / 255.0,
                    f32::from(spec.lighting_color.alpha) / 255.0,
                ],
                coefficients: [
                    spec.surface_scale,
                    spec.constant,
                    spec.specular_exponent,
                    spec.light_specular_exponent,
                ],
                light_position: [
                    spec.light_position[0],
                    spec.light_position[1],
                    spec.light_position[2],
                    0.0,
                ],
                light_direction: [
                    spec.light_direction[0],
                    spec.light_direction[1],
                    spec.light_direction[2],
                    spec.limiting_cone_angle,
                ],
                bounds: [
                    spec.bounds.x0.to_f32().expect("lighting bound exceeds f32"),
                    spec.bounds.y0.to_f32().expect("lighting bound exceeds f32"),
                    spec.bounds.x1.to_f32().expect("lighting bound exceeds f32"),
                    spec.bounds.y1.to_f32().expect("lighting bound exceeds f32"),
                ],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let destination = rgba_storage_texture(device, size, "Monel SVG lighting result");
        let source_view = input.create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel SVG lighting bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: parameters.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel SVG lighting encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Monel SVG lighting pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                size.width.get().div_ceil(Self::WORKGROUP_SIZE),
                size.height.get().div_ceil(Self::WORKGROUP_SIZE),
                1,
            );
        }
        queue.submit([encoder.finish()]);
        destination
    }
}

struct TurbulenceSpec {
    turbulence_type: u8,
    base_frequency: [f32; 2],
    num_octaves: u32,
    seed: f32,
    stitch_tiles: bool,
    tile_size: [f32; 2],
    filter_scale: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TurbulenceParameters {
    header: [u32; 4],
    base_frequency: [f32; 2],
    filter_scale: [f32; 2],
    stitch: [i32; 4],
}

struct TurbulenceTableBuffers {
    lattice_selector: wgpu::Buffer,
    gradients: wgpu::Buffer,
}

struct TurbulenceKernel {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    tables: LruCache<i64, TurbulenceTableBuffers>,
}

impl TurbulenceKernel {
    const WORKGROUP_SIZE: u32 = 8;
    const TABLE_CACHE_CAPACITY: usize = 64;
    const RANDOM_MAXIMUM: i64 = 2_147_483_647;
    const BLOCK_SIZE: usize = 256;
    const LATTICE_SIZE: usize = 2 * Self::BLOCK_SIZE + 2;

    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel turbulence filter"),
            entries: &[
                storage_texture_binding(0),
                buffer_binding(1, wgpu::BufferBindingType::Uniform),
                buffer_binding(2, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_binding(3, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel turbulence pipeline"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel turbulence shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/turbulence.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Monel turbulence pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("apply"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            bind_group_layout,
            pipeline,
            tables: LruCache::new(
                NonZeroUsize::new(Self::TABLE_CACHE_CAPACITY)
                    .expect("turbulence table cache capacity must be nonzero"),
            ),
        }
    }

    fn normalized_seed(seed: f32) -> i64 {
        let mut seed = seed
            .to_i64()
            .expect("finite WebCore turbulence seed exceeds i64");
        if seed <= 0 {
            seed = -(seed % (Self::RANDOM_MAXIMUM - 1)) + 1;
        }
        seed.min(Self::RANDOM_MAXIMUM - 1)
    }

    fn random(seed: &mut i64) -> i64 {
        const AMPLITUDE: i64 = 16_807;
        const QUOTIENT: i64 = 127_773;
        const REMAINDER: i64 = 2_836;
        let mut result = AMPLITUDE * (*seed % QUOTIENT) - REMAINDER * (*seed / QUOTIENT);
        if result <= 0 {
            result += Self::RANDOM_MAXIMUM;
        }
        *seed = result;
        result
    }

    fn create_tables(device: &wgpu::Device, mut seed: i64) -> TurbulenceTableBuffers {
        let mut gradients = Vec::with_capacity(4 * Self::BLOCK_SIZE);
        for _ in 0..4 {
            for _ in 0..Self::BLOCK_SIZE {
                let gradient = loop {
                    let x = ((Self::random(&mut seed) % 512) - 256)
                        .to_f32()
                        .expect("bounded turbulence gradient exceeds f32")
                        / 256.0;
                    let y = ((Self::random(&mut seed) % 512) - 256)
                        .to_f32()
                        .expect("bounded turbulence gradient exceeds f32")
                        / 256.0;
                    if x != 0.0 || y != 0.0 {
                        let normalization = x.hypot(y);
                        break [x / normalization, y / normalization];
                    }
                };
                gradients.push(gradient);
            }
        }

        let mut lattice_selector = [0_u32; Self::LATTICE_SIZE];
        for (index, selector) in lattice_selector[..Self::BLOCK_SIZE].iter_mut().enumerate() {
            *selector = u32::try_from(index).expect("turbulence lattice index exceeds u32");
        }
        for index in (1..Self::BLOCK_SIZE).rev() {
            let random_index = usize::try_from(
                Self::random(&mut seed)
                    % i64::try_from(Self::BLOCK_SIZE).expect("block size exceeds i64"),
            )
            .expect("turbulence random index is negative");
            lattice_selector.swap(index, random_index);
        }
        for index in 0..Self::BLOCK_SIZE + 2 {
            lattice_selector[Self::BLOCK_SIZE + index] = lattice_selector[index];
        }
        TurbulenceTableBuffers {
            lattice_selector: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Monel turbulence lattice selector"),
                contents: bytemuck::cast_slice(&lattice_selector),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            gradients: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Monel turbulence gradients"),
                contents: bytemuck::cast_slice(&gradients),
                usage: wgpu::BufferUsages::STORAGE,
            }),
        }
    }

    fn stitching(spec: &TurbulenceSpec) -> ([f32; 2], [i32; 4]) {
        let mut frequency = spec.base_frequency;
        if !spec.stitch_tiles {
            return (frequency, [0; 4]);
        }
        let tile_size = [spec.tile_size[0].round(), spec.tile_size[1].round()];
        for axis in 0..2 {
            if frequency[axis] == 0.0 {
                continue;
            }
            let low = (tile_size[axis] * frequency[axis]).floor() / tile_size[axis];
            let high = (tile_size[axis] * frequency[axis]).ceil() / tile_size[axis];
            frequency[axis] = if frequency[axis] / low < high / frequency[axis] {
                low
            } else {
                high
            };
        }
        let width = (tile_size[0] * frequency[0])
            .round()
            .to_i32()
            .expect("turbulence stitch width exceeds i32");
        let height = (tile_size[1] * frequency[1])
            .round()
            .to_i32()
            .expect("turbulence stitch height exceeds i32");
        (
            [frequency[0], frequency[1]],
            [width, height, 4096 + width, 4096 + height],
        )
    }

    fn apply(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: RenderSize,
        spec: &TurbulenceSpec,
    ) -> wgpu::Texture {
        let seed = Self::normalized_seed(spec.seed);
        if !self.tables.contains(&seed) {
            self.tables.put(seed, Self::create_tables(device, seed));
        }
        let tables = self
            .tables
            .get(&seed)
            .expect("inserted turbulence tables disappeared");
        let (base_frequency, stitch) = Self::stitching(spec);
        let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Monel turbulence parameters"),
            contents: bytemuck::bytes_of(&TurbulenceParameters {
                header: [
                    u32::from(spec.turbulence_type),
                    spec.num_octaves,
                    u32::from(spec.stitch_tiles),
                    0,
                ],
                base_frequency,
                filter_scale: spec.filter_scale,
                stitch,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let destination = rgba_storage_texture(device, size, "Monel turbulence result");
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel turbulence bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: parameters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tables.lattice_selector.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tables.gradients.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel turbulence encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Monel turbulence pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                size.width.get().div_ceil(Self::WORKGROUP_SIZE),
                size.height.get().div_ceil(Self::WORKGROUP_SIZE),
                1,
            );
        }
        queue.submit([encoder.finish()]);
        destination
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GaussianBlurParameters {
    direction: [i32; 2],
    sigma: f32,
    radius: u32,
    edge_mode: u32,
    _padding: u32,
    origin: [u32; 2],
}

#[derive(Clone, Copy)]
struct GaussianBlurSpec {
    sigma_x: f32,
    sigma_y: f32,
    edge_mode: u8,
}

struct GaussianBlur {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    backdrop_pipeline: wgpu::ComputePipeline,
}

impl GaussianBlur {
    const WORKGROUP_SIZE: u32 = 8;

    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel Gaussian blur"),
            entries: &[
                texture_binding(0, false),
                storage_texture_binding(1),
                buffer_binding(2, wgpu::BufferBindingType::Uniform),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel Gaussian blur"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel Gaussian blur"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gaussian_blur.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Monel Gaussian blur"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("blur"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let backdrop_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Monel retained backdrop blur"),
            layout: None,
            module: &shader,
            entry_point: Some("backdrop"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            bind_group_layout,
            pipeline,
            backdrop_pipeline,
        }
    }

    fn backdrop(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::Texture,
        origin: [u32; 2],
        size: RenderSize,
        sigma: f32,
    ) -> wgpu::Texture {
        let mut input = target.clone();
        for (direction, offset) in [([1, 0], origin), ([0, 1], [0, 0])] {
            let destination = storage_texture(
                device,
                size,
                "Monel backdrop",
                wgpu::TextureFormat::Rgba16Float,
            );
            self.dispatch(
                device,
                queue,
                &input,
                &destination,
                size,
                GaussianBlurParameters {
                    direction,
                    sigma,
                    radius: (sigma * 2.5).ceil().to_u32().expect("finite blur radius"),
                    edge_mode: 1,
                    _padding: 0,
                    origin: offset,
                },
            );
            input = destination;
        }
        input
    }

    fn blur(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        size: RenderSize,
        spec: GaussianBlurSpec,
    ) -> wgpu::Texture {
        let GaussianBlurSpec {
            sigma_x,
            sigma_y,
            edge_mode,
        } = spec;
        assert!(
            sigma_x.is_finite()
                && sigma_y.is_finite()
                && sigma_x >= 0.0
                && sigma_y >= 0.0
                && (sigma_x > 0.0 || sigma_y > 0.0),
            "Cherenkov Gaussian blur requires at least one finite positive sigma"
        );
        assert!(
            edge_mode <= 2,
            "Cherenkov Gaussian blur received an unknown edge mode"
        );
        let horizontal = (sigma_x > 0.0).then(|| {
            let destination = rgba_storage_texture(device, size, "Monel horizontal Gaussian blur");
            self.dispatch(
                device,
                queue,
                source,
                &destination,
                size,
                GaussianBlurParameters {
                    direction: [1, 0],
                    sigma: sigma_x,
                    radius: (sigma_x * 2.5)
                        .ceil()
                        .to_u32()
                        .expect("Cherenkov horizontal Gaussian radius exceeds wgpu limits"),
                    edge_mode: u32::from(edge_mode),
                    _padding: 0,
                    origin: [0; 2],
                },
            );
            destination
        });
        let vertical_source = horizontal.as_ref().unwrap_or(source);
        if sigma_y == 0.0 {
            return horizontal.expect("horizontal Gaussian stage must exist");
        }
        let destination = rgba_storage_texture(device, size, "Monel vertical Gaussian blur");
        self.dispatch(
            device,
            queue,
            vertical_source,
            &destination,
            size,
            GaussianBlurParameters {
                direction: [0, 1],
                sigma: sigma_y,
                radius: (sigma_y * 2.5)
                    .ceil()
                    .to_u32()
                    .expect("Cherenkov vertical Gaussian radius exceeds wgpu limits"),
                edge_mode: u32::from(edge_mode),
                _padding: 0,
                origin: [0; 2],
            },
        );
        destination
    }

    fn dispatch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        destination: &wgpu::Texture,
        size: RenderSize,
        parameters: GaussianBlurParameters,
    ) {
        let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Monel Gaussian blur parameters"),
            contents: bytemuck::bytes_of(&parameters),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let backdrop_layout;
        let (pipeline, layout, output) = if destination.format() == wgpu::TextureFormat::Rgba16Float
        {
            backdrop_layout = self.backdrop_pipeline.get_bind_group_layout(0);
            (&self.backdrop_pipeline, &backdrop_layout, 3)
        } else {
            (&self.pipeline, &self.bind_group_layout, 1)
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel Gaussian blur bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: output,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: parameters.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel Gaussian blur encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Monel Gaussian blur pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                size.width.get().div_ceil(Self::WORKGROUP_SIZE),
                size.height.get().div_ceil(Self::WORKGROUP_SIZE),
                1,
            );
        }
        queue.submit([encoder.finish()]);
    }
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DropShadowParameters {
    offset: [f32; 2],
    _padding: [f32; 2],
    color: [f32; 4],
}

struct DropShadowCompositor {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl DropShadowCompositor {
    const WORKGROUP_SIZE: u32 = 8;

    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel drop shadow"),
            entries: &[
                texture_binding(0, false),
                texture_binding(1, false),
                storage_texture_binding(2),
                buffer_binding(3, wgpu::BufferBindingType::Uniform),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel drop shadow"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel drop shadow"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/drop_shadow.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Monel drop shadow"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("compose"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            bind_group_layout,
            pipeline,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compose(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        blurred: &wgpu::Texture,
        size: RenderSize,
        offset: [f32; 2],
        color: [f32; 4],
    ) -> wgpu::Texture {
        let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Monel drop-shadow parameters"),
            contents: bytemuck::bytes_of(&DropShadowParameters {
                offset,
                _padding: [0.0; 2],
                color,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let destination = rgba_storage_texture(device, size, "Monel drop-shadow result");
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let blurred_view = blurred.create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel drop-shadow bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&blurred_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: parameters.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel drop-shadow encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Monel drop-shadow pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                size.width.get().div_ceil(Self::WORKGROUP_SIZE),
                size.height.get().div_ceil(Self::WORKGROUP_SIZE),
                1,
            );
        }
        queue.submit([encoder.finish()]);
        destination
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorMatrixParameters {
    red: [f32; 4],
    green: [f32; 4],
    blue: [f32; 4],
    alpha: [f32; 4],
    bias: [f32; 4],
}

struct ColorMatrixFilter {
    filter: ParameterizedUnaryFilter,
}

impl ColorMatrixFilter {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            filter: ParameterizedUnaryFilter::new(
                device,
                "Monel color matrix",
                wgpu::BufferBindingType::Uniform,
                wgpu::BufferUsages::UNIFORM,
                include_str!("shaders/color_matrix.wgsl"),
            ),
        }
    }

    fn apply(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        size: RenderSize,
        values: [f32; 20],
    ) -> wgpu::Texture {
        let parameters = ColorMatrixParameters {
            red: values[0..4].try_into().expect("red color-matrix row"),
            green: values[5..9].try_into().expect("green color-matrix row"),
            blue: values[10..14].try_into().expect("blue color-matrix row"),
            alpha: values[15..19].try_into().expect("alpha color-matrix row"),
            bias: [values[4], values[9], values[14], values[19]],
        };
        self.filter.apply(device, queue, source, size, &parameters)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ComponentTransferParameters {
    values: [[u32; 4]; 256],
}

struct ComponentTransferFilter {
    filter: ParameterizedUnaryFilter,
}

impl ComponentTransferFilter {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            filter: ParameterizedUnaryFilter::new(
                device,
                "Monel component transfer",
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferUsages::STORAGE,
                include_str!("shaders/component_transfer.wgsl"),
            ),
        }
    }

    fn apply(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        size: RenderSize,
        values: &[u8; 1024],
    ) -> wgpu::Texture {
        let parameters = ComponentTransferParameters {
            values: std::array::from_fn(|index| {
                [
                    u32::from(values[index]),
                    u32::from(values[256 + index]),
                    u32::from(values[512 + index]),
                    u32::from(values[768 + index]),
                ]
            }),
        };
        self.filter.apply(device, queue, source, size, &parameters)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SvgFilterParameters {
    kind: u32,
    mode: u32,
    _padding: [u32; 2],
    vector: [f32; 4],
}

#[derive(Clone, Copy)]
struct SvgFilterSpec {
    kind: u32,
    mode: u32,
    vector: [f32; 4],
}

struct SvgFilterKernel {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
}

impl SvgFilterKernel {
    const WORKGROUP_SIZE: u32 = 8;

    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel SVG filter"),
            entries: &[
                texture_binding(0, true),
                texture_binding(1, true),
                storage_texture_binding(2),
                buffer_binding(3, wgpu::BufferBindingType::Uniform),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel SVG filter"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel SVG filter"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/svg_filter.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Monel SVG filter"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("apply"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Monel SVG filter linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            bind_group_layout,
            pipeline,
            sampler,
        }
    }

    fn apply(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &wgpu::Texture,
        input2: &wgpu::Texture,
        size: RenderSize,
        spec: SvgFilterSpec,
    ) -> wgpu::Texture {
        let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Monel SVG filter parameters"),
            contents: bytemuck::bytes_of(&SvgFilterParameters {
                kind: spec.kind,
                mode: spec.mode,
                _padding: [0; 2],
                vector: spec.vector,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let destination = rgba_storage_texture(device, size, "Monel SVG filter result");
        let input_view = input.create_view(&wgpu::TextureViewDescriptor::default());
        let backdrop_view = input2.create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel SVG filter bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&input_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&backdrop_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: parameters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel SVG filter encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Monel SVG filter pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                size.width.get().div_ceil(Self::WORKGROUP_SIZE),
                size.height.get().div_ceil(Self::WORKGROUP_SIZE),
                1,
            );
        }
        queue.submit([encoder.finish()]);
        destination
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvolveMatrixParameters {
    kernel_size: [u32; 2],
    target: [u32; 2],
    divisor: f32,
    bias: f32,
    edge_mode: u32,
    preserve_alpha: u32,
    unit_length: [f32; 2],
    padding: [u32; 2],
}

#[derive(Clone, Copy)]
struct ConvolveMatrixSpec<'a> {
    kernel_size: [u32; 2],
    kernel: &'a [f32],
    divisor: f32,
    bias: f32,
    target: [u32; 2],
    edge_mode: u8,
    unit_length: [f32; 2],
    preserve_alpha: bool,
}

struct ConvolveMatrixFilter {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl ConvolveMatrixFilter {
    const WORKGROUP_SIZE: u32 = 8;

    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel convolve matrix"),
            entries: &[
                texture_binding(0, true),
                storage_texture_binding(1),
                buffer_binding(2, wgpu::BufferBindingType::Uniform),
                buffer_binding(3, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel convolve matrix"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel convolve matrix"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/convolve_matrix.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Monel convolve matrix"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("apply"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            bind_group_layout,
            pipeline,
        }
    }

    fn apply(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        size: RenderSize,
        spec: ConvolveMatrixSpec<'_>,
    ) -> wgpu::Texture {
        let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Monel convolve matrix parameters"),
            contents: bytemuck::bytes_of(&ConvolveMatrixParameters {
                kernel_size: spec.kernel_size,
                target: spec.target,
                divisor: spec.divisor,
                bias: spec.bias,
                edge_mode: u32::from(spec.edge_mode),
                preserve_alpha: u32::from(spec.preserve_alpha),
                unit_length: spec.unit_length,
                padding: [0; 2],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let kernel = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Monel convolve matrix coefficients"),
            contents: bytemuck::cast_slice(spec.kernel),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let destination = rgba_storage_texture(device, size, "Monel convolve matrix result");
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel convolve matrix bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: parameters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: kernel.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel convolve matrix encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Monel convolve matrix pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                size.width.get().div_ceil(Self::WORKGROUP_SIZE),
                size.height.get().div_ceil(Self::WORKGROUP_SIZE),
                1,
            );
        }
        queue.submit([encoder.finish()]);
        destination
    }
}

const fn texture_binding(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

const fn storage_texture_binding(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba8Unorm,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

const fn buffer_binding(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

struct ParameterizedUnaryFilter {
    label: &'static str,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    parameter_usage: wgpu::BufferUsages,
}

impl ParameterizedUnaryFilter {
    const WORKGROUP_SIZE: u32 = 8;

    fn new(
        device: &wgpu::Device,
        label: &'static str,
        parameter_type: wgpu::BufferBindingType,
        parameter_usage: wgpu::BufferUsages,
        shader: &'static str,
    ) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_binding(0, false),
                storage_texture_binding(1),
                buffer_binding(2, parameter_type),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("apply"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            label,
            bind_group_layout,
            pipeline,
            parameter_usage,
        }
    }

    fn apply<Parameters: Pod>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        size: RenderSize,
        parameters: &Parameters,
    ) -> wgpu::Texture {
        let parameter_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(self.label),
            contents: bytemuck::bytes_of(parameters),
            usage: self.parameter_usage,
        });
        let destination = rgba_storage_texture(device, size, self.label);
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.label),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: parameter_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(self.label),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(self.label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                size.width.get().div_ceil(Self::WORKGROUP_SIZE),
                size.height.get().div_ceil(Self::WORKGROUP_SIZE),
                1,
            );
        }
        queue.submit([encoder.finish()]);
        destination
    }
}

fn rgba_storage_texture(device: &wgpu::Device, size: RenderSize, label: &str) -> wgpu::Texture {
    storage_texture(device, size, label, wgpu::TextureFormat::Rgba8Unorm)
}

fn storage_texture(
    device: &wgpu::Device,
    size: RenderSize,
    label: &str,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.width.get(),
            height: size.height.get(),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

struct TextureConverter {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl TextureConverter {
    const WORKGROUP_SIZE: u32 = 8;

    fn new(
        device: &wgpu::Device,
        label: &str,
        destination_format: wgpu::TextureFormat,
        shader_source: &'static str,
    ) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_binding(0, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: destination_format,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("convert"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            bind_group_layout,
            pipeline,
        }
    }

    fn convert(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        destination: &wgpu::Texture,
        size: RenderSize,
    ) {
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel texture conversion bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel texture conversion encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Monel texture conversion pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                size.width.get().div_ceil(Self::WORKGROUP_SIZE),
                size.height.get().div_ceil(Self::WORKGROUP_SIZE),
                1,
            );
        }
        queue.submit([encoder.finish()]);
    }
}

struct PartialBlitPresenter {
    bind_group_layout: wgpu::BindGroupLayout,
    bgra_replace: wgpu::RenderPipeline,
    bgra_blend: wgpu::RenderPipeline,
    bgrx_replace: wgpu::RenderPipeline,
    bgrx_blend: wgpu::RenderPipeline,
    rgba_replace: wgpu::RenderPipeline,
    rgba_blend: wgpu::RenderPipeline,
    rgba_straight_replace: wgpu::RenderPipeline,
    bgra_p3_replace: wgpu::RenderPipeline,
    bgra_p3_blend: wgpu::RenderPipeline,
    bgrx_p3_replace: wgpu::RenderPipeline,
    bgrx_p3_blend: wgpu::RenderPipeline,
    rgba_p3_replace: wgpu::RenderPipeline,
    rgba_p3_blend: wgpu::RenderPipeline,
}

impl PartialBlitPresenter {
    #[allow(clippy::too_many_lines)]
    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel partial blit presenter layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel partial blit presenter pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel partial blit presenter shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/partial_present.wgsl").into()),
        });
        let make =
            |label: &str, format: wgpu::TextureFormat, entry: &str, blend: wgpu::BlendState| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let bgrx_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        Self {
            bind_group_layout,
            bgra_replace: make(
                "Monel partial BGRA replace",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul",
                wgpu::BlendState::REPLACE,
            ),
            bgra_blend: make(
                "Monel partial BGRA blend",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            bgrx_replace: make(
                "Monel partial BGRX replace",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_opaque",
                wgpu::BlendState::REPLACE,
            ),
            bgrx_blend: make(
                "Monel partial BGRX blend",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul",
                bgrx_blend,
            ),
            rgba_replace: make(
                "Monel partial RGBA replace",
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_premul",
                wgpu::BlendState::REPLACE,
            ),
            rgba_blend: make(
                "Monel partial RGBA blend",
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_premul",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            rgba_straight_replace: make(
                "Monel partial RGBA straight replace",
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_straight",
                wgpu::BlendState::REPLACE,
            ),
            bgra_p3_replace: make(
                "Monel partial BGRA P3 replace",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_linear_to_p3_premul",
                wgpu::BlendState::REPLACE,
            ),
            bgra_p3_blend: make(
                "Monel partial BGRA P3 blend",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_linear_to_p3_premul",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            bgrx_p3_replace: make(
                "Monel partial BGRX P3 replace",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_linear_to_p3_opaque",
                wgpu::BlendState::REPLACE,
            ),
            bgrx_p3_blend: make(
                "Monel partial BGRX P3 blend",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_linear_to_p3_premul",
                bgrx_blend,
            ),
            rgba_p3_replace: make(
                "Monel partial RGBA P3 replace",
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_linear_to_p3_premul",
                wgpu::BlendState::REPLACE,
            ),
            rgba_p3_blend: make(
                "Monel partial RGBA P3 blend",
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_linear_to_p3_premul",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_into(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
        target: &wgpu::Texture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        mode: &PartialPresentMode,
        src_origin: (u32, u32),
        load_op: wgpu::LoadOp<wgpu::Color>,
    ) {
        let is_p3 = matches!(output_space, ColorSpace::DisplayP3);
        let is_blend = matches!(mode, PartialPresentMode::Blend(_));
        let pipeline = match (target_format, is_p3, is_blend) {
            (PixelFormat::Bgra8, false, false) => &self.bgra_replace,
            (PixelFormat::Bgra8, false, true) => &self.bgra_blend,
            (PixelFormat::Bgrx8, false, false) => &self.bgrx_replace,
            (PixelFormat::Bgrx8, false, true) => &self.bgrx_blend,
            (PixelFormat::Rgba8, false, false) => &self.rgba_replace,
            (PixelFormat::Rgba8, false, true) => &self.rgba_blend,
            (PixelFormat::Rgba8Unpremultiplied, false, false) => &self.rgba_straight_replace,
            (PixelFormat::Bgra8, true, false) => &self.bgra_p3_replace,
            (PixelFormat::Bgra8, true, true) => &self.bgra_p3_blend,
            (PixelFormat::Bgrx8, true, false) => &self.bgrx_p3_replace,
            (PixelFormat::Bgrx8, true, true) => &self.bgrx_p3_blend,
            (PixelFormat::Rgba8, true, false) => &self.rgba_p3_replace,
            (PixelFormat::Rgba8, true, true) => &self.rgba_p3_blend,
            _ => unreachable!("PartialBlitPresenter supports only Bgra8/Bgrx8/Rgba8 targets"),
        };
        let src_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let dst_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel partial blit bind group"),
            layout: &self.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&src_view),
            }],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Monel partial blit pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: load_op,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let packed_offset = (src_origin.0 & 0xffff) | ((src_origin.1 & 0xffff) << 16);
        match mode {
            PartialPresentMode::Replace(scissor) | PartialPresentMode::Blend(scissor) => {
                pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                pass.draw(0..3, packed_offset..(packed_offset + 1));
            }
            PartialPresentMode::ReplaceMulti(rects) => {
                for scissor in rects {
                    if scissor.width == 0 || scissor.height == 0 {
                        continue;
                    }
                    pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                    pass.draw(0..3, packed_offset..(packed_offset + 1));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn present(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        target: &wgpu::Texture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        mode: &PartialPresentMode,
        src_origin: (u32, u32),
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel partial blit encoder"),
        });
        self.encode_into(
            device,
            &mut encoder,
            source,
            target,
            target_format,
            output_space,
            mode,
            src_origin,
            wgpu::LoadOp::Load,
        );
        queue.submit([encoder.finish()]);
    }
}

#[allow(clippy::too_many_arguments)]
fn record_circular_arc(
    r: &mut StaticRecorder,
    center: (f32, f32),
    radius: f32,
    half_width: f32,
    start_angle: f32,
    sweep_angle: f32,
    srgb: [f32; 4],
    filled: bool,
) {
    let working = cherenkov::Color::<cherenkov::Srgb>::new(srgb).to_working();
    let paint = Paint::Solid(working);
    let c = Point::new(f64::from(center.0), f64::from(center.1));
    let arc = KurboArc {
        center: c,
        radii: Vec2::new(f64::from(radius), f64::from(radius)),
        start_angle: f64::from(start_angle),
        sweep_angle: f64::from(sweep_angle),
        x_rotation: 0.0,
    };
    if filled {
        let mut path = kurbo::BezPath::new();
        path.move_to(c);
        let mut first = true;
        for el in arc.path_elements(0.1) {
            if first {
                if let PathEl::MoveTo(p) = el {
                    path.line_to(p);
                }
                first = false;
            } else {
                path.push(el);
            }
        }
        path.close_path();
        r.fill(path, paint);
    } else {
        let path = arc.to_path(0.1);
        r.stroke(
            path,
            Stroke::new(f64::from(half_width) * 2.0).with_caps(Cap::Butt),
            paint,
        );
    }
}

fn working_to_premul_target(working: WorkingColor, output_space: ColorSpace) -> [f32; 4] {
    let a = working.components[3].clamp(0.0, 1.0);
    let linear = match output_space {
        ColorSpace::DisplayP3 => [
            working.components[0],
            working.components[1],
            working.components[2],
        ],
        _ => filtrate_core::space::transform(
            &filtrate_core::space::P3_TO_SRGB,
            [
                working.components[0],
                working.components[1],
                working.components[2],
            ],
        ),
    };
    [
        filtrate_core::space::srgb_encode(linear[0].clamp(0.0, 1.0)) * a,
        filtrate_core::space::srgb_encode(linear[1].clamp(0.0, 1.0)) * a,
        filtrate_core::space::srgb_encode(linear[2].clamp(0.0, 1.0)) * a,
        a,
    ]
}

fn srgb_to_premul_target(srgb: [f32; 4], output_space: ColorSpace) -> [f32; 4] {
    match output_space {
        ColorSpace::DisplayP3 => {
            let working = cherenkov::Color::<cherenkov::Srgb>::new(srgb).to_working();
            working_to_premul_target(working, ColorSpace::DisplayP3)
        }
        _ => premul_srgb_from_straight(srgb),
    }
}

fn premul_srgb_from_straight(srgb: [f32; 4]) -> [f32; 4] {
    let a = srgb[3].clamp(0.0, 1.0);
    [
        srgb[0].clamp(0.0, 1.0) * a,
        srgb[1].clamp(0.0, 1.0) * a,
        srgb[2].clamp(0.0, 1.0) * a,
        a,
    ]
}

fn bgrx_alpha_blend_state() -> wgpu::BlendState {
    wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    }
}

fn bgrx_replace_blend_state() -> wgpu::BlendState {
    wgpu::BlendState {
        color: wgpu::BlendComponent::REPLACE,
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    }
}

fn full_target_scissor(size: RenderSize) -> ScissorRect {
    ScissorRect {
        x: 0,
        y: 0,
        width: size.width.get(),
        height: size.height.get(),
    }
}

fn scissor_is_full_target(scissor: ScissorRect, size: RenderSize) -> bool {
    scissor.x == 0
        && scissor.y == 0
        && scissor.width == size.width.get()
        && scissor.height == size.height.get()
}

fn clear_color_for_format(premul_srgb: [f32; 4], target_format: PixelFormat) -> wgpu::Color {
    wgpu::Color {
        r: f64::from(premul_srgb[0]),
        g: f64::from(premul_srgb[1]),
        b: f64::from(premul_srgb[2]),
        a: if target_format.is_opaque() {
            1.0
        } else {
            f64::from(premul_srgb[3])
        },
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExternalBlitVertex {
    pos_ndc: [f32; 2],
    uv: [f32; 2],
    params: [f32; 2], // [alpha, opaque_src]
    clip_rect: [f32; 4],
    clip_radii: [f32; 4],
    clip_rect2: [f32; 4],
    clip_radii2: [f32; 4],
}

type ExternalBlitCacheKey = (usize, u32, u32, u32, PixelFormat);

struct CachedBlitSource {
    _texture: PageTexture,
    bg_linear: wgpu::BindGroup,
    bg_nearest: wgpu::BindGroup,
}

enum BlitSource<'a> {
    External(&'a ExternalImage),
    Cached {
        image_id: u64,
        width: u32,
        height: u32,
    },
}

enum ResolvedBlitSource {
    CachedExternal {
        key: ExternalBlitCacheKey,
        nearest: bool,
    },
    CachedImage {
        image_id: u64,
        nearest: bool,
    },
    Ephemeral {
        _texture: PageTexture,
        bind_group: wgpu::BindGroup,
    },
}

struct ExternalBlitDraw {
    vertex_start: u32,
    vertex_count: u32,
    scissor: ScissorRect,
    replace: bool,
    source: ResolvedBlitSource,
}

struct ExternalBlitOp<'a> {
    source: BlitSource<'a>,
    quad_px: [Point; 4], // top-left, top-right, bottom-left, bottom-right
    device_to_image: Affine,
    scissor: ScissorRect,
    alpha: f32,
    nearest: bool,
    replace: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetainedBlitPipeline {
    BgraBlend,
    BgrxBlend,
    RgbaBlend,
    BgraBlendP3,
    BgrxBlendP3,
    RgbaBlendP3,
    Rgba16FLinearP3,
    Rgba16FSrgbToLinearP3,
    Rgba16FP3ToLinearP3,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetainedBlitSource {
    RetainedLayer { layer_id: u64, nearest: bool },
    CachedImage { image_id: u64, nearest: bool },
    ScratchPool { index: usize, nearest: bool },
    Ephemeral { index: usize, nearest: bool },
    SolidBlack,
}

#[derive(Clone, Copy)]
enum RetainedInput {
    Image(RetainedBlitSource),
    Backdrop {
        origin: [u32; 2],
        size: RenderSize,
        sigma: f32,
        source_kind: u32,
    },
}

impl From<RetainedBlitSource> for RetainedInput {
    fn from(source: RetainedBlitSource) -> Self {
        Self::Image(source)
    }
}

struct RetainedBlitOp<S = RetainedBlitSource> {
    source: S,
    pipeline: RetainedBlitPipeline,
    opaque_src: f32,
    tex_width: u32,
    tex_height: u32,
    quad_px: [Point; 4], // top-left, top-right, bottom-left, bottom-right
    device_to_image: Affine,
    scissor: ScissorRect,
    alpha: f32,
    clip_rect: [f32; 4],
    clip_radii: [f32; 4],
    clip_rect2: [f32; 4],
    clip_radii2: [f32; 4],
}

enum RetainedDrawStep {
    Quad(RetainedBlitOp<RetainedInput>),
    Group {
        scratch_size: RenderSize,
        scratch_wgpu_format: wgpu::TextureFormat,
        blur_sigma_scratch: Option<f32>,
        pipeline: RetainedBlitPipeline,
        opaque_src: f32,
        quad_px: [Point; 4],
        device_to_image: Affine,
        scissor: ScissorRect,
        alpha: f32,
        clip_rect: [f32; 4],
        clip_radii: [f32; 4],
        clip_rect2: [f32; 4],
        clip_radii2: [f32; 4],
        steps: Vec<RetainedDrawStep>,
    },
}

fn count_retained_draw_steps(steps: &[RetainedDrawStep]) -> usize {
    steps
        .iter()
        .map(|step| match step {
            RetainedDrawStep::Quad(_) => 1,
            RetainedDrawStep::Group { steps, .. } => 1 + count_retained_draw_steps(steps),
        })
        .sum()
}

struct RetainedScratchSlot {
    texture: wgpu::Texture,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    bg_linear: wgpu::BindGroup,
    bg_nearest: wgpu::BindGroup,
}

struct RetainedBlitDraw {
    vertex_start: u32,
    vertex_count: u32,
    scissor: ScissorRect,
    pipeline: RetainedBlitPipeline,
    source: RetainedBlitSource,
}

const fn supports_retained_direct_blit(
    target_format: PixelFormat,
    target_wgpu_format: wgpu::TextureFormat,
    output_space: ColorSpace,
) -> bool {
    matches!(
        (target_format, target_wgpu_format, output_space),
        (
            PixelFormat::Rgba8,
            wgpu::TextureFormat::Rgba8Unorm,
            ColorSpace::Srgb | ColorSpace::DisplayP3
        ) | (
            PixelFormat::Bgra8 | PixelFormat::Bgrx8,
            wgpu::TextureFormat::Bgra8Unorm,
            ColorSpace::Srgb | ColorSpace::DisplayP3
        ) | (
            PixelFormat::Rgba16F,
            wgpu::TextureFormat::Rgba16Float,
            ColorSpace::LinearDisplayP3
        )
    )
}

const fn select_retained_blit_pipeline(
    target_format: PixelFormat,
    output_space: ColorSpace,
    source_kind: u32,
) -> Option<(RetainedBlitPipeline, f32)> {
    match (target_format, output_space, source_kind) {
        (PixelFormat::Rgba8, ColorSpace::Srgb, SOURCE_KIND_PREMUL_SRGB)
        | (PixelFormat::Rgba8, ColorSpace::DisplayP3, SOURCE_KIND_PREMUL_ENCODED_P3) => {
            Some((RetainedBlitPipeline::RgbaBlend, 0.0))
        }
        (PixelFormat::Rgba8, ColorSpace::Srgb, SOURCE_KIND_OPAQUE_SRGB)
        | (PixelFormat::Rgba8, ColorSpace::DisplayP3, SOURCE_KIND_OPAQUE_ENCODED_P3) => {
            Some((RetainedBlitPipeline::RgbaBlend, 1.0))
        }
        (PixelFormat::Bgra8, ColorSpace::Srgb, SOURCE_KIND_PREMUL_SRGB)
        | (PixelFormat::Bgra8, ColorSpace::DisplayP3, SOURCE_KIND_PREMUL_ENCODED_P3) => {
            Some((RetainedBlitPipeline::BgraBlend, 0.0))
        }
        (PixelFormat::Bgra8, ColorSpace::Srgb, SOURCE_KIND_OPAQUE_SRGB)
        | (PixelFormat::Bgra8, ColorSpace::DisplayP3, SOURCE_KIND_OPAQUE_ENCODED_P3) => {
            Some((RetainedBlitPipeline::BgraBlend, 1.0))
        }
        (PixelFormat::Bgrx8, ColorSpace::Srgb, SOURCE_KIND_PREMUL_SRGB)
        | (PixelFormat::Bgrx8, ColorSpace::DisplayP3, SOURCE_KIND_PREMUL_ENCODED_P3) => {
            Some((RetainedBlitPipeline::BgrxBlend, 0.0))
        }
        (PixelFormat::Bgrx8, ColorSpace::Srgb, SOURCE_KIND_OPAQUE_SRGB)
        | (PixelFormat::Bgrx8, ColorSpace::DisplayP3, SOURCE_KIND_OPAQUE_ENCODED_P3) => {
            Some((RetainedBlitPipeline::BgrxBlend, 1.0))
        }
        (PixelFormat::Rgba8, ColorSpace::DisplayP3, SOURCE_KIND_PREMUL_SRGB) => {
            Some((RetainedBlitPipeline::RgbaBlendP3, 0.0))
        }
        (PixelFormat::Rgba8, ColorSpace::DisplayP3, SOURCE_KIND_OPAQUE_SRGB) => {
            Some((RetainedBlitPipeline::RgbaBlendP3, 1.0))
        }
        (PixelFormat::Bgra8, ColorSpace::DisplayP3, SOURCE_KIND_PREMUL_SRGB) => {
            Some((RetainedBlitPipeline::BgraBlendP3, 0.0))
        }
        (PixelFormat::Bgra8, ColorSpace::DisplayP3, SOURCE_KIND_OPAQUE_SRGB) => {
            Some((RetainedBlitPipeline::BgraBlendP3, 1.0))
        }
        (PixelFormat::Bgrx8, ColorSpace::DisplayP3, SOURCE_KIND_PREMUL_SRGB) => {
            Some((RetainedBlitPipeline::BgrxBlendP3, 0.0))
        }
        (PixelFormat::Bgrx8, ColorSpace::DisplayP3, SOURCE_KIND_OPAQUE_SRGB) => {
            Some((RetainedBlitPipeline::BgrxBlendP3, 1.0))
        }
        (PixelFormat::Rgba16F, ColorSpace::LinearDisplayP3, SOURCE_KIND_PREMUL_LINEAR_P3) => {
            Some((RetainedBlitPipeline::Rgba16FLinearP3, 0.0))
        }
        (PixelFormat::Rgba16F, ColorSpace::LinearDisplayP3, SOURCE_KIND_PREMUL_SRGB) => {
            Some((RetainedBlitPipeline::Rgba16FSrgbToLinearP3, 0.0))
        }
        (PixelFormat::Rgba16F, ColorSpace::LinearDisplayP3, SOURCE_KIND_OPAQUE_SRGB) => {
            Some((RetainedBlitPipeline::Rgba16FSrgbToLinearP3, 1.0))
        }
        (PixelFormat::Rgba16F, ColorSpace::LinearDisplayP3, SOURCE_KIND_PREMUL_ENCODED_P3) => {
            Some((RetainedBlitPipeline::Rgba16FP3ToLinearP3, 0.0))
        }
        (PixelFormat::Rgba16F, ColorSpace::LinearDisplayP3, SOURCE_KIND_OPAQUE_ENCODED_P3) => {
            Some((RetainedBlitPipeline::Rgba16FP3ToLinearP3, 1.0))
        }
        _ => None,
    }
}

struct ExternalImageBlitter {
    bind_group_layout: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    bgra_blend: wgpu::RenderPipeline,
    bgrx_blend: wgpu::RenderPipeline,
    rgba_blend: wgpu::RenderPipeline,
    bgra_blend_p3: wgpu::RenderPipeline,
    bgrx_blend_p3: wgpu::RenderPipeline,
    rgba_blend_p3: wgpu::RenderPipeline,
    rgba16f_linear_p3_blend: wgpu::RenderPipeline,
    rgba16f_srgb_to_linear_p3_blend: wgpu::RenderPipeline,
    rgba16f_p3_to_linear_p3_blend: wgpu::RenderPipeline,
    bgra_replace: wgpu::RenderPipeline,
    bgrx_replace: wgpu::RenderPipeline,
    rgba_replace: wgpu::RenderPipeline,
    bgra_replace_p3: wgpu::RenderPipeline,
    bgrx_replace_p3: wgpu::RenderPipeline,
    rgba_replace_p3: wgpu::RenderPipeline,
    vertex_buffer: Option<(wgpu::Buffer, usize)>,
    vertices_scratch: Vec<ExternalBlitVertex>,
    retained_scratch_pool: Vec<RetainedScratchSlot>,
    solid_black_bg: wgpu::BindGroup,
    cache: LruCache<ExternalBlitCacheKey, CachedBlitSource>,
}

impl ExternalImageBlitter {
    const CACHE_CAPACITY: usize = 2048;

    #[allow(clippy::too_many_lines)]
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel external blit layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel external blit pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel external blit shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/external_blit.wgsl").into()),
        });
        let vertex_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 8,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 16,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 24,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 40,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 56,
                shader_location: 5,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 72,
                shader_location: 6,
            },
        ];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ExternalBlitVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &vertex_attrs,
        };
        let make =
            |label: &str, format: wgpu::TextureFormat, entry: &str, blend: wgpu::BlendState| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[Some(vertex_layout.clone())],
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Monel external blit linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Monel external blit nearest sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let solid_black_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Monel retained solid black 1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &solid_black_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0_u8, 0, 0, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let solid_black_view = solid_black_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let solid_black_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel retained solid black bind group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&solid_black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
            ],
        });
        Self {
            bind_group_layout,
            linear_sampler,
            nearest_sampler,
            bgra_blend: make(
                "Monel external blit BGRA",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            bgrx_blend: make(
                "Monel external blit BGRX",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul",
                bgrx_alpha_blend_state(),
            ),
            rgba_blend: make(
                "Monel external blit RGBA",
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_premul",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            bgra_blend_p3: make(
                "Monel external blit BGRA P3",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul_srgb_to_p3",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            bgrx_blend_p3: make(
                "Monel external blit BGRX P3",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul_srgb_to_p3",
                bgrx_alpha_blend_state(),
            ),
            rgba_blend_p3: make(
                "Monel external blit RGBA P3",
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_premul_srgb_to_p3",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            rgba16f_linear_p3_blend: make(
                "Monel external blit RGBA16F linear P3",
                wgpu::TextureFormat::Rgba16Float,
                "fs_premul_linear_p3",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            rgba16f_srgb_to_linear_p3_blend: make(
                "Monel external blit RGBA16F sRGB to linear P3",
                wgpu::TextureFormat::Rgba16Float,
                "fs_premul_srgb_to_linear_p3",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            rgba16f_p3_to_linear_p3_blend: make(
                "Monel external blit RGBA16F P3 to linear P3",
                wgpu::TextureFormat::Rgba16Float,
                "fs_premul_p3_to_linear_p3",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            bgra_replace: make(
                "Monel external blit BGRA replace",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul",
                wgpu::BlendState::REPLACE,
            ),
            bgrx_replace: make(
                "Monel external blit BGRX replace",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul",
                bgrx_replace_blend_state(),
            ),
            rgba_replace: make(
                "Monel external blit RGBA replace",
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_premul",
                wgpu::BlendState::REPLACE,
            ),
            bgra_replace_p3: make(
                "Monel external blit BGRA P3 replace",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul_srgb_to_p3",
                wgpu::BlendState::REPLACE,
            ),
            bgrx_replace_p3: make(
                "Monel external blit BGRX P3 replace",
                wgpu::TextureFormat::Bgra8Unorm,
                "fs_premul_srgb_to_p3",
                bgrx_replace_blend_state(),
            ),
            rgba_replace_p3: make(
                "Monel external blit RGBA P3 replace",
                wgpu::TextureFormat::Rgba8Unorm,
                "fs_premul_srgb_to_p3",
                wgpu::BlendState::REPLACE,
            ),
            vertex_buffer: None,
            vertices_scratch: Vec::new(),
            retained_scratch_pool: Vec::new(),
            solid_black_bg,
            cache: LruCache::new(
                NonZeroUsize::new(Self::CACHE_CAPACITY).expect("nonzero blit cache capacity"),
            ),
        }
    }

    fn create_blit_resource_for_texture(
        &self,
        device: &wgpu::Device,
        texture: wgpu::Texture,
        source_kind: u32,
    ) -> CachedImageBlit {
        let width = texture.width();
        let height = texture.height();
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bg_linear = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel cached image blit linear bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });
        let bg_nearest = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel cached image blit nearest bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                },
            ],
        });
        CachedImageBlit {
            width,
            height,
            source_kind,
            texture,
            bg_linear,
            bg_nearest,
        }
    }

    fn create_cached_blit_resource(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        pixel_bytes: &[u8],
    ) -> CachedImageBlit {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Monel cached image blit texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let blit = self.create_blit_resource_for_texture(device, texture, SOURCE_KIND_PREMUL_SRGB);
        blit.update_pixels(queue, pixel_bytes);
        blit
    }

    const fn retained_pipeline(&self, pipeline: RetainedBlitPipeline) -> &wgpu::RenderPipeline {
        match pipeline {
            RetainedBlitPipeline::BgraBlend => &self.bgra_blend,
            RetainedBlitPipeline::BgrxBlend => &self.bgrx_blend,
            RetainedBlitPipeline::RgbaBlend => &self.rgba_blend,
            RetainedBlitPipeline::BgraBlendP3 => &self.bgra_blend_p3,
            RetainedBlitPipeline::BgrxBlendP3 => &self.bgrx_blend_p3,
            RetainedBlitPipeline::RgbaBlendP3 => &self.rgba_blend_p3,
            RetainedBlitPipeline::Rgba16FLinearP3 => &self.rgba16f_linear_p3_blend,
            RetainedBlitPipeline::Rgba16FSrgbToLinearP3 => &self.rgba16f_srgb_to_linear_p3_blend,
            RetainedBlitPipeline::Rgba16FP3ToLinearP3 => &self.rgba16f_p3_to_linear_p3_blend,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn build_retained_draw_batches(
        &mut self,
        items: &[RetainedBlitOp],
        target_size: RenderSize,
    ) -> Vec<RetainedBlitDraw> {
        let inv_w = 1.0 / f64::from(target_size.width.get());
        let inv_h = 1.0 / f64::from(target_size.height.get());
        self.vertices_scratch.clear();
        self.vertices_scratch.reserve(items.len() * 6);
        let mut draws: Vec<RetainedBlitDraw> = Vec::with_capacity(items.len());

        for item in items {
            let inv_img_w = 1.0 / f64::from(item.tex_width.max(1));
            let inv_img_h = 1.0 / f64::from(item.tex_height.max(1));
            let make_vertex = |p: Point| {
                let src = item.device_to_image * p;
                ExternalBlitVertex {
                    pos_ndc: [
                        (p.x * inv_w * 2.0 - 1.0) as f32,
                        (1.0 - p.y * inv_h * 2.0) as f32,
                    ],
                    uv: [(src.x * inv_img_w) as f32, (src.y * inv_img_h) as f32],
                    params: [item.alpha, item.opaque_src],
                    clip_rect: item.clip_rect,
                    clip_radii: item.clip_radii,
                    clip_rect2: item.clip_rect2,
                    clip_radii2: item.clip_radii2,
                }
            };
            let v00 = make_vertex(item.quad_px[0]);
            let v10 = make_vertex(item.quad_px[1]);
            let v01 = make_vertex(item.quad_px[2]);
            let v11 = make_vertex(item.quad_px[3]);
            let vertex_start = self.vertices_scratch.len() as u32;
            self.vertices_scratch
                .extend_from_slice(&[v00, v10, v01, v10, v11, v01]);

            if let Some(last) = draws.last_mut()
                && last.scissor == item.scissor
                && last.pipeline == item.pipeline
                && last.source == item.source
            {
                last.vertex_count += 6;
            } else {
                draws.push(RetainedBlitDraw {
                    vertex_start,
                    vertex_count: 6,
                    scissor: item.scissor,
                    pipeline: item.pipeline,
                    source: item.source,
                });
            }
        }
        draws
    }

    #[allow(clippy::too_many_arguments)]
    fn blit_fullscreen_resource(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &CachedImageBlit,
        pipeline: RetainedBlitPipeline,
        target: &wgpu::Texture,
        target_size: RenderSize,
    ) {
        let verts = [
            ExternalBlitVertex {
                pos_ndc: [-1.0, 1.0],
                uv: [0.0, 0.0],
                params: [1.0, 0.0],
                clip_rect: [0.0; 4],
                clip_radii: [0.0; 4],
                clip_rect2: [0.0; 4],
                clip_radii2: [0.0; 4],
            },
            ExternalBlitVertex {
                pos_ndc: [1.0, 1.0],
                uv: [1.0, 0.0],
                params: [1.0, 0.0],
                clip_rect: [0.0; 4],
                clip_radii: [0.0; 4],
                clip_rect2: [0.0; 4],
                clip_radii2: [0.0; 4],
            },
            ExternalBlitVertex {
                pos_ndc: [1.0, -1.0],
                uv: [1.0, 1.0],
                params: [1.0, 0.0],
                clip_rect: [0.0; 4],
                clip_radii: [0.0; 4],
                clip_rect2: [0.0; 4],
                clip_radii2: [0.0; 4],
            },
            ExternalBlitVertex {
                pos_ndc: [-1.0, 1.0],
                uv: [0.0, 0.0],
                params: [1.0, 0.0],
                clip_rect: [0.0; 4],
                clip_radii: [0.0; 4],
                clip_rect2: [0.0; 4],
                clip_radii2: [0.0; 4],
            },
            ExternalBlitVertex {
                pos_ndc: [1.0, -1.0],
                uv: [1.0, 1.0],
                params: [1.0, 0.0],
                clip_rect: [0.0; 4],
                clip_radii: [0.0; 4],
                clip_rect2: [0.0; 4],
                clip_radii2: [0.0; 4],
            },
            ExternalBlitVertex {
                pos_ndc: [-1.0, -1.0],
                uv: [0.0, 1.0],
                params: [1.0, 0.0],
                clip_rect: [0.0; 4],
                clip_radii: [0.0; 4],
                clip_rect2: [0.0; 4],
                clip_radii2: [0.0; 4],
            },
        ];
        self.ensure_vertex_buffer(device, verts.len());
        let vbuf = &self
            .vertex_buffer
            .as_ref()
            .expect("external blit vertex buffer allocated")
            .0;
        queue.write_buffer(vbuf, 0, bytemuck::cast_slice(&verts));

        let dst_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel SDR-to-HDR fullscreen blit encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel SDR-to-HDR fullscreen blit pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(self.retained_pipeline(pipeline));
            pass.set_scissor_rect(0, 0, target_size.width.get(), target_size.height.get());
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.set_bind_group(0, &source.bg_nearest, &[]);
            pass.draw(0..6, 0..1);
        }
        queue.submit([encoder.finish()]);
    }

    fn ensure_retained_scratch_slot(
        &mut self,
        device: &wgpu::Device,
        slot_index: usize,
        size: RenderSize,
        format: wgpu::TextureFormat,
    ) -> wgpu::Texture {
        let width = size.width.get();
        let height = size.height.get();
        let needs_alloc = self
            .retained_scratch_pool
            .get(slot_index)
            .is_none_or(|s| s.width != width || s.height != height || s.format != format);
        if needs_alloc {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Monel retained group scratch texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bg_linear = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Monel retained group scratch linear bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            });
            let bg_nearest = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Monel retained group scratch nearest bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                    },
                ],
            });
            let slot = RetainedScratchSlot {
                texture,
                format,
                width,
                height,
                bg_linear,
                bg_nearest,
            };
            if slot_index < self.retained_scratch_pool.len() {
                self.retained_scratch_pool[slot_index] = slot;
            } else {
                debug_assert_eq!(slot_index, self.retained_scratch_pool.len());
                self.retained_scratch_pool.push(slot);
            }
        }
        self.retained_scratch_pool[slot_index].texture.clone()
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn render_retained_steps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gaussian_blur: &GaussianBlur,
        retained_layers: &RetainedLayerTree,
        cached_images: &CachedImageCache,
        steps: &[RetainedDrawStep],
        target: &wgpu::Texture,
        target_size: RenderSize,
        clear_color: wgpu::Color,
        scratch_cursor: &mut usize,
    ) {
        let mut load = wgpu::LoadOp::Clear(clear_color);
        let mut flat_ops = Vec::with_capacity(steps.len());
        let mut ephemeral_blits: Vec<CachedImageBlit> = Vec::new();
        for step in steps {
            match step {
                RetainedDrawStep::Quad(op) => {
                    let source = match op.source {
                        RetainedInput::Image(source) => source,
                        RetainedInput::Backdrop {
                            origin,
                            size,
                            sigma,
                            source_kind,
                        } => {
                            // End the render pass before sampling its target. Later
                            // layers must see the filtered pixels in paint order.
                            self.render_retained_draws(
                                device,
                                queue,
                                retained_layers,
                                cached_images,
                                &ephemeral_blits,
                                &flat_ops,
                                target,
                                target_size,
                                load,
                            );
                            load = wgpu::LoadOp::Load;
                            flat_ops.clear();
                            ephemeral_blits.clear();
                            let blurred =
                                gaussian_blur.backdrop(device, queue, target, origin, size, sigma);
                            let index = ephemeral_blits.len();
                            ephemeral_blits.push(self.create_blit_resource_for_texture(
                                device,
                                blurred,
                                source_kind,
                            ));
                            RetainedBlitSource::Ephemeral {
                                index,
                                nearest: true,
                            }
                        }
                    };
                    flat_ops.push(RetainedBlitOp {
                        source,
                        pipeline: op.pipeline,
                        opaque_src: op.opaque_src,
                        tex_width: op.tex_width,
                        tex_height: op.tex_height,
                        quad_px: op.quad_px,
                        device_to_image: op.device_to_image,
                        scissor: op.scissor,
                        alpha: op.alpha,
                        clip_rect: op.clip_rect,
                        clip_radii: op.clip_radii,
                        clip_rect2: op.clip_rect2,
                        clip_radii2: op.clip_radii2,
                    });
                }
                RetainedDrawStep::Group {
                    scratch_size,
                    scratch_wgpu_format,
                    blur_sigma_scratch,
                    pipeline,
                    opaque_src,
                    quad_px,
                    device_to_image,
                    scissor,
                    alpha,
                    clip_rect,
                    clip_radii,
                    clip_rect2,
                    clip_radii2,
                    steps: child_steps,
                } => {
                    let slot_idx = *scratch_cursor;
                    *scratch_cursor += 1;
                    let scratch_tex = self.ensure_retained_scratch_slot(
                        device,
                        slot_idx,
                        *scratch_size,
                        *scratch_wgpu_format,
                    );
                    self.render_retained_steps(
                        device,
                        queue,
                        gaussian_blur,
                        retained_layers,
                        cached_images,
                        child_steps,
                        &scratch_tex,
                        *scratch_size,
                        wgpu::Color::TRANSPARENT,
                        scratch_cursor,
                    );
                    let source = if let Some(sigma) = blur_sigma_scratch {
                        let blurred = gaussian_blur.blur(
                            device,
                            queue,
                            &scratch_tex,
                            *scratch_size,
                            GaussianBlurSpec {
                                sigma_x: *sigma,
                                sigma_y: *sigma,
                                edge_mode: 0,
                            },
                        );
                        let blit = self.create_blit_resource_for_texture(
                            device,
                            blurred,
                            SOURCE_KIND_PREMUL_SRGB,
                        );
                        let eph_idx = ephemeral_blits.len();
                        ephemeral_blits.push(blit);
                        RetainedBlitSource::Ephemeral {
                            index: eph_idx,
                            nearest: false,
                        }
                    } else {
                        RetainedBlitSource::ScratchPool {
                            index: slot_idx,
                            nearest: false,
                        }
                    };
                    flat_ops.push(RetainedBlitOp {
                        source,
                        pipeline: *pipeline,
                        opaque_src: *opaque_src,
                        tex_width: scratch_size.width.get(),
                        tex_height: scratch_size.height.get(),
                        quad_px: *quad_px,
                        device_to_image: *device_to_image,
                        scissor: *scissor,
                        alpha: *alpha,
                        clip_rect: *clip_rect,
                        clip_radii: *clip_radii,
                        clip_rect2: *clip_rect2,
                        clip_radii2: *clip_radii2,
                    });
                }
            }
        }
        self.render_retained_draws(
            device,
            queue,
            retained_layers,
            cached_images,
            &ephemeral_blits,
            &flat_ops,
            target,
            target_size,
            load,
        );
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn render_retained_draws(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        retained_layers: &RetainedLayerTree,
        cached_images: &CachedImageCache,
        ephemeral_blits: &[CachedImageBlit],
        items: &[RetainedBlitOp],
        target: &wgpu::Texture,
        target_size: RenderSize,
        load: wgpu::LoadOp<wgpu::Color>,
    ) {
        let draws = self.build_retained_draw_batches(items, target_size);
        let total_vertices = self.vertices_scratch.len();
        if total_vertices > 0 {
            self.ensure_vertex_buffer(device, total_vertices);
            let vbuf = &self
                .vertex_buffer
                .as_ref()
                .expect("external blit vertex buffer allocated")
                .0;
            queue.write_buffer(vbuf, 0, bytemuck::cast_slice(&self.vertices_scratch));
        }

        let dst_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel retained direct blit encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel retained direct blit pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if total_vertices > 0 {
                let vbuf = &self
                    .vertex_buffer
                    .as_ref()
                    .expect("external blit vertex buffer present")
                    .0;
                pass.set_vertex_buffer(0, vbuf.slice(..));
                let mut active_pipeline: Option<RetainedBlitPipeline> = None;
                let mut active_scissor: Option<ScissorRect> = None;
                for draw in &draws {
                    if active_pipeline != Some(draw.pipeline) {
                        pass.set_pipeline(self.retained_pipeline(draw.pipeline));
                        active_pipeline = Some(draw.pipeline);
                    }
                    if active_scissor != Some(draw.scissor) {
                        pass.set_scissor_rect(
                            draw.scissor.x,
                            draw.scissor.y,
                            draw.scissor.width,
                            draw.scissor.height,
                        );
                        active_scissor = Some(draw.scissor);
                    }
                    let bg = match draw.source {
                        RetainedBlitSource::RetainedLayer { layer_id, nearest } => {
                            let entry = retained_layers
                                .nodes
                                .get(&layer_id)
                                .and_then(|node| node.cached_blit.as_ref())
                                .expect("retained layer cached blit present");
                            if nearest {
                                &entry.bg_nearest
                            } else {
                                &entry.bg_linear
                            }
                        }
                        RetainedBlitSource::CachedImage { image_id, nearest } => {
                            let entry = cached_images
                                .get_blit(image_id)
                                .expect("cached image blit source present");
                            if nearest {
                                &entry.bg_nearest
                            } else {
                                &entry.bg_linear
                            }
                        }
                        RetainedBlitSource::ScratchPool { index, nearest } => {
                            let entry = &self.retained_scratch_pool[index];
                            if nearest {
                                &entry.bg_nearest
                            } else {
                                &entry.bg_linear
                            }
                        }
                        RetainedBlitSource::Ephemeral { index, nearest } => {
                            let entry = &ephemeral_blits[index];
                            if nearest {
                                &entry.bg_nearest
                            } else {
                                &entry.bg_linear
                            }
                        }
                        RetainedBlitSource::SolidBlack => &self.solid_black_bg,
                    };
                    pass.set_bind_group(0, bg, &[]);
                    pass.draw(
                        draw.vertex_start..draw.vertex_start + draw.vertex_count,
                        0..1,
                    );
                }
            }
        }
        queue.submit([encoder.finish()]);
    }

    fn clear_cache(&mut self) {
        self.cache.clear();
        self.retained_scratch_pool.clear();
    }

    fn evict_raw_handle(&mut self, raw_handle: usize) {
        let matching: Vec<ExternalBlitCacheKey> = self
            .cache
            .iter()
            .filter_map(|(key, _)| (key.0 == raw_handle).then_some(*key))
            .collect();
        for key in matching {
            self.cache.pop(&key);
        }
    }

    fn ensure_vertex_buffer(
        &mut self,
        device: &wgpu::Device,
        vertex_count: usize,
    ) -> &wgpu::Buffer {
        let needs_alloc = self
            .vertex_buffer
            .as_ref()
            .is_none_or(|(_, cap)| *cap < vertex_count);
        if needs_alloc {
            let cap = vertex_count.next_power_of_two().max(256);
            let byte_size = (cap * std::mem::size_of::<ExternalBlitVertex>()) as u64;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Monel external blit vertex buffer"),
                size: byte_size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vertex_buffer = Some((buffer, cap));
        }
        &self
            .vertex_buffer
            .as_ref()
            .expect("external blit vertex buffer allocated")
            .0
    }

    fn resolve_source(
        &mut self,
        device: &wgpu::Device,
        image: &ExternalImage,
        nearest: bool,
    ) -> ResolvedBlitSource {
        if let Some((ptr, surface_id)) = image.native_handle.cache_key() {
            let key = (
                ptr,
                surface_id,
                image.width.get(),
                image.height.get(),
                image.format,
            );
            if self.cache.get(&key).is_none() {
                let texture = import_external_image(device, image);
                let view = texture
                    .texture()
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let bg_linear = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Monel external blit linear bind group"),
                    layout: &self.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                    ],
                });
                let bg_nearest = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Monel external blit nearest bind group"),
                    layout: &self.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                        },
                    ],
                });
                self.cache.put(
                    key,
                    CachedBlitSource {
                        _texture: texture,
                        bg_linear,
                        bg_nearest,
                    },
                );
            }
            return ResolvedBlitSource::CachedExternal { key, nearest };
        }

        let texture = import_external_image(device, image);
        let view = texture
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = if nearest {
            &self.nearest_sampler
        } else {
            &self.linear_sampler
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel external blit ephemeral bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        ResolvedBlitSource::Ephemeral {
            _texture: texture,
            bind_group,
        }
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_truncation
    )]
    fn render_draws(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cached_images: &CachedImageCache,
        items: &[ExternalBlitOp<'_>],
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        output_space: ColorSpace,
        load_op: wgpu::LoadOp<wgpu::Color>,
    ) {
        let inv_w = 1.0 / f64::from(target_size.width.get());
        let inv_h = 1.0 / f64::from(target_size.height.get());
        self.vertices_scratch.clear();
        self.vertices_scratch.reserve(items.len() * 6);
        let mut draws: Vec<ExternalBlitDraw> = Vec::with_capacity(items.len());

        for item in items {
            let (img_w, img_h, opaque_src, source) = match item.source {
                BlitSource::External(image) => (
                    f64::from(image.width.get()),
                    f64::from(image.height.get()),
                    if image.format.is_opaque() { 1.0 } else { 0.0 },
                    self.resolve_source(device, image, item.nearest),
                ),
                BlitSource::Cached {
                    image_id,
                    width,
                    height,
                } => (
                    f64::from(width),
                    f64::from(height),
                    0.0,
                    ResolvedBlitSource::CachedImage {
                        image_id,
                        nearest: item.nearest,
                    },
                ),
            };
            let inv_img_w = 1.0 / img_w;
            let inv_img_h = 1.0 / img_h;
            let make_vertex = |p: Point| {
                let src = item.device_to_image * p;
                ExternalBlitVertex {
                    pos_ndc: [
                        (p.x * inv_w * 2.0 - 1.0) as f32,
                        (1.0 - p.y * inv_h * 2.0) as f32,
                    ],
                    uv: [(src.x * inv_img_w) as f32, (src.y * inv_img_h) as f32],
                    params: [item.alpha, opaque_src],
                    clip_rect: [0.0; 4],
                    clip_radii: [0.0; 4],
                    clip_rect2: [0.0; 4],
                    clip_radii2: [0.0; 4],
                }
            };
            let v00 = make_vertex(item.quad_px[0]);
            let v10 = make_vertex(item.quad_px[1]);
            let v01 = make_vertex(item.quad_px[2]);
            let v11 = make_vertex(item.quad_px[3]);
            let vertex_start = self.vertices_scratch.len() as u32;
            self.vertices_scratch
                .extend_from_slice(&[v00, v10, v01, v10, v11, v01]);

            let merged = if let Some(last) = draws.last_mut()
                && last.scissor == item.scissor
                && last.replace == item.replace
            {
                match (&last.source, &source) {
                    (
                        ResolvedBlitSource::CachedExternal {
                            key: prev_key,
                            nearest: prev_nearest,
                        },
                        ResolvedBlitSource::CachedExternal {
                            key: cur_key,
                            nearest: cur_nearest,
                        },
                    ) if prev_key == cur_key && prev_nearest == cur_nearest => {
                        last.vertex_count += 6;
                        true
                    }
                    (
                        ResolvedBlitSource::CachedImage {
                            image_id: prev_id,
                            nearest: prev_nearest,
                        },
                        ResolvedBlitSource::CachedImage {
                            image_id: cur_id,
                            nearest: cur_nearest,
                        },
                    ) if prev_id == cur_id && prev_nearest == cur_nearest => {
                        last.vertex_count += 6;
                        true
                    }
                    _ => false,
                }
            } else {
                false
            };
            if !merged {
                draws.push(ExternalBlitDraw {
                    vertex_start,
                    vertex_count: 6,
                    scissor: item.scissor,
                    replace: item.replace,
                    source,
                });
            }
        }

        let total_vertices = self.vertices_scratch.len();
        if total_vertices > 0 {
            self.ensure_vertex_buffer(device, total_vertices);
            let vbuf = &self
                .vertex_buffer
                .as_ref()
                .expect("external blit vertex buffer allocated")
                .0;
            queue.write_buffer(vbuf, 0, bytemuck::cast_slice(&self.vertices_scratch));
        }

        let is_p3 = matches!(output_space, ColorSpace::DisplayP3);
        let blend_pipeline = match (target_format, is_p3) {
            (PixelFormat::Bgra8, false) => &self.bgra_blend,
            (PixelFormat::Bgrx8, false) => &self.bgrx_blend,
            (PixelFormat::Rgba8, false) => &self.rgba_blend,
            (PixelFormat::Bgra8, true) => &self.bgra_blend_p3,
            (PixelFormat::Bgrx8, true) => &self.bgrx_blend_p3,
            (PixelFormat::Rgba8, true) => &self.rgba_blend_p3,
            _ => unreachable!("ExternalImageBlitter supports only Bgra8/Bgrx8/Rgba8"),
        };
        let replace_pipeline = match (target_format, is_p3) {
            (PixelFormat::Bgra8, false) => &self.bgra_replace,
            (PixelFormat::Bgrx8, false) => &self.bgrx_replace,
            (PixelFormat::Rgba8, false) => &self.rgba_replace,
            (PixelFormat::Bgra8, true) => &self.bgra_replace_p3,
            (PixelFormat::Bgrx8, true) => &self.bgrx_replace_p3,
            (PixelFormat::Rgba8, true) => &self.rgba_replace_p3,
            _ => unreachable!("ExternalImageBlitter supports only Bgra8/Bgrx8/Rgba8"),
        };
        let dst_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel external blit encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel external blit pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if total_vertices > 0 {
                let vbuf = &self
                    .vertex_buffer
                    .as_ref()
                    .expect("external blit vertex buffer present")
                    .0;
                let mut active_replace: Option<bool> = None;
                pass.set_vertex_buffer(0, vbuf.slice(..));
                let mut active_scissor: Option<ScissorRect> = None;
                for draw in &draws {
                    if active_replace != Some(draw.replace) {
                        pass.set_pipeline(if draw.replace {
                            replace_pipeline
                        } else {
                            blend_pipeline
                        });
                        active_replace = Some(draw.replace);
                    }
                    if active_scissor != Some(draw.scissor) {
                        pass.set_scissor_rect(
                            draw.scissor.x,
                            draw.scissor.y,
                            draw.scissor.width,
                            draw.scissor.height,
                        );
                        active_scissor = Some(draw.scissor);
                    }
                    let bg = match &draw.source {
                        ResolvedBlitSource::CachedExternal { key, nearest } => {
                            let entry = self
                                .cache
                                .peek(key)
                                .expect("cached external blit source present");
                            if *nearest {
                                &entry.bg_nearest
                            } else {
                                &entry.bg_linear
                            }
                        }
                        ResolvedBlitSource::CachedImage { image_id, nearest } => {
                            let entry = cached_images
                                .get_blit(*image_id)
                                .expect("cached image blit source present");
                            if *nearest {
                                &entry.bg_nearest
                            } else {
                                &entry.bg_linear
                            }
                        }
                        ResolvedBlitSource::Ephemeral { bind_group, .. } => bind_group,
                    };
                    pass.set_bind_group(0, bg, &[]);
                    pass.draw(
                        draw.vertex_start..draw.vertex_start + draw.vertex_count,
                        0..1,
                    );
                }
            }
        }
        queue.submit([encoder.finish()]);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AnalyticViewportUniform {
    inv_size: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AnalyticPrimInstance {
    center: [f32; 2],
    geom: [f32; 4],
    color: [u8; 4],
    kind: u32,
    extra_packed: [u32; 2],
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn pack_unorm8x4(c: [f32; 4]) -> [u8; 4] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

#[inline]
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | u16::from(frac != 0);
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - half_exp);
        return sign | (((mant + 0x0000_1000) >> 13) as u16);
    }
    let rounded = (frac + 0x0000_1000) >> 13;
    if rounded >= 0x0400 {
        return sign | (((half_exp + 1) as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded as u16)
}

#[inline]
fn pack_f16_pair(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16_bits(a)) | (u32::from(f32_to_f16_bits(b)) << 16)
}

struct AnalyticPrimitiveBlitter {
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    bgra_blend: wgpu::RenderPipeline,
    bgrx_blend: wgpu::RenderPipeline,
    rgba_blend: wgpu::RenderPipeline,
    instance_buffer: Option<(wgpu::Buffer, usize)>,
}

impl AnalyticPrimitiveBlitter {
    #[allow(clippy::too_many_lines)]
    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel analytic primitive layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel analytic primitive pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel analytic primitive shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/analytic_arc.wgsl").into()),
        });
        let instance_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 8,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Unorm8x4,
                offset: 24,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 28,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32x2,
                offset: 32,
                shader_location: 4,
            },
        ];
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<AnalyticPrimInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &instance_attrs,
        };
        let make = |label: &str, format: wgpu::TextureFormat, blend: wgpu::BlendState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(instance_layout.clone())],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_premul"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Monel analytic primitive viewport uniform"),
            size: std::mem::size_of::<AnalyticViewportUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel analytic primitive viewport bind group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            uniform_buffer,
            bind_group,
            bgra_blend: make(
                "Monel analytic primitive BGRA",
                wgpu::TextureFormat::Bgra8Unorm,
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            bgrx_blend: make(
                "Monel analytic primitive BGRX",
                wgpu::TextureFormat::Bgra8Unorm,
                bgrx_alpha_blend_state(),
            ),
            rgba_blend: make(
                "Monel analytic primitive RGBA",
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            instance_buffer: None,
        }
    }

    fn ensure_instance_buffer(&mut self, device: &wgpu::Device, count: usize) -> &wgpu::Buffer {
        let needs_alloc = self
            .instance_buffer
            .as_ref()
            .is_none_or(|(_, cap)| *cap < count);
        if needs_alloc {
            let cap = count.next_power_of_two().max(256);
            let byte_size = (cap * std::mem::size_of::<AnalyticPrimInstance>()) as u64;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Monel analytic primitive instance buffer"),
                size: byte_size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instance_buffer = Some((buffer, cap));
        }
        &self
            .instance_buffer
            .as_ref()
            .expect("analytic primitive instance buffer allocated")
            .0
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    fn render_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[AnalyticPrimInstance],
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        load_op: wgpu::LoadOp<wgpu::Color>,
        scissor: ScissorRect,
    ) {
        let count = instances.len();
        if count > 0 {
            let uniform = AnalyticViewportUniform {
                inv_size: [
                    1.0 / target_size.width.get() as f32,
                    1.0 / target_size.height.get() as f32,
                ],
                _pad: [0.0, 0.0],
            };
            queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
            self.ensure_instance_buffer(device, count);
            let ibuf = &self
                .instance_buffer
                .as_ref()
                .expect("analytic primitive instance buffer allocated")
                .0;
            queue.write_buffer(ibuf, 0, bytemuck::cast_slice(instances));
        }

        let pipeline = match target_format {
            PixelFormat::Bgra8 => &self.bgra_blend,
            PixelFormat::Bgrx8 => &self.bgrx_blend,
            PixelFormat::Rgba8 => &self.rgba_blend,
            _ => unreachable!("AnalyticPrimitiveBlitter supports only Bgra8/Bgrx8/Rgba8"),
        };
        let dst_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel analytic primitive encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel analytic primitive pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if count > 0 {
                let ibuf = &self
                    .instance_buffer
                    .as_ref()
                    .expect("analytic primitive instance buffer present")
                    .0;
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, ibuf.slice(..));
                pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                pass.draw(0..6, 0..count as u32);
            }
        }
        queue.submit([encoder.finish()]);
    }
}

const PATH_MASK_ATLAS_COLS: u32 = 16;
const PATH_MASK_ATLAS_SLOTS: usize = (PATH_MASK_ATLAS_COLS * PATH_MASK_ATLAS_COLS) as usize;
const PATH_MASK_TILE_PX: u32 = 128;
const PATH_MASK_BORDER_PX: f64 = 2.0;
const PATH_MASK_INNER_PX: f64 = 124.0;
const PATH_MASK_ATLAS_PX: u32 = PATH_MASK_ATLAS_COLS * PATH_MASK_TILE_PX;
const PATH_MASK_MAX_ELEMENTS: usize = 96;
const PATH_MASK_MAX_DEVICE_EXTENT: f64 = 384.0;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PathMaskKey {
    fill_rule: u8,
    quantized: Vec<i32>,
}

struct PendingPathMaskDraw<'a> {
    key: PathMaskKey,
    path: &'a kurbo::BezPath,
    fill_rule: FillRule,
    bbox: Rect,
    origin_u: [f32; 4],
    v: [f32; 2],
    kxy: [f32; 2],
    kb: f32,
    c0: [u8; 4],
    c1: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PathMaskInstance {
    origin_u: [f32; 4],
    v_uv_min: [f32; 4],
    uv_size_kxy: [f32; 4],
    kb_pad: [f32; 2],
    c0: [u8; 4],
    c1: [u8; 4],
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn path_mask_slot_uv(slot: usize) -> ([f32; 2], [f32; 2]) {
    let col = (slot as u32) % PATH_MASK_ATLAS_COLS;
    let row = (slot as u32) / PATH_MASK_ATLAS_COLS;
    let inv = 1.0 / (PATH_MASK_ATLAS_PX as f32);
    let u0 = ((col * PATH_MASK_TILE_PX) as f32 + PATH_MASK_BORDER_PX as f32) * inv;
    let v0 = ((row * PATH_MASK_TILE_PX) as f32 + PATH_MASK_BORDER_PX as f32) * inv;
    let size = (PATH_MASK_INNER_PX as f32) * inv;
    ([u0, v0], [size, size])
}

fn normalize_path_to_mask_tile(path: &kurbo::BezPath, bbox: Rect) -> kurbo::BezPath {
    let sx = PATH_MASK_INNER_PX / bbox.width();
    let sy = PATH_MASK_INNER_PX / bbox.height();
    let mut out = kurbo::BezPath::with_capacity(path.elements().len());
    let map = |p: Point| -> Point {
        Point::new(
            PATH_MASK_BORDER_PX + (p.x - bbox.x0) * sx,
            PATH_MASK_BORDER_PX + (p.y - bbox.y0) * sy,
        )
    };
    for el in path.elements() {
        match *el {
            PathEl::MoveTo(p) => out.move_to(map(p)),
            PathEl::LineTo(p) => out.line_to(map(p)),
            PathEl::QuadTo(c, p) => out.quad_to(map(c), map(p)),
            PathEl::CurveTo(c1, c2, p) => out.curve_to(map(c1), map(c2), map(p)),
            PathEl::ClosePath => out.close_path(),
        }
    }
    out
}

#[allow(clippy::cast_possible_truncation)]
fn canonicalize_path_mask(path: &kurbo::BezPath, fill_rule: FillRule, bbox: Rect) -> PathMaskKey {
    let els = path.elements();
    let inv_w = 8192.0 / bbox.width();
    let inv_h = 8192.0 / bbox.height();
    let mut quantized = Vec::with_capacity(els.len() * 3);
    let push_pt = |out: &mut Vec<i32>, p: Point| {
        out.push(((p.x - bbox.x0) * inv_w).round() as i32);
        out.push(((p.y - bbox.y0) * inv_h).round() as i32);
    };
    for el in els {
        match *el {
            PathEl::MoveTo(p) => {
                quantized.push(1);
                push_pt(&mut quantized, p);
            }
            PathEl::LineTo(p) => {
                quantized.push(2);
                push_pt(&mut quantized, p);
            }
            PathEl::QuadTo(c, p) => {
                quantized.push(3);
                push_pt(&mut quantized, c);
                push_pt(&mut quantized, p);
            }
            PathEl::CurveTo(c1, c2, p) => {
                quantized.push(4);
                push_pt(&mut quantized, c1);
                push_pt(&mut quantized, c2);
                push_pt(&mut quantized, p);
            }
            PathEl::ClosePath => quantized.push(5),
        }
    }
    PathMaskKey {
        fill_rule: u8::from(matches!(fill_rule, FillRule::EvenOdd)),
        quantized,
    }
}

fn is_path_mask_paint(paint: &Paint) -> bool {
    let mut cur = paint;
    loop {
        match cur {
            Paint::Solid(_) => return true,
            Paint::Linear(grad) => {
                return matches!(grad.extend, cherenkov::Extend::Pad)
                    && grad.stops.len() == 2
                    && matches!(grad.interpolation, cherenkov::Interpolation::SrgbEncoded);
            }
            Paint::Transformed(tp) => cur = &tp.paint,
            _ => return false,
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]
fn try_append_path_mask_fill<'a>(
    path: &'a kurbo::BezPath,
    fill_rule: FillRule,
    path_to_device: Affine,
    paint_space_to_path: Affine,
    paint: &Paint,
    active_alpha: f32,
    output_space: ColorSpace,
    out: &mut Vec<PendingPathMaskDraw<'a>>,
) -> bool {
    let els = path.elements();
    if els.len() < 3 || els.len() > PATH_MASK_MAX_ELEMENTS {
        return false;
    }
    // Fast bbox without cloning `path`.
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut push_bb = |p: Point| {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    };
    for el in els {
        match *el {
            PathEl::MoveTo(p) | PathEl::LineTo(p) => push_bb(p),
            PathEl::QuadTo(c, p) => {
                push_bb(c);
                push_bb(p);
            }
            PathEl::CurveTo(c1, c2, p) => {
                push_bb(c1);
                push_bb(c2);
                push_bb(p);
            }
            PathEl::ClosePath => {}
        }
    }
    if !min_x.is_finite() {
        return false;
    }
    let bbox = Rect::new(min_x, min_y, max_x, max_y);
    let bw = bbox.width();
    let bh = bbox.height();
    if !bw.is_finite() || !bh.is_finite() || bw <= 1e-4 || bh <= 1e-4 {
        return false;
    }

    let p00 = path_to_device * Point::new(bbox.x0, bbox.y0);
    let p10 = path_to_device * Point::new(bbox.x1, bbox.y0);
    let p01 = path_to_device * Point::new(bbox.x0, bbox.y1);
    let u = Vec2::new(p10.x - p00.x, p10.y - p00.y);
    let v = Vec2::new(p01.x - p00.x, p01.y - p00.y);
    let u_len = fast_hypot(u.x, u.y);
    let v_len = fast_hypot(v.x, v.y);
    if !u_len.is_finite()
        || !v_len.is_finite()
        || u_len > PATH_MASK_MAX_DEVICE_EXTENT
        || v_len > PATH_MASK_MAX_DEVICE_EXTENT
    {
        return false;
    }
    if u_len <= 1e-4 || v_len <= 1e-4 {
        return true;
    }

    let mut grad_to_path = paint_space_to_path;
    let mut cur_paint = paint;
    let (kxy, kb, c0, c1) = loop {
        match cur_paint {
            Paint::Solid(working) => {
                let col = pack_unorm8x4(scale_premul_alpha(
                    working_to_premul_target(*working, output_space),
                    active_alpha,
                ));
                break ([0.0f32, 0.0f32], 0.0f32, col, col);
            }
            Paint::Linear(grad) => {
                if !matches!(grad.extend, cherenkov::Extend::Pad)
                    || grad.stops.len() != 2
                    || !matches!(grad.interpolation, cherenkov::Interpolation::SrgbEncoded)
                {
                    return false;
                }
                let s0 = grad.stops[0];
                let s1 = grad.stops[1];
                let col0 = pack_unorm8x4(scale_premul_alpha(
                    working_to_premul_target(s0.color, output_space),
                    active_alpha,
                ));
                let col1 = pack_unorm8x4(scale_premul_alpha(
                    working_to_premul_target(s1.color, output_space),
                    active_alpha,
                ));
                let ds = f64::from(s1.offset - s0.offset);
                if ds.abs() <= 1e-6 {
                    break ([0.0, 0.0], 0.0, col0, col0);
                }
                let span = grad.end - grad.start;
                let g0 = Point::new(
                    grad.start.x + span.x * f64::from(s0.offset),
                    grad.start.y + span.y * f64::from(s0.offset),
                );
                let gd = Vec2::new(span.x * ds, span.y * ds);
                let len2 = gd.x * gd.x + gd.y * gd.y;
                if !len2.is_finite() || len2 <= 1e-12 {
                    break ([0.0, 0.0], 0.0, col0, col0);
                }
                let inv_len2 = 1.0 / len2;
                let d_vec = Vec2::new(gd.x * inv_len2, gd.y * inv_len2);
                let det = grad_to_path.determinant();
                if !det.is_finite() || det.abs() <= 1e-12 {
                    return false;
                }
                let local_to_path = Affine::new([bw, 0.0, 0.0, bh, bbox.x0, bbox.y0]);
                let local_to_grad = grad_to_path.inverse() * local_to_path;
                let m = local_to_grad.as_coeffs();
                let kx = (d_vec.x * m[0] + d_vec.y * m[1]) as f32;
                let ky = (d_vec.x * m[2] + d_vec.y * m[3]) as f32;
                let kb = (d_vec.x * (m[4] - g0.x) + d_vec.y * (m[5] - g0.y)) as f32;
                break ([kx, ky], kb, col0, col1);
            }
            Paint::Transformed(tp) => {
                grad_to_path *= tp.transform;
                cur_paint = &tp.paint;
            }
            _ => return false,
        }
    };

    let key = canonicalize_path_mask(path, fill_rule, bbox);
    out.push(PendingPathMaskDraw {
        key,
        path,
        fill_rule,
        bbox,
        origin_u: [p00.x as f32, p00.y as f32, u.x as f32, u.y as f32],
        v: [v.x as f32, v.y as f32],
        kxy,
        kb,
        c0,
        c1,
    });
    true
}

struct PathMaskBlitter {
    atlas_texture: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    bgra_blend: wgpu::RenderPipeline,
    bgrx_blend: wgpu::RenderPipeline,
    rgba_blend: wgpu::RenderPipeline,
    copy_bgl: wgpu::BindGroupLayout,
    copy_pipeline: wgpu::RenderPipeline,
    instance_buffer: Option<(wgpu::Buffer, usize)>,
    cache: HashMap<PathMaskKey, usize>,
    slot_keys: [Option<PathMaskKey>; PATH_MASK_ATLAS_SLOTS],
    next_slot: usize,
}

impl PathMaskBlitter {
    #[allow(clippy::too_many_lines)]
    fn new(device: &wgpu::Device) -> Self {
        let atlas_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Monel canonical path mask atlas"),
            size: wgpu::Extent3d {
                width: PATH_MASK_ATLAS_PX,
                height: PATH_MASK_ATLAS_PX,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let atlas_view = atlas_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Monel path mask linear sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Monel path mask viewport uniform"),
            contents: bytemuck::bytes_of(&AnalyticViewportUniform {
                inv_size: [1.0, 1.0],
                _pad: [0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel path mask layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel path mask bind group"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel path mask pipeline layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Monel path mask shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/path_mask.wgsl").into()),
        });
        let instance_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 48,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Unorm8x4,
                offset: 56,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Unorm8x4,
                offset: 60,
                shader_location: 5,
            },
        ];
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PathMaskInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &instance_attrs,
        };
        let make = |label: &str, format: wgpu::TextureFormat, blend: wgpu::BlendState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(instance_layout.clone())],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_premul"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let bgrx_blend_state = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let copy_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel path mask copy layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let copy_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Monel path mask copy pipeline layout"),
            bind_group_layouts: &[Some(&copy_bgl)],
            immediate_size: 0,
        });
        let copy_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Monel path mask alpha copy"),
            layout: Some(&copy_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_copy"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_copy_alpha"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R8Unorm,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            atlas_texture,
            atlas_view,
            uniform_buffer,
            bind_group,
            bgra_blend: make(
                "Monel path mask BGRA",
                wgpu::TextureFormat::Bgra8Unorm,
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            bgrx_blend: make(
                "Monel path mask BGRX",
                wgpu::TextureFormat::Bgra8Unorm,
                bgrx_blend_state,
            ),
            rgba_blend: make(
                "Monel path mask RGBA",
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            copy_bgl,
            copy_pipeline,
            instance_buffer: None,
            cache: HashMap::new(),
            slot_keys: std::array::from_fn(|_| None),
            next_slot: 0,
        }
    }

    fn lookup(&self, key: &PathMaskKey) -> Option<usize> {
        self.cache.get(key).copied()
    }

    fn allocate_slot(
        &mut self,
        key: PathMaskKey,
        pinned: &mut [bool; PATH_MASK_ATLAS_SLOTS],
    ) -> usize {
        let start = self.next_slot % PATH_MASK_ATLAS_SLOTS;
        let slot = (0..PATH_MASK_ATLAS_SLOTS)
            .map(|offset| (start + offset) % PATH_MASK_ATLAS_SLOTS)
            .find(|&candidate| !pinned[candidate])
            .expect("path mask chunk distinct keys exceed atlas slot capacity");
        self.next_slot = (slot + 1) % PATH_MASK_ATLAS_SLOTS;
        pinned[slot] = true;
        if let Some(old_key) = self.slot_keys[slot].take() {
            self.cache.remove(&old_key);
        }
        self.cache.insert(key.clone(), slot);
        self.slot_keys[slot] = Some(key);
        slot
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn copy_rendered_alpha_into_slot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rendered: &wgpu::Texture,
        slot: usize,
    ) {
        let col = (slot as u32) % PATH_MASK_ATLAS_COLS;
        let row = (slot as u32) / PATH_MASK_ATLAS_COLS;
        let x = col * PATH_MASK_TILE_PX;
        let y = row * PATH_MASK_TILE_PX;
        let src_view = rendered.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel path mask copy bind group"),
            layout: &self.copy_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&src_view),
            }],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel path mask copy encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel path mask copy pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.atlas_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.copy_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.set_viewport(
                x as f32,
                y as f32,
                PATH_MASK_TILE_PX as f32,
                PATH_MASK_TILE_PX as f32,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(x, y, PATH_MASK_TILE_PX, PATH_MASK_TILE_PX);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        let _ = &self.atlas_texture;
    }

    fn ensure_instance_buffer(&mut self, device: &wgpu::Device, needed: usize) -> &wgpu::Buffer {
        let realloc = self
            .instance_buffer
            .as_ref()
            .is_none_or(|(_, cap)| *cap < needed);
        if realloc {
            let cap = needed.next_power_of_two().max(256);
            let byte_size = (cap * std::mem::size_of::<PathMaskInstance>()) as u64;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Monel path mask instance buffer"),
                size: byte_size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instance_buffer = Some((buffer, cap));
        }
        &self.instance_buffer.as_ref().expect("instance buffer").0
    }

    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    fn render_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[PathMaskInstance],
        target: &wgpu::Texture,
        target_size: RenderSize,
        target_format: PixelFormat,
        load_op: wgpu::LoadOp<wgpu::Color>,
        scissor: ScissorRect,
    ) {
        let uniform = AnalyticViewportUniform {
            inv_size: [
                1.0 / (target_size.width.get() as f32),
                1.0 / (target_size.height.get() as f32),
            ],
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
        if !instances.is_empty() {
            let bytes = bytemuck::cast_slice(instances);
            let buf = self.ensure_instance_buffer(device, instances.len());
            queue.write_buffer(buf, 0, bytes);
        }
        let pipeline = match target_format {
            PixelFormat::Bgra8 => &self.bgra_blend,
            PixelFormat::Bgrx8 => &self.bgrx_blend,
            PixelFormat::Rgba8 => &self.rgba_blend,
            _ => unreachable!("PathMaskBlitter supports only Bgra8/Bgrx8/Rgba8 targets"),
        };
        let dst_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel path mask encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel path mask pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
            if !instances.is_empty() {
                let buf = &self.instance_buffer.as_ref().expect("instance buffer").0;
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(
                    0..6,
                    0..u32::try_from(instances.len()).expect("instance count"),
                );
            }
        }
        queue.submit([encoder.finish()]);
    }
}

enum DirectChunk<'a> {
    Analytic(std::ops::Range<usize>, ScissorRect),
    PathMasks(std::ops::Range<usize>, ScissorRect),
    ExternalImages(Vec<ExternalBlitOp<'a>>),
    Cherenkov(Vec<SceneOp>),
}

struct DirectSrgbPlan<'a> {
    load_op: wgpu::LoadOp<wgpu::Color>,
    scissor: ScissorRect,
    chunks: Vec<DirectChunk<'a>>,
}

#[inline]
fn fast_hypot(dx: f64, dy: f64) -> f64 {
    (dx * dx + dy * dy).sqrt()
}

#[allow(clippy::cast_possible_truncation)]
fn push_line_segment_instance(
    p0: Point,
    p1: Point,
    half_width: f64,
    kind: u32,
    color: [u8; 4],
    out: &mut Vec<AnalyticPrimInstance>,
) -> Option<(f64, f64)> {
    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    let len = fast_hypot(dx, dy);
    if len <= 1e-6 {
        return None;
    }
    let inv_len = 1.0 / len;
    let dir = (dx * inv_len, dy * inv_len);
    out.push(AnalyticPrimInstance {
        center: [p0.x.midpoint(p1.x) as f32, p0.y.midpoint(p1.y) as f32],
        geom: [
            (len * 0.5) as f32,
            half_width as f32,
            dir.0 as f32,
            dir.1 as f32,
        ],
        color,
        kind,
        extra_packed: [0, 0],
    });
    Some(dir)
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn push_join_instance(
    vertex: Point,
    prev_dir: (f64, f64),
    next_dir: (f64, f64),
    half_width: f64,
    join: Join,
    seg_kind: u32,
    smooth_interior: bool,
    color: [u8; 4],
    out: &mut Vec<AnalyticPrimInstance>,
) {
    let dot = prev_dir.0 * next_dir.0 + prev_dir.1 * next_dir.1;
    if dot > 0.9999 {
        return;
    }
    match join {
        Join::Round => {
            // Round-capped segments already cover the vertex with a full circle,
            // and smooth flattened Bezier chords with angle < 10 deg have a
            // sub-0.02px outer gap.
            if seg_kind == 3 || (smooth_interior && dot > 0.985) {
                return;
            }
            out.push(AnalyticPrimInstance {
                center: [vertex.x as f32, vertex.y as f32],
                geom: [0.0, half_width as f32, 1.0, 0.0],
                color,
                kind: 3,
                extra_packed: [0, 0],
            });
        }
        Join::Bevel => {
            if seg_kind == 3 {
                return;
            }
            let cross = prev_dir.0 * next_dir.1 - prev_dir.1 * next_dir.0;
            if cross.abs() <= 1e-5 {
                return;
            }
            let sign = if cross > 0.0 { 1.0 } else { -1.0 };
            let e1x = sign * prev_dir.1 * half_width;
            let e1y = -sign * prev_dir.0 * half_width;
            let e2x = sign * next_dir.1 * half_width;
            let e2y = -sign * next_dir.0 * half_width;
            out.push(AnalyticPrimInstance {
                center: [vertex.x as f32, vertex.y as f32],
                geom: [e1x as f32, e1y as f32, e2x as f32, e2y as f32],
                color,
                kind: 5,
                extra_packed: [0, 0],
            });
        }
        Join::Miter => {}
    }
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
fn append_opaque_stroked_path_instances(
    path: &kurbo::BezPath,
    total_tf: Affine,
    stroke: &Stroke,
    working: WorkingColor,
    active_alpha: f32,
    output_space: ColorSpace,
    out: &mut Vec<AnalyticPrimInstance>,
) -> bool {
    if !stroke.dash_pattern.is_empty()
        || stroke.start_cap != stroke.end_cap
        || !matches!(stroke.start_cap, Cap::Butt | Cap::Round)
        || !matches!(stroke.join, Join::Bevel | Join::Round)
        || (working.components[3] * active_alpha) < 1.0 - 1e-6
    {
        return false;
    }
    let is_identity = total_tf == Affine::IDENTITY;
    let scale = if is_identity {
        1.0
    } else {
        let Some((s, _)) = similarity_transform_scale_rotation(total_tf) else {
            return false;
        };
        s
    };
    let half_width = 0.5 * stroke.width * scale;
    if !half_width.is_finite() || half_width <= 0.0 {
        return true;
    }
    let color = pack_unorm8x4(working_to_premul_target(working, output_space));
    let seg_kind = match stroke.start_cap {
        Cap::Butt => 2u32,
        Cap::Round => 3u32,
        Cap::Square => return false,
    };

    let mut subpath_start: Option<Point> = None;
    let mut cur: Option<Point> = None;
    let mut prev_dir: Option<(f64, f64)> = None;
    let mut first_dir: Option<(f64, f64)> = None;

    let xform = |p: Point| -> Point { if is_identity { p } else { total_tf * p } };

    let emit_chord = |a: Point,
                      b: Point,
                      join_at_a: Join,
                      smooth_interior: bool,
                      prev_dir: &mut Option<(f64, f64)>,
                      first_dir: &mut Option<(f64, f64)>,
                      out: &mut Vec<AnalyticPrimInstance>| {
        if let Some(dir) = push_line_segment_instance(a, b, half_width, seg_kind, color, out) {
            if let Some(pd) = *prev_dir {
                push_join_instance(
                    a,
                    pd,
                    dir,
                    half_width,
                    join_at_a,
                    seg_kind,
                    smooth_interior,
                    color,
                    out,
                );
            } else {
                *first_dir = Some(dir);
            }
            *prev_dir = Some(dir);
        }
    };

    for el in path.elements() {
        match *el {
            PathEl::MoveTo(p) => {
                let pt = xform(p);
                subpath_start = Some(pt);
                cur = Some(pt);
                prev_dir = None;
                first_dir = None;
            }
            PathEl::LineTo(p) => {
                let next = xform(p);
                if let Some(a) = cur {
                    emit_chord(
                        a,
                        next,
                        stroke.join,
                        false,
                        &mut prev_dir,
                        &mut first_dir,
                        out,
                    );
                } else {
                    subpath_start = Some(next);
                }
                cur = Some(next);
            }
            PathEl::QuadTo(c, p) => {
                let Some(p0) = cur else {
                    let pt = xform(p);
                    subpath_start = Some(pt);
                    cur = Some(pt);
                    continue;
                };
                let p1 = xform(c);
                let p2 = xform(p);
                // Wang's formula for quadratic Bezier flatness <= 0.4 px.
                let ex = p0.x - 2.0 * p1.x + p2.x;
                let ey = p0.y - 2.0 * p1.y + p2.y;
                let err = fast_hypot(ex, ey);
                let steps = ((0.75 * err / 0.4).sqrt().ceil() as usize).clamp(2, 14);
                let inv_steps = 1.0 / steps as f64;
                let mut a = p0;
                for k in 1..=steps {
                    let t = k as f64 * inv_steps;
                    let mt = 1.0 - t;
                    let b = Point::new(
                        mt * mt * p0.x + 2.0 * mt * t * p1.x + t * t * p2.x,
                        mt * mt * p0.y + 2.0 * mt * t * p1.y + t * t * p2.y,
                    );
                    let (join_kind, smooth) = if k == 1 {
                        (stroke.join, false)
                    } else {
                        (Join::Round, true)
                    };
                    emit_chord(a, b, join_kind, smooth, &mut prev_dir, &mut first_dir, out);
                    a = b;
                }
                cur = Some(p2);
            }
            PathEl::CurveTo(c1, c2, p) => {
                let Some(p0) = cur else {
                    let pt = xform(p);
                    subpath_start = Some(pt);
                    cur = Some(pt);
                    continue;
                };
                let p1 = xform(c1);
                let p2 = xform(c2);
                let p3 = xform(p);
                // Wang's formula for cubic Bezier flatness <= 0.4 px.
                let e1 = fast_hypot(p0.x - 2.0 * p1.x + p2.x, p0.y - 2.0 * p1.y + p2.y);
                let e2 = fast_hypot(p1.x - 2.0 * p2.x + p3.x, p1.y - 2.0 * p2.y + p3.y);
                let err = e1.max(e2);
                let steps = ((0.75 * err / 0.4).sqrt().ceil() as usize).clamp(2, 20);
                let inv_steps = 1.0 / steps as f64;
                let mut a = p0;
                for k in 1..=steps {
                    let t = k as f64 * inv_steps;
                    let mt = 1.0 - t;
                    let mt2 = mt * mt;
                    let t2 = t * t;
                    let b = Point::new(
                        mt2 * mt * p0.x
                            + 3.0 * mt2 * t * p1.x
                            + 3.0 * mt * t2 * p2.x
                            + t2 * t * p3.x,
                        mt2 * mt * p0.y
                            + 3.0 * mt2 * t * p1.y
                            + 3.0 * mt * t2 * p2.y
                            + t2 * t * p3.y,
                    );
                    let (join_kind, smooth) = if k == 1 {
                        (stroke.join, false)
                    } else {
                        (Join::Round, true)
                    };
                    emit_chord(a, b, join_kind, smooth, &mut prev_dir, &mut first_dir, out);
                    a = b;
                }
                cur = Some(p3);
            }
            PathEl::ClosePath => {
                if let (Some(a), Some(start)) = (cur, subpath_start) {
                    emit_chord(
                        a,
                        start,
                        stroke.join,
                        false,
                        &mut prev_dir,
                        &mut first_dir,
                        out,
                    );
                    if let (Some(pd), Some(fd)) = (prev_dir, first_dir) {
                        push_join_instance(
                            start,
                            pd,
                            fd,
                            half_width,
                            stroke.join,
                            seg_kind,
                            false,
                            color,
                            out,
                        );
                    }
                    cur = Some(start);
                    prev_dir = None;
                    first_dir = None;
                }
            }
        }
    }
    true
}

#[inline]
fn scale_premul_alpha(color: [f32; 4], alpha: f32) -> [f32; 4] {
    if (alpha - 1.0).abs() <= 1e-6 {
        color
    } else {
        [
            color[0] * alpha,
            color[1] * alpha,
            color[2] * alpha,
            color[3] * alpha,
        ]
    }
}

#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn try_append_analytic_op(
    op: &SceneOp,
    active_transform: Affine,
    active_alpha: f32,
    output_space: ColorSpace,
    out: &mut Vec<AnalyticPrimInstance>,
) -> bool {
    match op {
        SceneOp::CircularArc {
            center,
            radius,
            half_width,
            start_angle,
            sweep_angle,
            srgb,
            filled,
        } => {
            let (cx, cy, r, hw, sa) = if active_transform == Affine::IDENTITY {
                (*center, *radius, *half_width, *start_angle).into_tuple_five()
            } else {
                let Some((scale, rot)) = similarity_transform_scale_rotation(active_transform)
                else {
                    return false;
                };
                let p = active_transform * Point::new(f64::from(center.0), f64::from(center.1));
                (
                    p.x as f32,
                    p.y as f32,
                    (f64::from(*radius) * scale) as f32,
                    (f64::from(*half_width) * scale) as f32,
                    (f64::from(*start_angle) + rot) as f32,
                )
            };
            out.push(AnalyticPrimInstance {
                center: [cx, cy],
                geom: [r, hw, sa, *sweep_angle],
                color: pack_unorm8x4(scale_premul_alpha(
                    srgb_to_premul_target(*srgb, output_space),
                    active_alpha,
                )),
                kind: u32::from(*filled),
                extra_packed: [0, 0],
            });
            true
        }
        SceneOp::Stroke {
            shape: SceneShape::Line(line),
            transform,
            stroke,
            paint: Paint::Solid(working),
            blend: BlendMode::Normal,
        } => {
            if !stroke.dash_pattern.is_empty() || stroke.start_cap != stroke.end_cap {
                return false;
            }
            let total_tf = active_transform * *transform;
            let Some((scale, _)) = similarity_transform_scale_rotation(total_tf) else {
                return false;
            };
            let half_width = 0.5 * stroke.width * scale;
            if !half_width.is_finite() || half_width <= 0.0 {
                return true;
            }
            let p0 = total_tf * line.p0;
            let p1 = total_tf * line.p1;
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let len = fast_hypot(dx, dy);
            let kind = match stroke.start_cap {
                Cap::Butt => 2u32,
                Cap::Round => 3u32,
                Cap::Square => 4u32,
            };
            if len <= 1e-6 && kind == 2 {
                return true;
            }
            let (ax, ay) = if len > 1e-6 {
                (dx / len, dy / len)
            } else {
                (1.0, 0.0)
            };
            out.push(AnalyticPrimInstance {
                center: [p0.x.midpoint(p1.x) as f32, p0.y.midpoint(p1.y) as f32],
                geom: [(len * 0.5) as f32, half_width as f32, ax as f32, ay as f32],
                color: pack_unorm8x4(scale_premul_alpha(
                    working_to_premul_target(*working, output_space),
                    active_alpha,
                )),
                kind,
                extra_packed: [0, 0],
            });
            true
        }
        SceneOp::Stroke {
            shape: SceneShape::Path { path, .. },
            transform,
            stroke,
            paint: Paint::Solid(working),
            blend: BlendMode::Normal,
        } => append_opaque_stroked_path_instances(
            path,
            active_transform * *transform,
            stroke,
            *working,
            active_alpha,
            output_space,
            out,
        ),
        SceneOp::Fill {
            shape: SceneShape::Rect(rect),
            transform,
            paint: Paint::Solid(working),
            blend: BlendMode::Normal,
        } => {
            let total_tf = active_transform * *transform;
            let Some((scale, rot)) = similarity_transform_scale_rotation(total_tf) else {
                return false;
            };
            let r = rect.abs();
            let hw_x = 0.5 * r.width() * scale;
            let hw_y = 0.5 * r.height() * scale;
            if hw_x <= 0.0 || hw_y <= 0.0 {
                return true;
            }
            let c = total_tf * r.center();
            out.push(AnalyticPrimInstance {
                center: [c.x as f32, c.y as f32],
                geom: [hw_x as f32, hw_y as f32, rot.cos() as f32, rot.sin() as f32],
                color: pack_unorm8x4(scale_premul_alpha(
                    working_to_premul_target(*working, output_space),
                    active_alpha,
                )),
                kind: 2,
                extra_packed: [0, 0],
            });
            true
        }
        SceneOp::Fill {
            shape: SceneShape::RoundedRect(rr),
            transform,
            paint: Paint::Solid(working),
            blend: BlendMode::Normal,
        } => {
            let total_tf = active_transform * *transform;
            let Some((scale, rot)) = similarity_transform_scale_rotation(total_tf) else {
                return false;
            };
            let r = rr.rect().abs();
            let hw_x = 0.5 * r.width() * scale;
            let hw_y = 0.5 * r.height() * scale;
            if hw_x <= 0.0 || hw_y <= 0.0 {
                return true;
            }
            let max_r = hw_x.min(hw_y);
            let radii = rr.radii();
            let top_left = (radii.top_left * scale).clamp(0.0, max_r) as f32;
            let top_right = (radii.top_right * scale).clamp(0.0, max_r) as f32;
            let bottom_right = (radii.bottom_right * scale).clamp(0.0, max_r) as f32;
            let bottom_left = (radii.bottom_left * scale).clamp(0.0, max_r) as f32;
            let c = total_tf * r.center();
            out.push(AnalyticPrimInstance {
                center: [c.x as f32, c.y as f32],
                geom: [hw_x as f32, hw_y as f32, rot.cos() as f32, rot.sin() as f32],
                color: pack_unorm8x4(scale_premul_alpha(
                    working_to_premul_target(*working, output_space),
                    active_alpha,
                )),
                kind: 6,
                extra_packed: [
                    pack_f16_pair(top_right, bottom_right),
                    pack_f16_pair(top_left, bottom_left),
                ],
            });
            true
        }
        SceneOp::Fill {
            shape: SceneShape::Ellipse(ellipse),
            transform,
            paint: Paint::Solid(working),
            blend: BlendMode::Normal,
        } => {
            let radii = ellipse.radii();
            let rx = radii.x.abs();
            let ry = radii.y.abs();
            if (rx - ry).abs() > 1e-4 * rx.max(1.0) || rx <= 0.0 {
                return false;
            }
            let total_tf = active_transform * *transform;
            let Some((scale, _)) = similarity_transform_scale_rotation(total_tf) else {
                return false;
            };
            let c = total_tf * ellipse.center();
            out.push(AnalyticPrimInstance {
                center: [c.x as f32, c.y as f32],
                geom: [(rx * scale) as f32, 0.0, 0.0, std::f32::consts::TAU],
                color: pack_unorm8x4(scale_premul_alpha(
                    working_to_premul_target(*working, output_space),
                    active_alpha,
                )),
                kind: 1,
                extra_packed: [0, 0],
            });
            true
        }
        SceneOp::Stroke {
            shape: SceneShape::Ellipse(ellipse),
            transform,
            stroke,
            paint: Paint::Solid(working),
            blend: BlendMode::Normal,
        } => {
            if !stroke.dash_pattern.is_empty() {
                return false;
            }
            let radii = ellipse.radii();
            let rx = radii.x.abs();
            let ry = radii.y.abs();
            if (rx - ry).abs() > 1e-4 * rx.max(1.0) || rx <= 0.0 {
                return false;
            }
            let total_tf = active_transform * *transform;
            let Some((scale, _)) = similarity_transform_scale_rotation(total_tf) else {
                return false;
            };
            let radius = rx * scale;
            let half_width = 0.5 * stroke.width * scale;
            if !half_width.is_finite() || half_width <= 0.0 || half_width >= radius {
                return false;
            }
            let c = total_tf * ellipse.center();
            out.push(AnalyticPrimInstance {
                center: [c.x as f32, c.y as f32],
                geom: [radius as f32, half_width as f32, 0.0, std::f32::consts::TAU],
                color: pack_unorm8x4(scale_premul_alpha(
                    working_to_premul_target(*working, output_space),
                    active_alpha,
                )),
                kind: 0,
                extra_packed: [0, 0],
            });
            true
        }
        _ => false,
    }
}

fn extract_quad_points(shape: &SceneShape, transform: Affine) -> Option<[Point; 4]> {
    match shape {
        SceneShape::Rect(rect) => {
            let r = rect.abs();
            if r.width() <= 0.0 || r.height() <= 0.0 {
                return None;
            }
            Some([
                transform * Point::new(r.x0, r.y0),
                transform * Point::new(r.x1, r.y0),
                transform * Point::new(r.x0, r.y1),
                transform * Point::new(r.x1, r.y1),
            ])
        }
        SceneShape::Path { path, .. } => {
            let els = path.elements();
            if let [
                PathEl::MoveTo(p00),
                PathEl::LineTo(p10),
                PathEl::LineTo(p11),
                PathEl::LineTo(p01),
                PathEl::ClosePath,
            ] = els
            {
                Some([
                    transform * *p00,
                    transform * *p10,
                    transform * *p01,
                    transform * *p11,
                ])
            } else {
                None
            }
        }
        _ => None,
    }
}

#[allow(clippy::option_option)]
fn try_extract_external_blit(
    op: &SceneOp,
    active_transform: Affine,
    active_alpha: f32,
    clip_rect: Rect,
    plan_scissor: ScissorRect,
    target_rect: Rect,
) -> Option<Option<ExternalBlitOp<'_>>> {
    let SceneOp::ExternalImage {
        image,
        clip,
        image_to_device,
        src_rect,
        repeat_x,
        repeat_y,
        interpolation_quality,
        alpha,
        blend,
        ..
    } = op
    else {
        return None;
    };
    if *repeat_x
        || *repeat_y
        || *blend != SceneBlend::Native(BlendMode::Normal)
        || !matches!(
            image.format,
            PixelFormat::Bgra8 | PixelFormat::Bgrx8 | PixelFormat::Rgba8
        )
    {
        return None;
    }
    let img_w = f64::from(image.width.get());
    let img_h = f64::from(image.height.get());
    if src_rect.x0 > 0.01
        || src_rect.y0 > 0.01
        || src_rect.x1 < img_w - 0.01
        || src_rect.y1 < img_h - 0.01
    {
        return None;
    }
    let total_i2d = active_transform * *image_to_device;
    let det = total_i2d.determinant();
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    let (quad_px, scissor) =
        if let Some(dest_rect) = axis_aligned_device_rect(clip, active_transform) {
            let clipped = dest_rect.intersect(clip_rect);
            if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                return Some(None);
            }
            (
                [
                    Point::new(clipped.x0, clipped.y0),
                    Point::new(clipped.x1, clipped.y0),
                    Point::new(clipped.x0, clipped.y1),
                    Point::new(clipped.x1, clipped.y1),
                ],
                plan_scissor,
            )
        } else {
            let [p00, p10, p01, p11] = extract_quad_points(clip, active_transform)?;
            let bbox = Rect::new(
                p00.x.min(p10.x).min(p01.x).min(p11.x),
                p00.y.min(p10.y).min(p01.y).min(p11.y),
                p00.x.max(p10.x).max(p01.x).max(p11.x),
                p00.y.max(p10.y).max(p01.y).max(p11.y),
            );
            let inter = bbox.intersect(clip_rect);
            if inter.width() <= 0.0 || inter.height() <= 0.0 {
                return Some(None);
            }
            let scissor = if rect_contains_rect(clip_rect, bbox) {
                plan_scissor
            } else {
                exact_integer_scissor(clip_rect, target_rect)?
            };
            ([p00, p10, p01, p11], scissor)
        };
    Some(Some(ExternalBlitOp {
        source: BlitSource::External(image),
        quad_px,
        device_to_image: total_i2d.inverse(),
        scissor,
        alpha: *alpha * active_alpha,
        nearest: *interpolation_quality == 1,
        replace: false,
    }))
}

#[allow(clippy::option_option)]
fn try_extract_cached_image_blit<'a>(
    op: &'a SceneOp,
    active_transform: Affine,
    active_alpha: f32,
    clip_rect: Rect,
    plan_scissor: ScissorRect,
    target_rect: Rect,
    cached_images: &CachedImageCache,
) -> Option<Option<ExternalBlitOp<'a>>> {
    let SceneOp::CachedImage {
        source: CachedImageSource::Live(image_id),
        clip,
        image_to_device,
        extend_x,
        extend_y,
        sampling,
        alpha,
        blend,
    } = op
    else {
        return None;
    };
    if *blend != SceneBlend::Native(BlendMode::Normal)
        || !matches!(extend_x, cherenkov::Extend::Pad)
        || !matches!(extend_y, cherenkov::Extend::Pad)
    {
        return None;
    }
    let Some(blit_entry) = cached_images
        .get_blit(*image_id)
        .filter(|entry| entry.source_kind == SOURCE_KIND_PREMUL_SRGB)
    else {
        // Skip only genuinely evicted or over-budget cached images in place;
        // let never-registered IDs fall through to `validate_cached_images` and fail.
        if cached_images.was_evicted(*image_id) {
            tracing::warn!(
                image_id,
                "skipping CachedImage blit for LRU-evicted or over-budget image"
            );
            return Some(None);
        }
        return None;
    };
    let total_i2d = active_transform * *image_to_device;
    let det = total_i2d.determinant();
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    let (quad_px, scissor) =
        if let Some(dev_rect) = axis_aligned_device_rect(clip, active_transform) {
            let clipped = dev_rect.intersect(clip_rect);
            if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                return Some(None);
            }
            (
                [
                    Point::new(clipped.x0, clipped.y0),
                    Point::new(clipped.x1, clipped.y0),
                    Point::new(clipped.x0, clipped.y1),
                    Point::new(clipped.x1, clipped.y1),
                ],
                plan_scissor,
            )
        } else {
            let [p00, p10, p01, p11] = extract_quad_points(clip, active_transform)?;
            let bbox = Rect::new(
                p00.x.min(p10.x).min(p01.x).min(p11.x),
                p00.y.min(p10.y).min(p01.y).min(p11.y),
                p00.x.max(p10.x).max(p01.x).max(p11.x),
                p00.y.max(p10.y).max(p01.y).max(p11.y),
            );
            let inter = bbox.intersect(clip_rect);
            if inter.width() <= 0.0 || inter.height() <= 0.0 {
                return Some(None);
            }
            let scissor = if rect_contains_rect(clip_rect, bbox) {
                plan_scissor
            } else {
                exact_integer_scissor(clip_rect, target_rect)?
            };
            ([p00, p10, p01, p11], scissor)
        };
    Some(Some(ExternalBlitOp {
        source: BlitSource::Cached {
            image_id: *image_id,
            width: blit_entry.width,
            height: blit_entry.height,
        },
        quad_px,
        device_to_image: total_i2d.inverse(),
        scissor,
        alpha: *alpha * active_alpha,
        nearest: matches!(sampling, cherenkov::Sampling::Nearest),
        replace: false,
    }))
}

fn single_leaf_op(ops: &[SceneOp]) -> Option<&SceneOp> {
    if ops.len() != 1 {
        return None;
    }
    match &ops[0] {
        SceneOp::Transform { children, .. }
        | SceneOp::Clip { children, .. }
        | SceneOp::Group {
            blend: SceneBlend::Native(BlendMode::Normal),
            blur_sigma: None,
            children,
            ..
        } => single_leaf_op(children),
        leaf => Some(leaf),
    }
}

/// Zero-allocation pre-scan that rejects pure-Cherenkov scenes (like SVG Suits,
/// glyph-heavy Design, or HTML text tiles) before `extract_direct_srgb_plan`
/// allocates or clones any `SceneOp`s.
fn validate_sfnt_font(data: &[u8], face_index: u32) -> Result<(), RenderRuntimeError> {
    let font_err =
        |msg: &str| RenderRuntimeError::Resource(cherenkov::ResourceError::Font(msg.to_owned()));
    if data.len() < 12 {
        return Err(font_err("font data shorter than SFNT header"));
    }
    let read_u32 = |off: usize| -> Option<u32> {
        let bytes: [u8; 4] = data.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_be_bytes(bytes))
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let bytes: [u8; 2] = data.get(off..off + 2)?.try_into().ok()?;
        Some(u16::from_be_bytes(bytes))
    };
    let tag = &data[0..4];
    let sfnt_offset = if tag == b"ttcf" {
        let num_fonts = read_u32(8).ok_or_else(|| font_err("truncated TTC header"))?;
        if face_index >= num_fonts {
            return Err(font_err("TTC face index out of range"));
        }
        let table_pos = 12usize
            .checked_add(
                usize::try_from(face_index)
                    .unwrap_or(usize::MAX)
                    .saturating_mul(4),
            )
            .ok_or_else(|| font_err("TTC table offset overflow"))?;
        usize::try_from(read_u32(table_pos).ok_or_else(|| font_err("truncated TTC offset table"))?)
            .map_err(|_| font_err("TTC offset exceeds address space"))?
    } else {
        if face_index != 0 {
            return Err(font_err("non-zero face index for non-collection SFNT"));
        }
        0
    };
    let sfnt_tag = data
        .get(sfnt_offset..sfnt_offset + 4)
        .ok_or_else(|| font_err("SFNT offset out of range"))?;
    let valid_sfnt = matches!(sfnt_tag, b"\x00\x01\x00\x00" | b"OTTO" | b"true" | b"typ1");
    if !valid_sfnt {
        return Err(font_err("unrecognized SFNT signature"));
    }
    let num_tables = usize::from(
        read_u16(sfnt_offset + 4).ok_or_else(|| font_err("truncated SFNT table count"))?,
    );
    if num_tables == 0 {
        return Err(font_err("SFNT contains zero tables"));
    }
    let dir_start = sfnt_offset + 12;
    let dir_end = dir_start
        .checked_add(num_tables.saturating_mul(16))
        .ok_or_else(|| font_err("SFNT directory overflow"))?;
    if dir_end > data.len() {
        return Err(font_err("truncated SFNT table directory"));
    }
    let mut has_head = false;
    for i in 0..num_tables {
        let rec = dir_start + i * 16;
        let tbl_tag = &data[rec..rec + 4];
        if tbl_tag == b"SVG " {
            return Err(font_err("unsupported SVG color font"));
        }
        if tbl_tag == b"head" {
            has_head = true;
        }
    }
    if !has_head {
        return Err(font_err("SFNT missing head table"));
    }
    Ok(())
}

fn ops_reference_external_image(ops: &[SceneOp]) -> bool {
    ops.iter().any(|op| match op {
        SceneOp::ExternalImage { .. }
        | SceneOp::ImageMask { .. }
        | SceneOp::ExternalPatternStroke { .. } => true,
        SceneOp::Clip { children, .. }
        | SceneOp::Transform { children, .. }
        | SceneOp::Group { children, .. } => ops_reference_external_image(children),
        _ => false,
    })
}

#[cfg(target_os = "macos")]
fn ops_reference_iosurface_id(ops: &[SceneOp], target_ids: &[u32]) -> bool {
    ops.iter().any(|op| match op {
        SceneOp::ExternalImage { image, .. } | SceneOp::ExternalPatternStroke { image, .. } => {
            target_ids.contains(&image.native_handle.iosurface_id())
        }
        SceneOp::ImageMask {
            image, children, ..
        } => {
            target_ids.contains(&image.native_handle.iosurface_id())
                || ops_reference_iosurface_id(children, target_ids)
        }
        SceneOp::Clip { children, .. }
        | SceneOp::Transform { children, .. }
        | SceneOp::Group { children, .. } => ops_reference_iosurface_id(children, target_ids),
        _ => false,
    })
}

fn ops_conflict_with_cherenkov_group(ops: &[SceneOp], group: &[BatchedCherenkovItem]) -> bool {
    if group.is_empty() {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        let mut target_ids = Vec::with_capacity(group.len());
        for existing in group {
            let Some(guard) = existing.item.iosurface_use_guard.as_ref() else {
                return ops_reference_external_image(ops);
            };
            target_ids.push(guard.surface_id());
        }
        ops_reference_iosurface_id(ops, &target_ids)
    }
    #[cfg(not(target_os = "macos"))]
    {
        ops_reference_external_image(ops)
    }
}

fn ops_contain_glyph_run(ops: &[SceneOp]) -> bool {
    ops.iter().any(|op| match op {
        SceneOp::GlyphRun { .. } => true,
        SceneOp::Clip { children, .. }
        | SceneOp::Transform { children, .. }
        | SceneOp::Group { children, .. } => ops_contain_glyph_run(children),
        _ => false,
    })
}

fn working_color_within_srgb_sdr(working: WorkingColor) -> bool {
    let linear = filtrate_core::space::transform(
        &filtrate_core::space::P3_TO_SRGB,
        [
            working.components[0],
            working.components[1],
            working.components[2],
        ],
    );
    linear
        .iter()
        .all(|c| c.is_finite() && (-0.002..=1.002).contains(c))
}

fn paint_within_srgb_sdr(paint: &Paint) -> bool {
    match paint {
        Paint::Solid(c) => working_color_within_srgb_sdr(*c),
        Paint::Linear(g) => g
            .stops
            .iter()
            .all(|s| working_color_within_srgb_sdr(s.color)),
        Paint::Radial(g) => g
            .stops
            .iter()
            .all(|s| working_color_within_srgb_sdr(s.color)),
        Paint::Sweep(g) => g
            .stops
            .iter()
            .all(|s| working_color_within_srgb_sdr(s.color)),
        Paint::Transformed(tp) => paint_within_srgb_sdr(&tp.paint),
        Paint::Image(_) => true,
        Paint::Mesh(_) | Paint::Shader(_) => false,
    }
}

fn ops_require_wide_or_hdr(ops: &[SceneOp], cached_images: &CachedImageCache) -> bool {
    ops.iter().any(|op| match op {
        SceneOp::Fill { paint, .. }
        | SceneOp::Stroke { paint, .. }
        | SceneOp::GlyphRun { paint, .. } => !paint_within_srgb_sdr(paint),
        SceneOp::Shadow { shadow, .. } => !working_color_within_srgb_sdr(shadow.color),
        SceneOp::ExternalImage { image, .. } | SceneOp::ExternalPatternStroke { image, .. } => {
            image.format.is_hdr_or_wide()
        }
        SceneOp::CachedImage {
            source: CachedImageSource::CanvasSnapshot { source_kind, .. },
            ..
        } => !matches!(
            *source_kind,
            SOURCE_KIND_PREMUL_SRGB | SOURCE_KIND_OPAQUE_SRGB
        ),
        SceneOp::CachedImage {
            source: CachedImageSource::Live(image_id),
            ..
        } => cached_images.get_blit(*image_id).is_some_and(|b| {
            b.source_kind != SOURCE_KIND_PREMUL_SRGB && b.source_kind != SOURCE_KIND_OPAQUE_SRGB
        }),
        SceneOp::FilteredImage { .. } => true,
        SceneOp::Clip { children, .. }
        | SceneOp::Transform { children, .. }
        | SceneOp::Group { children, .. }
        | SceneOp::ImageMask { children, .. } => ops_require_wide_or_hdr(children, cached_images),
        SceneOp::Clear { .. } | SceneOp::ClearStroke { .. } | SceneOp::CircularArc { .. } => false,
    })
}

fn submission_eligible_for_sdr_direct(
    submission: &SceneSubmission,
    cached_images: &CachedImageCache,
) -> bool {
    submission.filtered_images.is_empty()
        && has_direct_eligible_work(&submission.program.ops, ColorSpace::Srgb, cached_images)
        && !ops_require_wide_or_hdr(&submission.program.ops, cached_images)
}

#[allow(clippy::too_many_lines, clippy::items_after_statements)]
fn has_direct_eligible_work(
    ops: &[SceneOp],
    output_space: ColorSpace,
    cached_images: &CachedImageCache,
) -> bool {
    let mut external_blits = 0usize;
    let mut analytic_ops = 0usize;
    let mut path_mask_ops = 0usize;
    let mut cherenkov_ops = 0usize;
    let mut has_glyph_run = false;

    #[allow(clippy::too_many_lines)]
    fn scan(
        ops: &[SceneOp],
        cached_images: &CachedImageCache,
        external_blits: &mut usize,
        analytic_ops: &mut usize,
        path_mask_ops: &mut usize,
        cherenkov_ops: &mut usize,
        has_glyph_run: &mut bool,
    ) {
        for op in ops {
            match op {
                SceneOp::Transform { children, .. }
                | SceneOp::Group {
                    blend: SceneBlend::Native(BlendMode::Normal),
                    blur_sigma: None,
                    children,
                    ..
                } => {
                    scan(
                        children,
                        cached_images,
                        external_blits,
                        analytic_ops,
                        path_mask_ops,
                        cherenkov_ops,
                        has_glyph_run,
                    );
                }
                SceneOp::Clip { shape, children } => {
                    if matches!(shape, SceneShape::Rect(_)) {
                        scan(
                            children,
                            cached_images,
                            external_blits,
                            analytic_ops,
                            path_mask_ops,
                            cherenkov_ops,
                            has_glyph_run,
                        );
                    } else if let SceneShape::Path { path, .. } = shape
                        && path.elements().len() >= 3
                        && path.elements().len() <= PATH_MASK_MAX_ELEMENTS
                        && let Some((_, paint)) = try_collapse_clip_fill_rect(shape, children)
                        && is_path_mask_paint(paint)
                    {
                        *path_mask_ops += 1;
                    } else {
                        *cherenkov_ops += 1;
                    }
                }
                SceneOp::ExternalImage {
                    blend: SceneBlend::Native(BlendMode::Normal),
                    ..
                } => {
                    *external_blits += 1;
                }
                SceneOp::CachedImage {
                    source: CachedImageSource::Live(image_id),
                    blend: SceneBlend::Native(BlendMode::Normal),
                    ..
                } => {
                    if cached_images
                        .get_blit(*image_id)
                        .is_some_and(|entry| entry.source_kind == SOURCE_KIND_PREMUL_SRGB)
                    {
                        *external_blits += 1;
                    } else if !cached_images.was_evicted(*image_id) {
                        *cherenkov_ops += 1;
                    }
                }
                SceneOp::Stroke {
                    shape: SceneShape::Path { path, .. },
                    paint: Paint::Solid(_),
                    blend: BlendMode::Normal,
                    ..
                } => {
                    let est: usize = path
                        .elements()
                        .iter()
                        .map(|el| match el {
                            PathEl::QuadTo(..) | PathEl::CurveTo(..) => 4,
                            _ => 1,
                        })
                        .sum();
                    *analytic_ops += est.max(1);
                }
                SceneOp::Fill {
                    shape: SceneShape::Path { path, .. },
                    paint,
                    blend: BlendMode::Normal,
                    ..
                } => {
                    if path.elements().len() >= 3
                        && path.elements().len() <= PATH_MASK_MAX_ELEMENTS
                        && is_path_mask_paint(paint)
                    {
                        *path_mask_ops += 1;
                    } else {
                        *cherenkov_ops += 1;
                    }
                }
                SceneOp::CircularArc { .. }
                | SceneOp::Fill {
                    shape: SceneShape::Rect(_) | SceneShape::RoundedRect(_) | SceneShape::Ellipse(_),
                    paint: Paint::Solid(_),
                    blend: BlendMode::Normal,
                    ..
                }
                | SceneOp::Stroke {
                    shape: SceneShape::Line(_) | SceneShape::Ellipse(_),
                    paint: Paint::Solid(_),
                    blend: BlendMode::Normal,
                    ..
                } => {
                    *analytic_ops += 1;
                }
                SceneOp::Clear {
                    shape: SceneShape::Rect(_),
                    ..
                } => {}
                SceneOp::GlyphRun { .. } => {
                    *has_glyph_run = true;
                    *cherenkov_ops += 1;
                }
                _ => {
                    *cherenkov_ops += 1;
                }
            }
            if *external_blits >= 16 || *analytic_ops >= 256 || *path_mask_ops >= 32 {
                return;
            }
        }
    }

    let _ = output_space;
    scan(
        ops,
        cached_images,
        &mut external_blits,
        &mut analytic_ops,
        &mut path_mask_ops,
        &mut cherenkov_ops,
        &mut has_glyph_run,
    );
    if has_glyph_run && analytic_ops < 64 && external_blits < 16 {
        return false;
    }
    if cherenkov_ops > 0 && external_blits == 0 {
        if has_glyph_run {
            return false;
        }
        if analytic_ops < 8 && path_mask_ops < 4 {
            return false;
        }
    }
    external_blits > 0 || analytic_ops > 0 || path_mask_ops > 0 || cherenkov_ops == 0
}

fn intersect_scissor(a: ScissorRect, b: ScissorRect) -> Option<ScissorRect> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(ScissorRect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    })
}

#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::items_after_statements
)]
fn extract_direct_srgb_plan<'a>(
    ops: &'a [SceneOp],
    target_size: RenderSize,
    preserve_contents: bool,
    target_format: PixelFormat,
    output_space: ColorSpace,
    cached_images: &CachedImageCache,
    path_mask_cache: Option<&PathMaskBlitter>,
    analytic_scratch: &mut Vec<AnalyticPrimInstance>,
    path_mask_scratch: &mut Vec<PendingPathMaskDraw<'a>>,
) -> Option<DirectSrgbPlan<'a>> {
    if !has_direct_eligible_work(ops, output_space, cached_images) {
        return None;
    }
    let target_rect = Rect::new(
        0.0,
        0.0,
        f64::from(target_size.width.get()),
        f64::from(target_size.height.get()),
    );
    let mut scissor = full_target_scissor(target_size);
    let mut slice = ops;
    let mut base_transform = Affine::IDENTITY;

    loop {
        if slice.len() == 1 {
            match &slice[0] {
                SceneOp::Clip { shape, children } => {
                    let Some(rect) = axis_aligned_device_rect(shape, base_transform) else {
                        break;
                    };
                    if rect_contains_rect(rect, target_rect) {
                        slice = children;
                        continue;
                    }
                    let Some(next_scissor) = exact_integer_scissor(rect, target_rect) else {
                        break;
                    };
                    let merged = intersect_scissor(scissor, next_scissor)?;
                    scissor = merged;
                    slice = children;
                    continue;
                }
                SceneOp::Transform {
                    transform,
                    children,
                } => {
                    base_transform *= *transform;
                    slice = children;
                    continue;
                }
                _ => break,
            }
        }
        break;
    }

    let scissor_rect = Rect::new(
        f64::from(scissor.x),
        f64::from(scissor.y),
        f64::from(scissor.x + scissor.width),
        f64::from(scissor.y + scissor.height),
    );
    let full_scissor = scissor_is_full_target(scissor, target_size);
    let mut clear_color: Option<wgpu::Color> = None;
    let mut chunks: Vec<DirectChunk<'a>> = Vec::new();
    let mut external_count = 0usize;
    let mut max_analytic_chunk = 0usize;
    let mut path_mask_count = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn visit<'a>(
        ops: &'a [SceneOp],
        active_transform: Affine,
        active_alpha: f32,
        clip_rect: Rect,
        active_scissor: ScissorRect,
        plan_scissor: ScissorRect,
        scissor_rect: Rect,
        target_rect: Rect,
        full_scissor: bool,
        target_format: PixelFormat,
        output_space: ColorSpace,
        cached_images: &CachedImageCache,
        analytic_scratch: &mut Vec<AnalyticPrimInstance>,
        path_mask_scratch: &mut Vec<PendingPathMaskDraw<'a>>,
        clear_color: &mut Option<wgpu::Color>,
        chunks: &mut Vec<DirectChunk<'a>>,
        external_count: &mut usize,
        max_analytic_chunk: &mut usize,
        path_mask_count: &mut usize,
    ) -> bool {
        let clip_covers_scissor = rect_contains_rect(clip_rect, scissor_rect);
        let clip_matches_active =
            exact_integer_scissor(clip_rect, target_rect) == Some(active_scissor);
        let unit_alpha = (active_alpha - 1.0).abs() <= 1e-6;
        let wrap_cherenkov = |op: &SceneOp| {
            let wrapped = wrap_single_in_transform(active_transform, op.clone());
            if clip_covers_scissor {
                wrapped
            } else {
                SceneOp::Clip {
                    shape: SceneShape::Rect(clip_rect),
                    children: vec![wrapped],
                }
            }
        };
        for op in ops {
            match op {
                SceneOp::Transform {
                    transform,
                    children,
                } => {
                    if !visit(
                        children,
                        active_transform * *transform,
                        active_alpha,
                        clip_rect,
                        active_scissor,
                        plan_scissor,
                        scissor_rect,
                        target_rect,
                        full_scissor,
                        target_format,
                        output_space,
                        cached_images,
                        analytic_scratch,
                        path_mask_scratch,
                        clear_color,
                        chunks,
                        external_count,
                        max_analytic_chunk,
                        path_mask_count,
                    ) {
                        return false;
                    }
                }
                SceneOp::Group {
                    opacity,
                    blend: SceneBlend::Native(BlendMode::Normal),
                    blur_sigma: None,
                    children,
                } => {
                    if *opacity <= 1e-6 {
                        continue;
                    }
                    if (*opacity - 1.0).abs() <= 1e-6 || single_leaf_op(children).is_some() {
                        if !visit(
                            children,
                            active_transform,
                            active_alpha * *opacity,
                            clip_rect,
                            active_scissor,
                            plan_scissor,
                            scissor_rect,
                            target_rect,
                            full_scissor,
                            target_format,
                            output_space,
                            cached_images,
                            analytic_scratch,
                            path_mask_scratch,
                            clear_color,
                            chunks,
                            external_count,
                            max_analytic_chunk,
                            path_mask_count,
                        ) {
                            return false;
                        }
                        continue;
                    }
                    if unit_alpha && is_pure_vector_op(op) {
                        push_cherenkov_op(chunks, wrap_cherenkov(op));
                        continue;
                    }
                    return false;
                }
                SceneOp::Clip { shape, children } => {
                    if let Some(rect) = axis_aligned_device_rect(shape, active_transform) {
                        let next_clip = clip_rect.intersect(rect);
                        if next_clip.width() <= 0.0 || next_clip.height() <= 0.0 {
                            continue;
                        }
                        if rect_contains_rect(next_clip, scissor_rect)
                            || children_are_simple_blit_images(children)
                        {
                            if !visit(
                                children,
                                active_transform,
                                active_alpha,
                                next_clip,
                                active_scissor,
                                plan_scissor,
                                scissor_rect,
                                target_rect,
                                full_scissor,
                                target_format,
                                output_space,
                                cached_images,
                                analytic_scratch,
                                path_mask_scratch,
                                clear_color,
                                chunks,
                                external_count,
                                max_analytic_chunk,
                                path_mask_count,
                            ) {
                                return false;
                            }
                            continue;
                        }
                        if let Some(next_scissor) = exact_integer_scissor(next_clip, target_rect)
                            && let Some(merged_scissor) =
                                intersect_scissor(active_scissor, next_scissor)
                        {
                            if !visit(
                                children,
                                active_transform,
                                active_alpha,
                                next_clip,
                                merged_scissor,
                                plan_scissor,
                                scissor_rect,
                                target_rect,
                                full_scissor,
                                target_format,
                                output_space,
                                cached_images,
                                analytic_scratch,
                                path_mask_scratch,
                                clear_color,
                                chunks,
                                external_count,
                                max_analytic_chunk,
                                path_mask_count,
                            ) {
                                return false;
                            }
                            continue;
                        }
                    }
                    if clip_matches_active
                        && let SceneShape::Path { path, fill_rule } = shape
                        && let Some((fill_tf, fill_paint)) =
                            try_collapse_clip_fill_rect(shape, children)
                    {
                        let start = path_mask_scratch.len();
                        if try_append_path_mask_fill(
                            path,
                            *fill_rule,
                            active_transform,
                            fill_tf,
                            fill_paint,
                            active_alpha,
                            output_space,
                            path_mask_scratch,
                        ) {
                            let end = path_mask_scratch.len();
                            if end > start {
                                *path_mask_count += end - start;
                                if let Some(DirectChunk::PathMasks(range, s)) = chunks.last_mut()
                                    && range.end == start
                                    && *s == active_scissor
                                {
                                    range.end = end;
                                } else {
                                    chunks.push(DirectChunk::PathMasks(start..end, active_scissor));
                                }
                            }
                            continue;
                        }
                        path_mask_scratch.truncate(start);
                    }
                    if unit_alpha && is_pure_vector_op(op) {
                        push_cherenkov_op(chunks, wrap_cherenkov(op));
                        continue;
                    }
                    return false;
                }
                SceneOp::Clear { shape, transform }
                    if chunks.is_empty()
                        && full_scissor
                        && clip_covers_scissor
                        && unit_alpha
                        && axis_aligned_rect_covers(
                            shape,
                            active_transform * *transform,
                            target_rect,
                        ) =>
                {
                    *clear_color =
                        Some(clear_color_for_format([0.0, 0.0, 0.0, 0.0], target_format));
                }
                SceneOp::Fill {
                    shape,
                    transform,
                    paint: Paint::Solid(working),
                    blend: BlendMode::Normal,
                } if chunks.is_empty()
                    && full_scissor
                    && clip_covers_scissor
                    && unit_alpha
                    && working.components[3] >= 1.0 - 1e-6
                    && axis_aligned_rect_covers(
                        shape,
                        active_transform * *transform,
                        target_rect,
                    ) =>
                {
                    *clear_color = Some(clear_color_for_format(
                        working_to_premul_target(*working, output_space),
                        target_format,
                    ));
                }
                SceneOp::Fill {
                    shape: SceneShape::Path { path, fill_rule },
                    transform,
                    paint,
                    blend: BlendMode::Normal,
                } if clip_matches_active => {
                    let start = path_mask_scratch.len();
                    if try_append_path_mask_fill(
                        path,
                        *fill_rule,
                        active_transform * *transform,
                        Affine::IDENTITY,
                        paint,
                        active_alpha,
                        output_space,
                        path_mask_scratch,
                    ) {
                        let end = path_mask_scratch.len();
                        if end > start {
                            *path_mask_count += end - start;
                            if let Some(DirectChunk::PathMasks(range, s)) = chunks.last_mut()
                                && range.end == start
                                && *s == active_scissor
                            {
                                range.end = end;
                            } else {
                                chunks.push(DirectChunk::PathMasks(start..end, active_scissor));
                            }
                        }
                        continue;
                    }
                    path_mask_scratch.truncate(start);
                    if unit_alpha && is_pure_vector_op(op) {
                        push_cherenkov_op(chunks, wrap_cherenkov(op));
                        continue;
                    }
                    return false;
                }
                SceneOp::ExternalImage { .. } => {
                    let Some(maybe_draw) = try_extract_external_blit(
                        op,
                        active_transform,
                        active_alpha,
                        clip_rect,
                        plan_scissor,
                        target_rect,
                    ) else {
                        return false;
                    };
                    if let Some(draw) = maybe_draw {
                        *external_count += 1;
                        if let Some(DirectChunk::ExternalImages(draws)) = chunks.last_mut() {
                            draws.push(draw);
                        } else {
                            chunks.push(DirectChunk::ExternalImages(vec![draw]));
                        }
                    }
                }
                SceneOp::CachedImage { .. } => {
                    if let Some(maybe_draw) = try_extract_cached_image_blit(
                        op,
                        active_transform,
                        active_alpha,
                        clip_rect,
                        plan_scissor,
                        target_rect,
                        cached_images,
                    ) {
                        if let Some(draw) = maybe_draw {
                            *external_count += 1;
                            if let Some(DirectChunk::ExternalImages(draws)) = chunks.last_mut() {
                                draws.push(draw);
                            } else {
                                chunks.push(DirectChunk::ExternalImages(vec![draw]));
                            }
                        }
                        continue;
                    }
                    if unit_alpha
                        && is_pure_vector_op(op)
                        && !contains_gpu_cached_image_op(op, cached_images)
                    {
                        push_cherenkov_op(chunks, wrap_cherenkov(op));
                        continue;
                    }
                    return false;
                }
                _ => {
                    if clip_matches_active {
                        let start = analytic_scratch.len();
                        if try_append_analytic_op(
                            op,
                            active_transform,
                            active_alpha,
                            output_space,
                            analytic_scratch,
                        ) {
                            let end = analytic_scratch.len();
                            if end > start {
                                if let Some(DirectChunk::Analytic(range, s)) = chunks.last_mut()
                                    && range.end == start
                                    && *s == active_scissor
                                {
                                    range.end = end;
                                    *max_analytic_chunk = (*max_analytic_chunk).max(range.len());
                                } else {
                                    *max_analytic_chunk = (*max_analytic_chunk).max(end - start);
                                    chunks.push(DirectChunk::Analytic(start..end, active_scissor));
                                }
                            }
                            continue;
                        }
                        analytic_scratch.truncate(start);
                    }
                    if unit_alpha && is_pure_vector_op(op) {
                        push_cherenkov_op(chunks, wrap_cherenkov(op));
                        continue;
                    }
                    return false;
                }
            }
        }
        true
    }

    fn children_are_simple_blit_images(ops: &[SceneOp]) -> bool {
        !ops.is_empty()
            && ops.iter().all(|op| match op {
                SceneOp::ExternalImage {
                    repeat_x,
                    repeat_y,
                    blend,
                    ..
                } => !*repeat_x && !*repeat_y && *blend == SceneBlend::Native(BlendMode::Normal),
                SceneOp::CachedImage {
                    extend_x,
                    extend_y,
                    blend,
                    ..
                } => {
                    matches!(extend_x, cherenkov::Extend::Pad)
                        && matches!(extend_y, cherenkov::Extend::Pad)
                        && *blend == SceneBlend::Native(BlendMode::Normal)
                }
                SceneOp::Clip { children, .. }
                | SceneOp::Transform { children, .. }
                | SceneOp::Group {
                    blend: SceneBlend::Native(BlendMode::Normal),
                    blur_sigma: None,
                    children,
                    ..
                } => children_are_simple_blit_images(children),
                _ => false,
            })
    }

    fn push_cherenkov_op(chunks: &mut Vec<DirectChunk<'_>>, op: SceneOp) {
        if let Some(DirectChunk::Cherenkov(existing)) = chunks.last_mut() {
            existing.push(op);
        } else {
            chunks.push(DirectChunk::Cherenkov(vec![op]));
        }
    }

    if !visit(
        slice,
        base_transform,
        1.0,
        scissor_rect,
        scissor,
        scissor,
        scissor_rect,
        target_rect,
        full_scissor,
        target_format,
        output_space,
        cached_images,
        analytic_scratch,
        path_mask_scratch,
        &mut clear_color,
        &mut chunks,
        &mut external_count,
        &mut max_analytic_chunk,
        &mut path_mask_count,
    ) {
        return None;
    }

    let cherenkov_chunks = chunks
        .iter()
        .filter(|chunk| matches!(chunk, DirectChunk::Cherenkov(_)))
        .count();
    if cherenkov_chunks > 0 {
        let has_glyph_run = chunks.iter().any(|chunk| {
            let DirectChunk::Cherenkov(ops) = chunk else {
                return false;
            };
            ops_contain_glyph_run(ops)
        });
        // Avoid replacing one unified Cherenkov render pass with multiple
        // interleaved Cherenkov passes on DOM tiles (text interleaved with
        // icons, checkboxes, or small borders), while still letting large
        // analytic canvas workloads (such as thousands of lines interleaved
        // with a few radial-gradient circles) use the direct analytic blitter.
        if cherenkov_chunks > 1
            && (has_glyph_run || (max_analytic_chunk < 128 && path_mask_count < 16))
        {
            return None;
        }
        if has_glyph_run && external_count < 16 && max_analytic_chunk < 128 && path_mask_count < 16
        {
            return None;
        }
        if external_count == 0 && max_analytic_chunk < 8 && path_mask_count < 4 {
            return None;
        }
    }
    if !path_mask_scratch.is_empty() {
        let mut distinct_keys: HashSet<&PathMaskKey> = HashSet::new();
        let mut uncached_keys = 0usize;
        for draw in path_mask_scratch.iter() {
            if distinct_keys.insert(&draw.key)
                && path_mask_cache.is_none_or(|cache| cache.lookup(&draw.key).is_none())
            {
                uncached_keys += 1;
            }
        }
        if distinct_keys.len() > PATH_MASK_ATLAS_SLOTS {
            return None;
        }
        if uncached_keys > 24
            || (uncached_keys > 0
                && path_mask_cache.is_some()
                && path_mask_scratch.len() < 16
                && external_count == 0
                && max_analytic_chunk < 16)
            || (cherenkov_chunks > 0
                && uncached_keys > 4
                && uncached_keys * 4 > path_mask_scratch.len())
        {
            return None;
        }
    }
    if chunks.is_empty() && clear_color.is_none() {
        return None;
    }

    let load_op = if let Some(color) = clear_color {
        wgpu::LoadOp::Clear(color)
    } else if preserve_contents {
        wgpu::LoadOp::Load
    } else {
        wgpu::LoadOp::Clear(clear_color_for_format([0.0, 0.0, 0.0, 0.0], target_format))
    };

    Some(DirectSrgbPlan {
        load_op,
        scissor,
        chunks,
    })
}

trait TupleFiveExt {
    fn into_tuple_five(self) -> (f32, f32, f32, f32, f32);
}

impl TupleFiveExt for ((f32, f32), f32, f32, f32) {
    fn into_tuple_five(self) -> (f32, f32, f32, f32, f32) {
        (self.0.0, self.0.1, self.1, self.2, self.3)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use kurbo::{Point, Rect, RoundedRectRadii};

    use super::{
        ImageFilterKernel, LightingKernel, LightingSpec, RenderRuntime, RenderRuntimeError,
        SvgFilterKernel, SvgFilterSpec, TurbulenceKernel, TurbulenceSpec,
    };
    use crate::{
        renderer::{PageTexture, RenderSize, readback_rgb10a2, readback_rgba8, readback_rgba16f},
        scene::{CherenkovScene, ColorF32, ColorSpace, PageExtent, PixelFormat, Rgba8},
    };

    #[test]
    fn morphology_dilation_preserves_premultiplied_source_color() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let source = PageTexture::new(runtime.device(), size, Some("Monel morphology source"));
        let mut scene = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        scene.fill_rect_with_color(
            Rect::new(20.0, 20.0, 44.0, 44.0),
            Rgba8 {
                red: 255,
                green: 138,
                blue: 91,
                alpha: 255,
            },
        );
        runtime
            .render(
                &scene.finish_submission(),
                &source,
                PixelFormat::Rgba8,
                false,
            )
            .expect("morphology source render");
        let svg_filter = SvgFilterKernel::new(runtime.device());
        let filtered = svg_filter.apply(
            runtime.device(),
            runtime.queue(),
            source.texture(),
            source.texture(),
            size,
            SvgFilterSpec {
                kind: 5,
                mode: 2,
                vector: [7.0, 4.0, 0.0, 0.0],
            },
        );
        let filtered = PageTexture::from_imported(filtered, size);
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &filtered);
        for pixel in pixels.as_chunks::<4>().0 {
            if pixel[3] == 0 {
                continue;
            }
            assert!(
                pixel[0] >= 250,
                "dilation changed the red channel: {pixel:?}"
            );
            assert!(
                (130..=145).contains(&pixel[1]),
                "dilation changed the green channel: {pixel:?}"
            );
            assert!(
                (85..=100).contains(&pixel[2]),
                "dilation changed the blue channel: {pixel:?}"
            );
        }
    }

    #[test]
    fn tile_repeats_the_declared_primitive_region() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let source = PageTexture::new(runtime.device(), size, Some("Monel tile source"));
        let mut scene = CherenkovScene::new(PageExtent::new(32.0, 32.0).expect("page extent"));
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 4.0, 4.0),
            Rgba8 {
                red: 118,
                green: 83,
                blue: 230,
                alpha: 255,
            },
        );
        runtime
            .render(
                &scene.finish_submission(),
                &source,
                PixelFormat::Rgba8,
                false,
            )
            .expect("tile source render");
        let svg_filter = SvgFilterKernel::new(runtime.device());
        let filtered = svg_filter.apply(
            runtime.device(),
            runtime.queue(),
            source.texture(),
            source.texture(),
            size,
            SvgFilterSpec {
                kind: 7,
                mode: 0,
                vector: [0.0, 0.0, 8.0, 8.0],
            },
        );
        let filtered = PageTexture::from_imported(filtered, size);
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &filtered);
        for (x, y) in [(1, 1), (9, 1), (17, 9), (25, 25)] {
            let pixel = &pixels[(y * 32 + x) * 4..][..4];
            assert_eq!(pixel, &[118, 83, 230, 255], "tile mismatch at {x},{y}");
        }
        for (x, y) in [(6, 6), (14, 6), (22, 14), (30, 30)] {
            let pixel = &pixels[(y * 32 + x) * 4..][..4];
            assert_eq!(pixel, &[0, 0, 0, 0], "tile leaked at {x},{y}");
        }
    }

    #[test]
    fn filter_image_samples_the_declared_source_and_destination_rectangles() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let source_size = RenderSize {
            width: NonZeroU32::new(8).expect("nonzero width"),
            height: NonZeroU32::new(8).expect("nonzero height"),
        };
        let source = PageTexture::new(runtime.device(), source_size, Some("Monel FEImage source"));
        let mut scene = CherenkovScene::new(PageExtent::new(8.0, 8.0).expect("page extent"));
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 8.0, 8.0),
            Rgba8 {
                red: 215,
                green: 55,
                blue: 84,
                alpha: 255,
            },
        );
        runtime
            .render(
                &scene.finish_submission(),
                &source,
                PixelFormat::Rgba8,
                false,
            )
            .expect("FEImage source render");
        let result_size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let image_filter = ImageFilterKernel::new(runtime.device());
        let filtered = image_filter.apply(
            runtime.device(),
            runtime.queue(),
            source.texture(),
            result_size,
            Rect::new(0.0, 0.0, 8.0, 8.0),
            Rect::new(8.0, 8.0, 24.0, 24.0),
        );
        let filtered = PageTexture::from_imported(filtered, result_size);
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &filtered);
        assert_eq!(&pixels[(16 * 32 + 16) * 4..][..4], &[215, 55, 84, 255]);
        assert_eq!(&pixels[(4 * 32 + 4) * 4..][..4], &[0, 0, 0, 0]);
    }

    #[test]
    fn turbulence_uses_the_webcore_random_sequence() {
        let mut seed = 1;
        let mut value = 0;
        for _ in 0..10_000 {
            value = TurbulenceKernel::random(&mut seed);
        }
        assert_eq!(value, 1_043_618_065);
    }

    #[test]
    fn zero_octave_fractal_noise_is_uniform_half_gray() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(4).expect("nonzero width"),
            height: NonZeroU32::new(4).expect("nonzero height"),
        };
        let mut turbulence = TurbulenceKernel::new(runtime.device());
        let filtered = turbulence.apply(
            runtime.device(),
            runtime.queue(),
            size,
            &TurbulenceSpec {
                turbulence_type: 1,
                base_frequency: [0.1, 0.1],
                num_octaves: 0,
                seed: 0.0,
                stitch_tiles: false,
                tile_size: [4.0, 4.0],
                filter_scale: [1.0, 1.0],
            },
        );
        let filtered = PageTexture::from_imported(filtered, size);
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &filtered);
        for pixel in pixels.as_chunks::<4>().0 {
            assert!(
                pixel[..3]
                    .iter()
                    .all(|component| (63..=64).contains(component)),
                "zero-octave fractal noise must be uniform premultiplied half gray: {pixel:?}"
            );
            assert!(
                (127..=128).contains(&pixel[3]),
                "zero-octave fractal noise must retain half alpha: {pixel:?}"
            );
        }
    }

    #[test]
    fn stitched_turbulence_has_identical_opposite_edges() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(33).expect("nonzero width"),
            height: NonZeroU32::new(33).expect("nonzero height"),
        };
        let mut turbulence = TurbulenceKernel::new(runtime.device());
        let filtered = turbulence.apply(
            runtime.device(),
            runtime.queue(),
            size,
            &TurbulenceSpec {
                turbulence_type: 1,
                base_frequency: [0.125, 0.125],
                num_octaves: 3,
                seed: 17.0,
                stitch_tiles: true,
                tile_size: [32.0, 32.0],
                filter_scale: [1.0, 1.0],
            },
        );
        let filtered = PageTexture::from_imported(filtered, size);
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &filtered);
        for coordinate in 0..33 {
            let left = &pixels[(coordinate * 33) * 4..][..4];
            let right = &pixels[(coordinate * 33 + 32) * 4..][..4];
            assert_eq!(left, right, "horizontal turbulence seam at {coordinate}");
            let top = &pixels[coordinate * 4..][..4];
            let bottom = &pixels[(32 * 33 + coordinate) * 4..][..4];
            assert_eq!(top, bottom, "vertical turbulence seam at {coordinate}");
        }
    }

    #[test]
    fn distant_and_point_lighting_preserve_a_flat_opaque_height_field() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let source = PageTexture::new(runtime.device(), size, Some("Monel lighting source"));
        let mut scene = CherenkovScene::new(PageExtent::new(16.0, 16.0).expect("page extent"));
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        runtime
            .render(
                &scene.finish_submission(),
                &source,
                PixelFormat::Rgba8,
                false,
            )
            .expect("lighting source render");
        let lighting = LightingKernel::new(runtime.device());
        for (light_type, light_position) in [(0, [0.0, 90.0, 0.0]), (1, [8.0, 8.0, 100.0])] {
            let filtered = lighting.apply(
                runtime.device(),
                runtime.queue(),
                source.texture(),
                size,
                &LightingSpec {
                    specular: false,
                    light_type,
                    lighting_color: Rgba8 {
                        red: 255,
                        green: 0,
                        blue: 0,
                        alpha: 255,
                    },
                    surface_scale: 5.0,
                    constant: 1.0,
                    specular_exponent: 1.0,
                    light_position,
                    light_direction: [0.0; 3],
                    light_specular_exponent: 1.0,
                    limiting_cone_angle: 0.0,
                    bounds: Rect::new(0.0, 0.0, 16.0, 16.0),
                },
            );
            let filtered = PageTexture::from_imported(filtered, size);
            let pixels = readback_rgba8(runtime.device(), runtime.queue(), &filtered);
            assert_eq!(
                &pixels[(8 * 16 + 8) * 4..][..4],
                &[255, 0, 0, 255],
                "flat diffuse lighting mismatch for light type {light_type}"
            );
        }
    }

    #[test]
    fn preserves_existing_pixels_before_incremental_rendering() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(runtime.device(), size, Some("Monel preservation test"));
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");

        let mut first = CherenkovScene::new(extent);
        first.fill_rect_with_color(
            Rect::new(0.0, 0.0, 32.0, 32.0),
            Rgba8 {
                red: 180,
                green: 20,
                blue: 30,
                alpha: 255,
            },
        );
        runtime
            .render(
                &first.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("initial Cherenkov render");

        let mut second = CherenkovScene::new(extent);
        second.fill_rect_with_color(
            Rect::new(12.0, 12.0, 20.0, 20.0),
            Rgba8 {
                red: 10,
                green: 80,
                blue: 210,
                alpha: 255,
            },
        );
        runtime
            .render(
                &second.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                true,
            )
            .expect("incremental Cherenkov render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(
            &pixels[(4 * 32 + 4) * 4..(4 * 32 + 4) * 4 + 4],
            &[30, 20, 180, 255]
        );
        assert_eq!(
            &pixels[(16 * 32 + 16) * 4..(16 * 32 + 16) * 4 + 4],
            &[210, 80, 10, 255]
        );
    }

    #[test]
    fn premultiplied_alpha_does_not_decay_across_incremental_rendering() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel premultiplied alpha preservation test"),
        );
        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let mut first = CherenkovScene::new(extent);
        first.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 200,
                green: 100,
                blue: 50,
                alpha: 128,
            },
        );
        runtime
            .render(
                &first.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("initial translucent render");

        let expected = [25, 50, 100, 128];
        let first_pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&first_pixels[(8 * 16 + 8) * 4..][..4], &expected);

        for _ in 0..5 {
            let empty = CherenkovScene::new(extent);
            runtime
                .render(
                    &empty.finish_submission(),
                    &target,
                    PixelFormat::Bgra8,
                    true,
                )
                .expect("incremental translucent preservation");
        }
        let second_pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&second_pixels[(8 * 16 + 8) * 4..][..4], &expected);
    }

    #[test]
    fn renders_path_shadows_through_gpu_gaussian_filtering() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(runtime.device(), size, Some("Monel shadow test"));
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_drop_shadow(
            8.0,
            0.0,
            8.0,
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
            1.0,
        );
        scene.begin_path();
        scene.path_move_to(Point::new(16.0, 16.0));
        scene.path_line_to(Point::new(32.0, 16.0));
        scene.path_line_to(Point::new(32.0, 32.0));
        scene.path_line_to(Point::new(16.0, 32.0));
        scene.path_close();
        scene.fill_path(false);
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("path shadow render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let shadow = &pixels[(24 * 64 + 38) * 4..][..4];
        assert!(shadow[2] > 0);
        assert!(shadow[3] > 0);
    }

    #[test]
    fn canvas_path_shadows_ignore_the_current_transform() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(96).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel transform-independent shadow test"),
        );
        let extent = PageExtent::new(96.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.scale(2.0, 2.0);
        scene.set_shadows_ignore_transforms(true);
        scene.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        scene.set_drop_shadow(
            24.0,
            0.0,
            8.0,
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
            1.0,
        );
        scene.begin_path();
        scene.path_move_to(Point::new(8.0, 8.0));
        scene.path_line_to(Point::new(16.0, 8.0));
        scene.path_line_to(Point::new(16.0, 16.0));
        scene.path_line_to(Point::new(8.0, 16.0));
        scene.path_close();
        scene.fill_path(false);
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("transform-independent path shadow render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let source = &pixels[(24 * 96 + 24) * 4..][..4];
        assert_eq!(source, &[0, 255, 0, 255]);
        let shadow = &pixels[(24 * 96 + 48) * 4..][..4];
        assert!(shadow[2] > 0);
        assert!(shadow[3] > 0);
    }

    #[test]
    fn renders_zero_blur_rectangle_shadows_without_filtering() {
        const SOURCE_OVER: u8 = 2;
        const NORMAL_BLEND: u8 = 1;

        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel zero-blur rectangle shadow test"),
        );
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_drop_shadow(
            24.0,
            0.0,
            0.0,
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
            1.0,
        );
        scene.fill_composited_rect(
            Rect::new(8.0, 8.0, 24.0, 24.0),
            Rgba8 {
                red: 0,
                green: 255,
                blue: 0,
                alpha: 255,
            },
            SOURCE_OVER,
            NORMAL_BLEND,
        );
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("zero-blur rectangle shadow render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let source = &pixels[(16 * 64 + 16) * 4..][..4];
        assert_eq!(source, &[0, 255, 0, 255]);
        let shadow = &pixels[(16 * 64 + 40) * 4..][..4];
        assert_eq!(shadow, &[0, 0, 255, 255]);
    }

    #[test]
    fn renders_zero_blur_stroke_shadows_without_filtering() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(96).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel zero-blur stroke shadow test"),
        );
        let mut scene = CherenkovScene::new(PageExtent::new(96.0, 64.0).expect("page extent"));
        scene.set_stroke_width(4.0);
        scene.set_stroke_color(Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        });
        scene.set_drop_shadow(
            32.0,
            0.0,
            0.0,
            Rgba8 {
                red: 0,
                green: 255,
                blue: 0,
                alpha: 255,
            },
            1.0,
        );
        scene.begin_path();
        scene.path_move_to(Point::new(8.0, 16.0));
        scene.path_line_to(Point::new(24.0, 16.0));
        scene.stroke_path();
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("stroke shadow render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&pixels[(16 * 96 + 16) * 4..][..4], &[0, 0, 255, 255]);
        assert_eq!(&pixels[(16 * 96 + 48) * 4..][..4], &[0, 255, 0, 255]);
    }

    #[test]
    fn renders_inset_shadows_inside_the_hole() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(runtime.device(), size, Some("Monel inset shadow test"));
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_drop_shadow(
            0.0,
            0.0,
            12.0,
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
            1.0,
        );
        scene.begin_path();
        scene.path_move_to(Point::new(16.0, 16.0));
        scene.path_line_to(Point::new(48.0, 16.0));
        scene.path_line_to(Point::new(48.0, 48.0));
        scene.path_line_to(Point::new(16.0, 48.0));
        scene.path_close();
        scene.draw_inset_shadow(Rect::new(0.0, 0.0, 64.0, 64.0));
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("inset shadow render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let edge = &pixels[(32 * 64 + 17) * 4..][..4];
        let center = &pixels[(32 * 64 + 32) * 4..][..4];
        let outside = &pixels[(32 * 64 + 8) * 4..][..4];
        assert!(edge[2] > center[2]);
        assert!(edge[3] > center[3]);
        assert_eq!(outside, &[0, 0, 0, 0]);
    }

    #[test]
    fn transparency_layers_apply_and_restore_explicit_composite_modes() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel transparency composite test"),
        );
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.begin_transparency_layer(1.0);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 32.0, 32.0),
            Rgba8 {
                red: 80,
                green: 140,
                blue: 240,
                alpha: 255,
            },
        );
        scene.begin_transparency_layer_with_mode(7, 1);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 32.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        scene.end_transparency_layer();
        scene.fill_rect_with_color(
            Rect::new(24.0, 0.0, 32.0, 8.0),
            Rgba8 {
                red: 240,
                green: 80,
                blue: 40,
                alpha: 255,
            },
        );
        scene.end_transparency_layer();
        scene.fill_rect_with_color(
            Rect::new(24.0, 24.0, 32.0, 32.0),
            Rgba8 {
                red: 40,
                green: 200,
                blue: 100,
                alpha: 255,
            },
        );
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("transparency composite render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let masked_in = &pixels[(16 * 32 + 8) * 4..][..4];
        assert_eq!(masked_in, &[240, 140, 80, 255]);
        let masked_out = &pixels[(16 * 32 + 24) * 4..][..4];
        assert_eq!(masked_out, &[0, 0, 0, 0]);
        let restored_source_over = &pixels[(4 * 32 + 28) * 4..][..4];
        assert_eq!(restored_source_over, &[40, 80, 240, 255]);
        let post_layer_source_over = &pixels[(28 * 32 + 28) * 4..][..4];
        assert_eq!(post_layer_source_over, &[100, 200, 40, 255]);
    }

    #[test]
    fn transparency_layers_restore_the_complete_graphics_state() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel transparency state restoration test"),
        );
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_fill_color(Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        });
        scene.begin_transparency_layer(1.0);
        scene.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(0.0, 0.0, 32.0, 16.0));
        scene.end_transparency_layer();
        scene.fill_rect(Rect::new(0.0, 16.0, 32.0, 32.0));
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("transparency state restoration render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&pixels[(8 * 32 + 16) * 4..][..4], &[0, 255, 0, 255]);
        assert_eq!(&pixels[(24 * 32 + 16) * 4..][..4], &[0, 0, 255, 255]);
    }

    #[test]
    fn transformed_copy_fill_replaces_every_pixel_inside_the_clip() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(128).expect("nonzero width"),
            height: NonZeroU32::new(128).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel transformed copy composite test"),
        );
        let extent = PageExtent::new(128.0, 128.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.scale(2.0, 2.0);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 64.0, 64.0),
            Rgba8 {
                red: 20,
                green: 80,
                blue: 180,
                alpha: 255,
            },
        );
        runtime
            .render(
                &scene.take_submission_scene().finish_submission(),
                &target,
                PixelFormat::Bgrx8,
                false,
            )
            .expect("initial composite render");

        scene.reset_clip();
        let tile = Rect::new(0.0, 0.0, 64.0, 64.0);
        scene.clip_rect(tile);
        let damage = Rect::new(0.0, 40.0, 36.0, 56.0);
        scene.clip_rect(damage);
        scene.save();
        scene.fill_rect_with_color(
            tile,
            Rgba8 {
                red: 255,
                green: 47,
                blue: 146,
                alpha: 255,
            },
        );
        scene.save();
        scene.translate(-64.0, 0.0);
        scene.save();
        scene.fill_composited_rect(
            Rect::new(64.0, 0.0, 128.0, 64.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
            1,
            1,
        );
        scene.restore();
        scene.restore();
        scene.restore();
        scene.reset_clip();
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgrx8,
                true,
            )
            .expect("transformed copy composite render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&pixels[(96 * 128 + 36) * 4..][..4], &[255, 255, 255, 255]);
        assert_eq!(&pixels[(32 * 128 + 36) * 4..][..4], &[180, 80, 20, 255]);
    }

    #[test]
    fn translated_page_tile_paints_opaque_background_in_local_target() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(3024).expect("nonzero width"),
            height: NonZeroU32::new(1024).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel translated page tile test"),
        );
        let extent = PageExtent::new(3024.0, 1024.0).expect("page tile extent");
        let local_tile = Rect::new(0.0, 0.0, 1512.0, 512.0);
        let global_tile = Rect::new(0.0, 2048.0, 1512.0, 2560.0);
        let document = Rect::new(0.0, 0.0, 1512.0, 7066.0);
        let white = Rgba8 {
            red: 255,
            green: 255,
            blue: 255,
            alpha: 255,
        };
        let mut scene = CherenkovScene::new(extent);
        scene.scale(2.0, 2.0);
        scene.reset_clip();
        scene.clip_rect(local_tile);
        scene.clip_rect(local_tile);
        scene.save();
        scene.save();
        scene.translate(0.0, -2048.0);
        scene.save();
        scene.set_composite_mode(1, 1);
        scene.fill_rect_with_color(global_tile, white);
        scene.set_composite_mode(2, 1);
        scene.fill_composited_rect(global_tile, white, 1, 1);
        scene.fill_composited_rect(document, white, 2, 1);
        for _ in 0..300 {
            scene.save();
            scene.clip_rect(Rect::new(72.0, 2048.0, 1512.0, 2560.0));
            scene.restore();
        }
        scene.restore();
        scene.restore();
        scene.restore();
        runtime
            .render(
                &scene.take_submission_scene().finish_submission(),
                &target,
                PixelFormat::Bgrx8,
                false,
            )
            .expect("translated page tile render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&pixels[(8 * 3024 + 8) * 4..][..4], &[255, 255, 255, 255]);
        assert_eq!(
            &pixels[(512 * 3024 + 1512) * 4..][..4],
            &[255, 255, 255, 255]
        );
        assert_eq!(
            &pixels[(1016 * 3024 + 3016) * 4..][..4],
            &[255, 255, 255, 255]
        );
    }

    #[test]
    fn copy_fill_preserves_pixels_outside_the_drawn_geometry() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel bounded copy composite test"),
        );
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut first = CherenkovScene::new(extent);
        first.fill_rect_with_color(
            Rect::new(0.0, 0.0, 32.0, 32.0),
            Rgba8 {
                red: 180,
                green: 80,
                blue: 20,
                alpha: 255,
            },
        );
        runtime
            .render(
                &first.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("initial copy target render");

        let mut second = CherenkovScene::new(extent);
        second.fill_composited_rect(
            Rect::new(8.0, 8.0, 24.0, 24.0),
            Rgba8 {
                red: 20,
                green: 100,
                blue: 220,
                alpha: 255,
            },
            1,
            1,
        );
        runtime
            .render(
                &second.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                true,
            )
            .expect("bounded copy render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&pixels[(4 * 32 + 4) * 4..][..4], &[20, 80, 180, 255]);
        assert_eq!(&pixels[(16 * 32 + 16) * 4..][..4], &[220, 100, 20, 255]);
        assert_eq!(&pixels[(28 * 32 + 28) * 4..][..4], &[20, 80, 180, 255]);
    }

    #[test]
    fn retina_tiled_copy_fill_covers_a_large_opaque_backing_store() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(3024).expect("nonzero width"),
            height: NonZeroU32::new(1024).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel retina tiled copy composite test"),
        );
        let extent = PageExtent::new(3024.0, 1024.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.scale(2.0, 2.0);
        let tile = Rect::new(0.0, 0.0, 1512.0, 512.0);
        scene.reset_clip();
        scene.clip_rect(tile);
        scene.clip_rect(tile);
        scene.save();
        scene.fill_rect_with_color(
            tile,
            Rgba8 {
                red: 255,
                green: 47,
                blue: 146,
                alpha: 255,
            },
        );
        scene.save();
        scene.translate(0.0, -512.0);
        scene.save();
        scene.fill_composited_rect(
            Rect::new(0.0, 512.0, 1512.0, 1024.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
            1,
            1,
        );
        scene.restore();
        scene.restore();
        scene.restore();
        scene.reset_clip();
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgrx8,
                false,
            )
            .expect("retina tiled copy composite render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        for pixel in pixels.as_chunks::<4>().0 {
            assert_eq!(pixel, &[255, 255, 255, 255]);
        }
    }

    #[test]
    fn plus_darker_matches_core_graphics_opaque_composition() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(runtime.device(), size, Some("Monel plus-darker test"));
        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 179,
                green: 153,
                blue: 128,
                alpha: 255,
            },
        );
        scene.fill_composited_rect(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 204,
                green: 179,
                blue: 153,
                alpha: 255,
            },
            11,
            1,
        );
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("plus-darker Cherenkov render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(
            &pixels[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4],
            &[26, 77, 128, 255]
        );
    }

    #[test]
    fn graphics_color_matrix_filters_a_complete_transparency_group() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel color matrix style test"),
        );
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_graphics_color_matrix([
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
        ]);
        scene.begin_transparency_layer(1.0);
        scene.fill_rect_with_color(
            Rect::new(8.0, 8.0, 24.0, 24.0),
            Rgba8 {
                red: 200,
                green: 40,
                blue: 20,
                alpha: 255,
            },
        );
        scene.end_transparency_layer();
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("color matrix style render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(
            &pixels[(16 * 32 + 16) * 4..(16 * 32 + 16) * 4 + 4],
            &[200, 40, 20, 255]
        );
        assert_eq!(
            &pixels[(2 * 32 + 2) * 4..(2 * 32 + 2) * 4 + 4],
            &[0, 0, 0, 0]
        );
    }

    #[test]
    fn converts_native_texture_to_luminance_mask() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let target =
            PageTexture::new_bgra(runtime.device(), size, Some("Monel luminance mask test"));
        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 200,
                green: 40,
                blue: 20,
                alpha: 128,
            },
        );
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("luminance mask source render");
        runtime
            .convert_to_luminance_mask(&target, PixelFormat::Bgra8)
            .expect("GPU luminance mask conversion");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(
            &pixels[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4],
            &[0, 0, 0, 36]
        );
    }

    #[test]
    fn component_transfer_filters_a_complete_transparency_group() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel component transfer test"),
        );
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        let transfer = Box::new(std::array::from_fn(|index| match index / 256 {
            0 => u8::MAX - u8::try_from(index).expect("red table index"),
            _ => u8::try_from(index % 256).expect("component table index"),
        }));
        scene.set_graphics_component_transfer(transfer);
        scene.begin_transparency_layer(1.0);
        scene.fill_rect_with_color(
            Rect::new(8.0, 8.0, 24.0, 24.0),
            Rgba8 {
                red: 200,
                green: 40,
                blue: 20,
                alpha: 255,
            },
        );
        scene.end_transparency_layer();
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("component transfer render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(
            &pixels[(16 * 32 + 16) * 4..(16 * 32 + 16) * 4 + 4],
            &[20, 40, 55, 255]
        );
    }

    #[test]
    fn drop_shadow_filter_preserves_source_and_adds_offset_alpha() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(
            runtime.device(),
            size,
            Some("Monel drop shadow filter test"),
        );
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_graphics_drop_shadow(
            12.0,
            8.0,
            4.0,
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
            1.0,
        );
        scene.begin_transparency_layer(1.0);
        scene.fill_rect_with_color(
            Rect::new(12.0, 12.0, 28.0, 28.0),
            Rgba8 {
                red: 20,
                green: 160,
                blue: 240,
                alpha: 255,
            },
        );
        scene.end_transparency_layer();
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Bgra8,
                false,
            )
            .expect("drop shadow filter render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(
            &pixels[(20 * 64 + 20) * 4..(20 * 64 + 20) * 4 + 4],
            &[240, 160, 20, 255]
        );
        let shadow = &pixels[(26 * 64 + 36) * 4..][..4];
        assert!(shadow[2] > 0);
        assert!(shadow[3] > 0);
    }

    #[test]
    fn hdr_rgba16f_preserves_extended_range_above_one() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let target = PageTexture::new_with_format(
            runtime.device(),
            size,
            Some("Monel HDR Rgba16F target"),
            wgpu::TextureFormat::Rgba16Float,
        );
        let mut scene = CherenkovScene::new(PageExtent::new(16.0, 16.0).expect("page extent"));
        scene.fill_rect_with_color_f32(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            ColorF32 {
                r: 3.0,
                g: 1.5,
                b: 0.5,
                a: 1.0,
                space: ColorSpace::LinearDisplayP3,
            },
        );
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Rgba16F,
                false,
            )
            .expect("HDR Rgba16F render");
        let pixels = readback_rgba16f(runtime.device(), runtime.queue(), &target);
        let center = pixels[8 * 16 + 8];
        assert!(center[0] > 2.9, "HDR red clamped: {center:?}");
        assert!(center[1] > 1.4, "HDR green clamped: {center:?}");
        assert!(
            (center[2] - 0.5).abs() < 0.05,
            "HDR blue mismatch: {center:?}"
        );
        assert!(
            (center[3] - 1.0).abs() < 0.01,
            "HDR alpha mismatch: {center:?}"
        );
    }

    #[test]
    fn rgb10a2_presents_ten_bit_display_p3_output() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let target = PageTexture::new_with_format(
            runtime.device(),
            size,
            Some("Monel RGB10A2 target"),
            wgpu::TextureFormat::Rgb10a2Unorm,
        );
        let mut scene = CherenkovScene::new(PageExtent::new(16.0, 16.0).expect("page extent"));
        scene.fill_rect_with_color_f32(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            ColorF32 {
                r: 1.0,
                g: 0.5,
                b: 0.25,
                a: 1.0,
                space: ColorSpace::DisplayP3,
            },
        );
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Rgb10,
                false,
            )
            .expect("RGB10A2 render");
        let pixels = readback_rgb10a2(runtime.device(), runtime.queue(), &target);
        let center = pixels[8 * 16 + 8];
        assert!(center[0] >= 1020, "10-bit red mismatch: {center:?}");
        assert!(
            (500..=525).contains(&center[1]),
            "10-bit green mismatch: {center:?}"
        );
        assert!(
            (245..=265).contains(&center[2]),
            "10-bit blue mismatch: {center:?}"
        );
        assert_eq!(center[3], 3, "2-bit alpha mismatch: {center:?}");
    }

    #[test]
    fn filtrate_gaussian_blur_and_analytic_box_shadow_render_on_gpu() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new(
            runtime.device(),
            size,
            Some("Monel filtrate blur + box shadow test"),
        );
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.draw_box_shadow(
            Rect::new(16.0, 16.0, 36.0, 36.0),
            RoundedRectRadii::from_single_radius(6.0),
            6.0,
            6.0,
            8.0,
            0.0,
            ColorF32::srgb(0.0, 0.0, 1.0, 1.0),
            false,
        );
        scene.set_graphics_gaussian_blur(2.0, 2.0);
        scene.begin_transparency_layer(1.0);
        scene.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        scene.fill_rounded_rect(
            Rect::new(16.0, 16.0, 36.0, 36.0),
            RoundedRectRadii::from_single_radius(6.0),
        );
        scene.end_transparency_layer();
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("filtrate blur + analytic box shadow render");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let center = &pixels[(26 * 64 + 26) * 4..][..4];
        assert!(
            center[1] > 200,
            "rounded rect center should be green: {center:?}"
        );
        let shadow = &pixels[(42 * 64 + 42) * 4..][..4];
        assert!(
            shadow[2] > 0 && shadow[3] > 0,
            "analytic box shadow missing: {shadow:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_dmabuf_allocate_upload_render_and_readback_roundtrip() {
        use std::os::fd::AsRawFd;

        use crate::scene::NativeImageDescriptor;

        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let allocated = runtime
            .allocate_external_image(16, 16, PixelFormat::Bgra8)
            .expect("allocate Linux Vulkan DMA-BUF");
        assert_eq!(allocated.width.get(), 16);
        assert_eq!(allocated.height.get(), 16);
        assert!(allocated.stride >= 16 * 4);

        let raw_fd = usize::try_from(allocated.fd.as_raw_fd()).expect("non-negative DMA-BUF fd");
        let descriptor = NativeImageDescriptor::from_bridge(
            raw_fd,
            allocated.width.get(),
            allocated.height.get(),
            allocated.format,
            allocated.modifier,
            allocated.stride,
            allocated.offset,
        );

        let mut uploaded = vec![0_u8; 16 * 16 * 4];
        for px in uploaded.as_chunks_mut::<4>().0 {
            *px = [20, 40, 220, 255];
        }
        unsafe { runtime.upload_external_image(descriptor, &uploaded) }
            .expect("upload to Linux DMA-BUF");
        let after_upload = unsafe { runtime.readback_external_image(descriptor) }
            .expect("readback uploaded Linux DMA-BUF");
        assert_eq!(after_upload, uploaded);

        let (target, format) = unsafe { runtime.import_native_render_target(descriptor) };
        let extent = PageExtent::new(16.0, 16.0).expect("extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(4.0, 4.0, 12.0, 12.0));
        runtime
            .render(&scene.finish_submission(), &target, format, true)
            .expect("render preserved onto Linux DMA-BUF");

        let after_render = unsafe { runtime.readback_external_image(descriptor) }
            .expect("readback rendered Linux DMA-BUF");
        assert_eq!(
            &after_render[0..4],
            &[20, 40, 220, 255],
            "outer corner should preserve uploaded BGRA pixel"
        );
        assert_eq!(
            &after_render[(8 * 16 + 8) * 4..][..4],
            &[0, 255, 0, 255],
            "center should contain rendered green BGRA pixel"
        );
    }

    #[test]
    fn unregistered_font_and_corrupted_font_fail_cleanly_without_poisoning_runtime() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        assert!(matches!(
            runtime.register_font(42, b"not-a-valid-ttf-font", 0),
            Err(RenderRuntimeError::Resource(_))
        ));

        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let target = PageTexture::new(
            runtime.device(),
            size,
            Some("Monel unregistered font test target"),
        );
        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let mut bad_scene = CherenkovScene::new(extent);
        bad_scene.draw_glyph_run(
            999_999,
            12.0,
            &[crate::scene::PositionedGlyph {
                glyph_id: 1,
                x: 2.0,
                y: 12.0,
            }],
            &[],
            0.0,
            0.0,
        );
        assert!(matches!(
            runtime.render(
                &bad_scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            ),
            Err(RenderRuntimeError::InvalidFont(999_999))
        ));

        // Verify a glyph run referencing a rejected font (id 42) skips the broken glyph run
        // instead of aborting the rest of the frame.
        let mut partial_scene = CherenkovScene::new(extent);
        partial_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 30,
                green: 140,
                blue: 220,
                alpha: 255,
            },
        );
        partial_scene.draw_glyph_run(
            42,
            12.0,
            &[crate::scene::PositionedGlyph {
                glyph_id: 1,
                x: 2.0,
                y: 12.0,
            }],
            &[],
            0.0,
            0.0,
        );
        runtime
            .render(
                &partial_scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("rejected font registration must not abort scene rendering");
        let partial_pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&partial_pixels[0..4], &[30, 140, 220, 255]);

        // Verify the render thread remains healthy after both error paths.
        let mut recovery_scene = CherenkovScene::new(extent);
        recovery_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 12,
                green: 200,
                blue: 80,
                alpha: 255,
            },
        );
        runtime
            .render(
                &recovery_scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("runtime must recover after rejected font operations");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&pixels[0..4], &[12, 200, 80, 255]);
    }

    #[test]
    fn luminance_mask_rejects_unsupported_hdr_and_ten_bit_formats() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(8).expect("nonzero width"),
            height: NonZeroU32::new(8).expect("nonzero height"),
        };
        let hdr_target = PageTexture::new_with_format(
            runtime.device(),
            size,
            Some("Monel unsupported luminance mask hdr"),
            wgpu::TextureFormat::Rgba16Float,
        );
        assert!(matches!(
            runtime.convert_to_luminance_mask(&hdr_target, PixelFormat::Rgba16F),
            Err(RenderRuntimeError::UnsupportedFormat(PixelFormat::Rgba16F))
        ));

        let ten_bit_target = PageTexture::new_with_format(
            runtime.device(),
            size,
            Some("Monel unsupported luminance mask rgb10"),
            wgpu::TextureFormat::Rgb10a2Unorm,
        );
        assert!(matches!(
            runtime.convert_to_luminance_mask(&ten_bit_target, PixelFormat::Rgb10),
            Err(RenderRuntimeError::UnsupportedFormat(PixelFormat::Rgb10))
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_dmabuf_rejects_zero_oversized_and_mismatched_uploads() {
        use std::os::fd::AsRawFd;

        use crate::scene::NativeImageDescriptor;

        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        assert!(matches!(
            runtime.allocate_external_image(0, 16, PixelFormat::Bgra8),
            Err(RenderRuntimeError::ExternalImage(_))
        ));
        assert!(matches!(
            runtime.allocate_external_image(16, 0, PixelFormat::Bgra8),
            Err(RenderRuntimeError::ExternalImage(_))
        ));
        assert!(matches!(
            runtime.allocate_external_image(u32::MAX, 16, PixelFormat::Bgra8),
            Err(RenderRuntimeError::ExternalImage(_))
        ));
        assert!(matches!(
            runtime.allocate_external_image(16, u32::MAX, PixelFormat::Bgra8),
            Err(RenderRuntimeError::ExternalImage(_))
        ));

        let allocated = runtime
            .allocate_external_image(8, 8, PixelFormat::Bgra8)
            .expect("allocate valid Linux DMA-BUF");
        let raw_fd = usize::try_from(allocated.fd.as_raw_fd()).expect("non-negative DMA-BUF fd");
        let descriptor = NativeImageDescriptor::from_bridge(
            raw_fd,
            allocated.width.get(),
            allocated.height.get(),
            allocated.format,
            allocated.modifier,
            allocated.stride,
            allocated.offset,
        );
        assert!(matches!(
            unsafe { runtime.upload_external_image(descriptor, &[0_u8; 16]) },
            Err(RenderRuntimeError::ExternalImage(_))
        ));
        assert!(matches!(
            unsafe { runtime.upload_external_image(descriptor, &[0_u8; 8 * 8 * 4 + 4]) },
            Err(RenderRuntimeError::ExternalImage(_))
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[should_panic(expected = "DMA-BUF")]
    fn linux_dmabuf_import_rejects_closed_file_descriptor() {
        use std::os::fd::{FromRawFd, IntoRawFd};

        use crate::scene::NativeImageDescriptor;

        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let allocated = runtime
            .allocate_external_image(8, 8, PixelFormat::Bgra8)
            .expect("allocate temporary Linux DMA-BUF");
        let raw_fd = allocated.fd.into_raw_fd();
        // Close the fd before attempting import so Vulkan/dup sees EBADF.
        drop(unsafe { std::os::fd::OwnedFd::from_raw_fd(raw_fd) });
        let descriptor = NativeImageDescriptor::from_bridge(
            usize::try_from(raw_fd).expect("non-negative fd"),
            allocated.width.get(),
            allocated.height.get(),
            allocated.format,
            allocated.modifier,
            allocated.stride,
            allocated.offset,
        );
        let _ = unsafe { runtime.import_native_render_target(descriptor) };
    }

    #[test]
    fn rapid_runtime_create_render_and_drop_teardown_cycles_succeed() {
        let size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        for cycle in 0..6_u8 {
            let runtime = RenderRuntime::new().expect("create Monel render runtime");
            let target =
                PageTexture::new(runtime.device(), size, Some("Monel teardown cycle target"));
            let mut scene = CherenkovScene::new(extent);
            let red = 40_u8.saturating_add(cycle.saturating_mul(30));
            scene.fill_rect_with_color(
                Rect::new(0.0, 0.0, 32.0, 32.0),
                Rgba8 {
                    red,
                    green: 90,
                    blue: 180,
                    alpha: 255,
                },
            );
            runtime
                .render(
                    &scene.finish_submission(),
                    &target,
                    PixelFormat::Rgba8,
                    false,
                )
                .expect("render in teardown cycle");
            let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
            assert_eq!(&pixels[(16 * 32 + 16) * 4..][..4], &[red, 90, 180, 255]);
            drop(target);
            drop(runtime);
        }
    }

    #[test]
    fn css_mask_image_inside_overflow_hidden_clips_properly() {
        let size = RenderSize {
            width: NonZeroU32::new(80).expect("nonzero width"),
            height: NonZeroU32::new(80).expect("nonzero height"),
        };
        let extent = PageExtent::new(80.0, 80.0).expect("page extent");
        let runtime = RenderRuntime::new().expect("real Monel render runtime");

        let white = Rgba8 {
            red: 255,
            green: 255,
            blue: 255,
            alpha: 255,
        };
        let icon_gray = Rgba8 {
            red: 64,
            green: 66,
            blue: 68,
            alpha: 255,
        };
        let mask_black = Rgba8 {
            red: 0,
            green: 0,
            blue: 0,
            alpha: 255,
        };

        // Case A: overflow:hidden rect clip around paintBackgroundForFragments and
        // paintMaskForFragments inside an isolated RenderLayer transparency group.
        // Case B: overflow:hidden + border-radius (rect clip + rounded-rect clip).
        // Case C: non-nested overlapping rect clip + rounded-rect clip around DestIn.
        for (label, use_rounded, offset_rounded) in [
            ("overflow_hidden_rect", false, false),
            ("overflow_hidden_border_radius", true, false),
            ("overflow_hidden_partial_overlap_clips", true, true),
        ] {
            let target = PageTexture::new(runtime.device(), size, Some(label));
            let mut scene = CherenkovScene::new(extent);
            scene.fill_rect_with_color(Rect::new(0.0, 0.0, 80.0, 80.0), white);

            // RenderLayer::beginTransparencyLayers
            scene.save();
            scene.clip_rect(Rect::new(10.0, 10.0, 60.0, 60.0));
            scene.begin_transparency_layer(1.0);

            // RenderLayer::paintBackgroundForFragments
            scene.save();
            scene.clip_rect(Rect::new(10.0, 10.0, 60.0, 60.0));
            if use_rounded {
                let rr = if offset_rounded {
                    Rect::new(12.0, 12.0, 64.0, 64.0)
                } else {
                    Rect::new(10.0, 10.0, 60.0, 60.0)
                };
                scene.clip_rounded_rect(rr, RoundedRectRadii::from_single_radius(6.0));
            }
            scene.fill_rect_with_color(Rect::new(15.0, 15.0, 55.0, 55.0), icon_gray);
            scene.restore();

            // RenderLayer::paintMaskForFragments -> RenderBox::paintMaskImages
            scene.save();
            scene.clip_rect(Rect::new(10.0, 10.0, 60.0, 60.0));
            if use_rounded {
                let rr = if offset_rounded {
                    Rect::new(12.0, 12.0, 64.0, 64.0)
                } else {
                    Rect::new(10.0, 10.0, 60.0, 60.0)
                };
                scene.clip_rounded_rect(rr, RoundedRectRadii::from_single_radius(6.0));
            }
            scene.set_composite_mode(7 /* DestinationIn */, 1 /* Normal */);
            scene.begin_transparency_layer(1.0);
            // Horizontal mask bar in the middle of the icon; top/bottom must be masked out!
            scene.fill_rect_with_color(Rect::new(20.0, 30.0, 50.0, 40.0), mask_black);
            scene.end_transparency_layer();
            scene.restore();

            scene.end_transparency_layer();
            scene.restore();

            runtime
                .render(
                    &scene.finish_submission(),
                    &target,
                    PixelFormat::Rgba8,
                    false,
                )
                .expect("render masked icon inside overflow:hidden");
            let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
            let px = |x: usize, y: usize| -> [u8; 4] {
                let i = (y * 80 + x) * 4;
                [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
            };

            // Inside the mask bar (35, 35) must remain icon gray.
            assert_eq!(
                px(35, 35),
                [64, 66, 68, 255],
                "{label}: pixel inside mask bar must keep icon color"
            );
            // Inside the icon background rect (35, 20) but OUTSIDE the mask bar must
            // be masked out to the white page background (NOT a solid gray square!).
            assert_eq!(
                px(35, 20),
                [255, 255, 255, 255],
                "{label}: pixel outside mask bar must reveal white background"
            );
            // Outside the icon rect entirely (5, 5) must stay white.
            assert_eq!(
                px(5, 5),
                [255, 255, 255, 255],
                "{label}: page background outside clip must stay white"
            );
        }
    }

    #[test]
    fn clipped_clear_rect_and_multiply_blend_against_existing_destination() {
        let size = RenderSize {
            width: NonZeroU32::new(80).expect("nonzero width"),
            height: NonZeroU32::new(80).expect("nonzero height"),
        };
        let extent = PageExtent::new(80.0, 80.0).expect("page extent");
        let runtime = RenderRuntime::new().expect("real Monel render runtime");

        let target = PageTexture::new(runtime.device(), size, Some("clipped_blends"));
        let mut scene = CherenkovScene::new(extent);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 80.0, 80.0),
            Rgba8 {
                red: 200,
                green: 100,
                blue: 50,
                alpha: 255,
            },
        );
        scene.save();
        scene.clip_rect(Rect::new(10.0, 10.0, 40.0, 40.0));
        scene.clear_rect(Rect::new(0.0, 0.0, 80.0, 80.0));
        scene.restore();

        scene.save();
        scene.clip_rect(Rect::new(50.0, 10.0, 70.0, 40.0));
        scene.set_composite_mode(2 /* SourceOver */, 2 /* Multiply */);
        scene.fill_rect_with_color(
            Rect::new(40.0, 0.0, 80.0, 80.0),
            Rgba8 {
                red: 255,
                green: 0,
                blue: 255,
                alpha: 255,
            },
        );
        scene.restore();

        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("render clipped clear_rect and Multiply");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 80 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        assert_eq!(
            px(25, 25),
            [0, 0, 0, 0],
            "clear_rect inside clip must clear"
        );
        assert_eq!(
            px(5, 5),
            [200, 100, 50, 255],
            "clear_rect must not affect pixels outside clip"
        );
        assert_eq!(
            px(60, 25),
            [200, 0, 50, 255],
            "Multiply inside clip must blend with existing destination"
        );
        assert_eq!(
            px(45, 25),
            [200, 100, 50, 255],
            "Multiply must not affect pixels outside clip"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn css_external_image_mask_inside_overflow_hidden_border_radius_clips_properly() {
        use std::os::fd::AsRawFd;

        use crate::scene::{ExternalImageDraw, NativeImageDescriptor, Transform2d};

        let size = RenderSize {
            width: NonZeroU32::new(80).expect("nonzero width"),
            height: NonZeroU32::new(80).expect("nonzero height"),
        };
        let extent = PageExtent::new(80.0, 80.0).expect("page extent");
        let runtime = RenderRuntime::new().expect("real Monel render runtime");

        let mask = runtime
            .allocate_external_image(40, 40, PixelFormat::Rgba8)
            .expect("allocate external mask DMA-BUF");
        let mut mask_bytes = vec![0_u8; 40 * 40 * 4];
        for y in 15..25 {
            for x in 5..35 {
                let offset = (y * 40 + x) * 4;
                mask_bytes[offset..offset + 4].copy_from_slice(&[0, 0, 0, 255]);
            }
        }
        let descriptor = NativeImageDescriptor::from_bridge(
            usize::try_from(mask.fd.as_raw_fd()).expect("non-negative DMA-BUF fd"),
            mask.width.get(),
            mask.height.get(),
            mask.format,
            mask.modifier,
            mask.stride,
            mask.offset,
        );
        unsafe { runtime.upload_external_image(descriptor, &mask_bytes) }
            .expect("upload external mask pixels");

        let target = PageTexture::new(
            runtime.device(),
            size,
            Some("external_mask_overflow_hidden_border_radius"),
        );
        let clip = Rect::new(10.0, 10.0, 60.0, 60.0);
        let radii = RoundedRectRadii::from_single_radius(6.0);
        let mut scene = CherenkovScene::new(extent);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 80.0, 80.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        scene.save();
        scene.clip_rect(clip);
        scene.begin_transparency_layer(1.0);

        scene.save();
        scene.clip_rect(clip);
        scene.clip_rounded_rect(clip, radii);
        scene.fill_rect_with_color(
            Rect::new(15.0, 15.0, 55.0, 55.0),
            Rgba8 {
                red: 64,
                green: 66,
                blue: 68,
                alpha: 255,
            },
        );
        scene.restore();

        scene.save();
        scene.clip_rect(clip);
        scene.clip_rounded_rect(clip, radii);
        scene.set_composite_mode(7 /* DestinationIn */, 1 /* Normal */);
        scene.begin_transparency_layer(1.0);
        scene.draw_external_image(
            descriptor,
            ExternalImageDraw {
                destination: Rect::new(15.0, 15.0, 55.0, 55.0),
                image_transform: Transform2d {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 1.0,
                    e: 15.0,
                    f: 15.0,
                },
                interpolation_quality: 0,
                composite_operator: 2,
                blend_mode: 1,
            },
        );
        scene.end_transparency_layer();
        scene.restore();

        scene.end_transparency_layer();
        scene.restore();

        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("render external image mask inside overflow:hidden + border-radius");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 80 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        assert_eq!(px(35, 35), [64, 66, 68, 255], "inside external mask band");
        assert_eq!(
            px(35, 20),
            [255, 255, 255, 255],
            "outside external mask band must be masked out to white"
        );
    }

    #[test]
    fn bug_a_src_in_src_out_dest_atop_under_overlapping_clips_render_accurately() {
        let size = RenderSize {
            width: NonZeroU32::new(80).expect("nonzero width"),
            height: NonZeroU32::new(80).expect("nonzero height"),
        };
        let extent = PageExtent::new(80.0, 80.0).expect("page extent");
        let runtime = RenderRuntime::new().expect("real Monel render runtime");

        let dst_color = Rgba8 {
            red: 200,
            green: 100,
            blue: 40,
            alpha: 255,
        };
        let src_color = Rgba8 {
            red: 20,
            green: 160,
            blue: 220,
            alpha: 255,
        };

        // Test SrcIn (3), SrcOut (4), and DestAtop (9) under 2 irreducible
        // overlapping clips (Rect + offset RoundedRect) both at top-level and
        // inside an explicit transparency group.
        for (label, op_code, inside_group, expected_inside_both, expected_outside_src) in [
            ("src_in_top", 3_u8, false, [20, 160, 220, 255], [0, 0, 0, 0]),
            (
                "src_in_group",
                3_u8,
                true,
                [20, 160, 220, 255],
                [0, 0, 0, 0],
            ),
            ("src_out_top", 4_u8, false, [0, 0, 0, 0], [0, 0, 0, 0]),
            (
                "dest_atop_top",
                9_u8,
                false,
                [200, 100, 40, 255],
                [0, 0, 0, 0],
            ),
        ] {
            let target = PageTexture::new(runtime.device(), size, Some(label));
            let mut scene = CherenkovScene::new(extent);
            if inside_group {
                scene.begin_transparency_layer(1.0);
            }
            // Paint destination over the entire surface.
            scene.fill_rect_with_color(Rect::new(0.0, 0.0, 80.0, 80.0), dst_color);

            // Apply two irreducible overlapping clips: Rect(10..60) and
            // RoundedRect(15..65, r=6).
            scene.save();
            scene.clip_rect(Rect::new(10.0, 10.0, 60.0, 60.0));
            scene.clip_rounded_rect(
                Rect::new(15.0, 15.0, 65.0, 65.0),
                RoundedRectRadii::from_single_radius(6.0),
            );
            scene.set_composite_mode(op_code, 1 /* Normal */);
            scene.begin_transparency_layer(1.0);
            // Source covers (20..50, 20..40) inside the clip intersection.
            scene.fill_rect_with_color(Rect::new(20.0, 20.0, 50.0, 40.0), src_color);
            scene.end_transparency_layer();
            scene.restore();

            if inside_group {
                scene.end_transparency_layer();
            }

            runtime
                .render(
                    &scene.finish_submission(),
                    &target,
                    PixelFormat::Rgba8,
                    false,
                )
                .expect("render multi-clip destructive blend without panic");
            let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
            let px = |x: usize, y: usize| -> [u8; 4] {
                let i = (y * 80 + x) * 4;
                [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
            };

            let approx_eq = |actual: [u8; 4], expected: [u8; 4], msg: &str| {
                for c in 0..4 {
                    assert!(
                        actual[c].abs_diff(expected[c]) <= 1,
                        "{label}: {msg} channel {c}: actual={actual:?} expected={expected:?}"
                    );
                }
            };

            // Pixel inside both clips AND inside source (35, 30).
            approx_eq(px(35, 30), expected_inside_both, "inside src+clip");
            // Pixel inside both clips but OUTSIDE source (35, 50) must be cleared
            // by destructive SrcIn/SrcOut/DestAtop.
            assert_eq!(
                px(35, 50),
                expected_outside_src,
                "{label}: inside clip, outside src"
            );
            // Pixel outside the Rect clip (5, 5) must preserve destination.
            approx_eq(px(5, 5), [200, 100, 40, 255], "outside rect clip");
            // Pixel inside Rect(10..60) but OUTSIDE RoundedRect(15..65) at (12, 30)
            // must ALSO preserve destination!
            approx_eq(
                px(12, 30),
                [200, 100, 40, 255],
                "outside rounded clip must preserve destination",
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn bug_b_external_image_under_cached_path_clip_never_samples_atlas_origin() {
        use std::os::fd::AsRawFd;

        use kurbo::{Point, RoundedRect, Shape as _};

        use crate::scene::{ExternalImageDraw, NativeImageDescriptor, Transform2d};

        let size = RenderSize {
            width: NonZeroU32::new(80).expect("nonzero width"),
            height: NonZeroU32::new(80).expect("nonzero height"),
        };
        let extent = PageExtent::new(80.0, 80.0).expect("page extent");
        let runtime = RenderRuntime::new().expect("real Monel render runtime");

        let push_rounded_path_clip = |scene: &mut CherenkovScene| {
            let rr = RoundedRect::from_rect(
                Rect::new(10.0, 10.0, 70.0, 70.0),
                RoundedRectRadii::from_single_radius(8.0),
            );
            scene.begin_path();
            for el in rr.path_elements(0.1) {
                match el {
                    kurbo::PathEl::MoveTo(p) => scene.path_move_to(p),
                    kurbo::PathEl::LineTo(p) => scene.path_line_to(p),
                    kurbo::PathEl::QuadTo(c, p) => scene.path_quad_to(c, p),
                    kurbo::PathEl::CurveTo(c1, c2, p) => scene.path_curve_to(c1, c2, p),
                    kurbo::PathEl::ClosePath => scene.path_close(),
                }
            }
            scene.clip_path(false);
        };

        // Frame 1: populate atlas origin (0, 0) with a small path mask and cache
        // the rounded-rect path clip at a non-zero atlas cell origin.
        let warmup_target = PageTexture::new(runtime.device(), size, Some("bug_b_warmup"));
        let mut warmup = CherenkovScene::new(extent);
        warmup.save();
        warmup.begin_path();
        warmup.path_move_to(Point::new(2.0, 2.0));
        warmup.path_line_to(Point::new(10.0, 2.0));
        warmup.path_line_to(Point::new(2.0, 10.0));
        warmup.path_close();
        warmup.clip_path(false);
        warmup.fill_rect_with_color(
            Rect::new(0.0, 0.0, 12.0, 12.0),
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
        );
        warmup.restore();
        warmup.save();
        push_rounded_path_clip(&mut warmup);
        warmup.fill_rect_with_color(
            Rect::new(10.0, 10.0, 70.0, 70.0),
            Rgba8 {
                red: 200,
                green: 200,
                blue: 200,
                alpha: 255,
            },
        );
        warmup.restore();
        runtime
            .render(
                &warmup.finish_submission(),
                &warmup_target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("render warmup frame");

        // Frame 2: draw a solid green ExternalImage under the exact same cached
        // Path clip (reproducing Bilibili video cards and GitHub avatar).
        let img = runtime
            .allocate_external_image(60, 60, PixelFormat::Rgba8)
            .expect("allocate green DMA-BUF thumbnail");
        let mut bytes = vec![0_u8; 60 * 60 * 4];
        for px in bytes.as_chunks_mut::<4>().0 {
            *px = [20, 180, 60, 255];
        }
        let descriptor = NativeImageDescriptor::from_bridge(
            usize::try_from(img.fd.as_raw_fd()).expect("non-negative fd"),
            img.width.get(),
            img.height.get(),
            img.format,
            img.modifier,
            img.stride,
            img.offset,
        );
        unsafe { runtime.upload_external_image(descriptor, &bytes) }
            .expect("upload green thumbnail");

        let target = PageTexture::new(runtime.device(), size, Some("bug_b_thumbnail"));
        let mut scene = CherenkovScene::new(extent);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 80.0, 80.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        scene.save();
        push_rounded_path_clip(&mut scene);
        scene.draw_external_image(
            descriptor,
            ExternalImageDraw {
                destination: Rect::new(10.0, 10.0, 70.0, 70.0),
                image_transform: Transform2d {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 1.0,
                    e: 10.0,
                    f: 10.0,
                },
                interpolation_quality: 0,
                composite_operator: 2,
                blend_mode: 1,
            },
        );
        scene.restore();
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("render external image under cached path clip");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 80 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        assert_eq!(
            px(40, 40),
            [20, 180, 60, 255],
            "center of path-clipped ExternalImage must remain solid green (not atlas origin)"
        );
        assert_eq!(
            px(18, 18),
            [20, 180, 60, 255],
            "upper-left interior of path-clipped ExternalImage must remain solid green"
        );
        assert_eq!(
            px(11, 11),
            [255, 255, 255, 255],
            "corner outside rounded path clip must remain white"
        );
    }

    #[test]
    fn bug_d_rounded_rect_clip_with_inner_clip_out_path_preserves_rounded_corners() {
        use kurbo::{RoundedRect, Shape as _};

        let size = RenderSize {
            width: NonZeroU32::new(80).expect("nonzero width"),
            height: NonZeroU32::new(80).expect("nonzero height"),
        };
        let extent = PageExtent::new(80.0, 80.0).expect("page extent");
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let target = PageTexture::new(runtime.device(), size, Some("bug_d_rounded_border"));

        let mut scene = CherenkovScene::new(extent);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 80.0, 80.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        // Reproduces WebCore BorderPainter for `border: 2px solid #d9dce0; border-radius: 20px`:
        // outer analytic clip_rounded_rect + inner clip_out_path + filled border rect.
        scene.save();
        scene.clip_rounded_rect(
            Rect::new(10.0, 10.0, 70.0, 70.0),
            RoundedRectRadii::from_single_radius(20.0),
        );
        let inner = RoundedRect::from_rect(
            Rect::new(12.0, 12.0, 68.0, 68.0),
            RoundedRectRadii::from_single_radius(18.0),
        );
        scene.begin_path();
        for el in inner.path_elements(0.1) {
            match el {
                kurbo::PathEl::MoveTo(p) => scene.path_move_to(p),
                kurbo::PathEl::LineTo(p) => scene.path_line_to(p),
                kurbo::PathEl::QuadTo(c, p) => scene.path_quad_to(c, p),
                kurbo::PathEl::CurveTo(c1, c2, p) => scene.path_curve_to(c1, c2, p),
                kurbo::PathEl::ClosePath => scene.path_close(),
            }
        }
        scene.clip_out_path();
        scene.fill_rect_with_color(
            Rect::new(10.0, 10.0, 70.0, 70.0),
            Rgba8 {
                red: 217,
                green: 220,
                blue: 224,
                alpha: 255,
            },
        );
        scene.restore();

        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("render rounded border with clip_rounded_rect + clip_out_path");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 80 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        // Corner pixel outside the 20px outer radius (11, 11) MUST stay white,
        // NOT a solid grey corner triangle!
        assert_eq!(
            px(11, 11),
            [255, 255, 255, 255],
            "outer corner outside rounded border radius must remain white"
        );
        // Top border edge pixel (40, 11) must be border grey.
        assert_eq!(
            px(40, 11),
            [217, 220, 224, 255],
            "top border edge must render border color"
        );
        // Interior pixel (40, 40) must remain white.
        assert_eq!(px(40, 40), [255, 255, 255, 255], "interior must stay white");
    }

    #[test]
    fn bgrx8_display_p3_preserve_and_surface_cache_keep_white_tile_pixels() {
        let runtime = RenderRuntime::new().expect("create GPU runtime");
        let tile_size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let tile = PageTexture::new(runtime.device(), tile_size, Some("display-p3-bgrx-tile"));

        let mut initial = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        initial.fill_rect_with_color(
            Rect::new(0.0, 0.0, 64.0, 64.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        runtime
            .render_with_color_space(
                &initial.finish_submission(),
                &tile,
                PixelFormat::Bgrx8,
                ColorSpace::DisplayP3,
                1.0,
                false,
            )
            .expect("render initial Display P3 BGRX tile");

        // Interleave a differently sized target to exercise the multi-size surface cache.
        let other_size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(48).expect("nonzero height"),
        };
        let other = PageTexture::new(runtime.device(), other_size, Some("other-size-tile"));
        let mut other_scene =
            CherenkovScene::new(PageExtent::new(32.0, 48.0).expect("page extent"));
        other_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 32.0, 48.0),
            Rgba8 {
                red: 16,
                green: 32,
                blue: 48,
                alpha: 255,
            },
        );
        runtime
            .render_with_color_space_pipelined(
                &other_scene.finish_submission(),
                &other,
                PixelFormat::Bgrx8,
                ColorSpace::DisplayP3,
                1.0,
                false,
            )
            .expect("render interleaved tile");

        // Preserve the Display P3 BGRX tile while painting a small accent rect.
        let mut partial = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        partial.fill_rect_with_color(
            Rect::new(4.0, 4.0, 16.0, 16.0),
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
        );
        runtime
            .render_with_color_space_pipelined(
                &partial.finish_submission(),
                &tile,
                PixelFormat::Bgrx8,
                ColorSpace::DisplayP3,
                1.0,
                true,
            )
            .expect("preserve Display P3 BGRX tile");
        runtime.wait_for_idle().expect("wait for pipelined render");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &tile);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        assert_eq!(
            px(40, 40),
            [255, 255, 255, 255],
            "preserved Display P3 BGRX background pixel must remain white"
        );
        // sRGB (255, 0, 0) encoded in Display P3 is approximately (234, 51, 35, 255).
        let accent = px(8, 8);
        assert!(
            accent[0] >= 225 && accent[1] <= 60 && accent[2] <= 45 && accent[3] == 255,
            "unexpected Display P3 red pixel: {accent:?}"
        );
    }

    #[test]
    fn nested_filtered_images_evaluate_in_topological_order_without_panicking() {
        let runtime = RenderRuntime::new().expect("create GPU runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("nested-filter-target"));

        // Outer filtered transparency layer (invert) wrapping an inner filtered
        // transparency layer (brightness), matching CSS `filter: brightness(0) invert(100%)`
        // inside a composited filtered group on browserbench.org.
        let mut scene = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        let invert_matrix = [
            -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
        ];
        let zero_brightness_matrix = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
        ];
        scene.set_graphics_color_matrix(invert_matrix);
        scene.begin_transparency_layer(1.0);
        scene.set_graphics_color_matrix(zero_brightness_matrix);
        scene.begin_transparency_layer(1.0);
        scene.fill_rect_with_color(
            Rect::new(8.0, 8.0, 56.0, 56.0),
            Rgba8 {
                red: 120,
                green: 80,
                blue: 40,
                alpha: 255,
            },
        );
        scene.end_transparency_layer();
        scene.end_transparency_layer();

        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("nested filtered images must render without panicking");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        // Brightness(0) turns RGB -> (0,0,0), then Invert(100%) turns (0,0,0) -> (255,255,255).
        assert_eq!(
            px(32, 32),
            [255, 255, 255, 255],
            "nested brightness(0) + invert(100%) must render white"
        );
    }

    #[test]
    fn cached_image_batches_as_pure_vector_and_renders_exact_pixels() {
        use super::is_pure_vector_slice;
        use crate::scene::{CachedImageDraw, Transform2d};

        let runtime = RenderRuntime::new().expect("create GPU runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("cached-image-test"));

        // 2x2 BGRA8 image: top-left red (B=0,G=0,R=255,A=255), top-right green, bottom-left blue, bottom-right yellow.
        let bgra_pixels: [u8; 16] = [
            0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 0, 255, 255, 255,
        ];
        assert!(!runtime.has_cached_image(42));
        assert!(
            runtime
                .register_cached_image(
                    42,
                    2,
                    2,
                    &bgra_pixels,
                    PixelFormat::Bgra8,
                    ColorSpace::Srgb,
                    true,
                )
                .expect("register cached BGRA8 image")
        );
        assert!(runtime.has_cached_image(42));

        let mut scene = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 64.0, 64.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        // Scale 2x2 image to 20x20 at (10, 10) with nearest sampling.
        scene.draw_cached_image(CachedImageDraw {
            image_id: 42,
            destination: Rect::new(10.0, 10.0, 30.0, 30.0),
            image_transform: Transform2d {
                a: 10.0,
                b: 0.0,
                c: 0.0,
                d: 10.0,
                e: 10.0,
                f: 10.0,
            },
            interpolation_quality: 1,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: true,
        });
        let submission = scene.finish_submission();
        assert!(
            is_pure_vector_slice(&submission.program.ops),
            "Normal-blend CachedImage must batch inside the pure vector Picture path"
        );

        runtime
            .render(&submission, &target, PixelFormat::Rgba8, false)
            .expect("render cached image");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        assert_eq!(px(15, 15), [255, 0, 0, 255], "top-left quadrant red");
        assert_eq!(px(25, 15), [0, 255, 0, 255], "top-right quadrant green");
        assert_eq!(px(15, 25), [0, 0, 255, 255], "bottom-left quadrant blue");
        assert_eq!(
            px(25, 25),
            [255, 255, 0, 255],
            "bottom-right quadrant yellow"
        );
        assert_eq!(px(2, 2), [255, 255, 255, 255], "outside remains white");

        runtime.unregister_cached_image(42);
        assert!(!runtime.has_cached_image(42));
    }

    #[test]
    fn leading_full_clear_and_opaque_fill_skip_backdrop_and_render_exact_pixels() {
        use super::{ProgramOverwrite, analyze_program_overwrite};
        let runtime = RenderRuntime::new().expect("create GPU runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("overwrite-elision-test"));

        // Frame 1: fill entire target solid red.
        let mut frame1 = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        frame1.fill_rect_with_color(
            Rect::new(0.0, 0.0, 64.0, 64.0),
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
        );
        runtime
            .render(
                &frame1.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("render red frame");

        // Frame 2: preserve_contents=true, but starts with full clear_rect + small green rect.
        let mut frame2 = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        frame2.clear_rect(Rect::new(0.0, 0.0, 64.0, 64.0));
        frame2.fill_rect_with_color(
            Rect::new(20.0, 20.0, 44.0, 44.0),
            Rgba8 {
                red: 0,
                green: 200,
                blue: 0,
                alpha: 255,
            },
        );
        let sub2 = frame2.finish_submission();
        assert_eq!(
            analyze_program_overwrite(&sub2.program.ops, size),
            ProgramOverwrite::LeadingFullClear
        );
        runtime
            .render(&sub2, &target, PixelFormat::Rgba8, true)
            .expect("render leading full clear frame");
        let pixels2 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px2 = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [pixels2[i], pixels2[i + 1], pixels2[i + 2], pixels2[i + 3]]
        };
        assert_eq!(
            px2(4, 4),
            [0, 0, 0, 0],
            "cleared region must be transparent"
        );
        assert_eq!(
            px2(32, 32),
            [0, 200, 0, 255],
            "green rect must render cleanly"
        );

        // Frame 3: preserve_contents=true, starts with full opaque blue fill inside full clip.
        let mut frame3 = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        frame3.clip_rect(Rect::new(0.0, 0.0, 64.0, 64.0));
        frame3.fill_rect_with_color(
            Rect::new(0.0, 0.0, 64.0, 64.0),
            Rgba8 {
                red: 0,
                green: 40,
                blue: 220,
                alpha: 255,
            },
        );
        let sub3 = frame3.finish_submission();
        assert_eq!(
            analyze_program_overwrite(&sub3.program.ops, size),
            ProgramOverwrite::FullOpaqueFill
        );
        runtime
            .render(&sub3, &target, PixelFormat::Rgba8, true)
            .expect("render leading opaque fill frame");
        let pixels3 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px3 = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [pixels3[i], pixels3[i + 1], pixels3[i + 2], pixels3[i + 3]]
        };
        assert_eq!(
            px3(4, 4),
            [0, 40, 220, 255],
            "opaque fill must cover entire target"
        );
        assert_eq!(
            px3(32, 32),
            [0, 40, 220, 255],
            "opaque fill must overwrite previous green"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn scoped_dirty_rect_and_pure_source_over_preserve_outside_pixels() {
        use super::{ProgramOverwrite, ScissorRect, analyze_program_overwrite};
        let runtime = RenderRuntime::new().expect("create GPU runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("scoped-partial-present-test"));

        // Frame 1: solid red background across 64x64.
        let mut frame1 = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        frame1.fill_rect_with_color(
            Rect::new(0.0, 0.0, 64.0, 64.0),
            Rgba8 {
                red: 240,
                green: 20,
                blue: 10,
                alpha: 255,
            },
        );
        runtime
            .render(
                &frame1.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("render base red frame");

        // Frame 2: ScopedLeadingClear on integer dirty rect [16, 16, 48, 48].
        let mut frame2 = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        frame2.clip_rect(Rect::new(16.0, 16.0, 48.0, 48.0));
        frame2.clear_rect(Rect::new(16.0, 16.0, 48.0, 48.0));
        frame2.fill_rect_with_color(
            Rect::new(24.0, 24.0, 40.0, 40.0),
            Rgba8 {
                red: 0,
                green: 220,
                blue: 0,
                alpha: 255,
            },
        );
        let sub2 = frame2.finish_submission();
        assert_eq!(
            analyze_program_overwrite(&sub2.program.ops, size),
            ProgramOverwrite::ScopedLeadingClear(ScissorRect {
                x: 16,
                y: 16,
                width: 32,
                height: 32,
            })
        );
        runtime
            .render(&sub2, &target, PixelFormat::Rgba8, true)
            .expect("render scoped leading clear frame");
        let pixels2 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        assert_eq!(px(&pixels2, 4, 4), [240, 20, 10, 255]);
        assert_eq!(px(&pixels2, 18, 18), [0, 0, 0, 0]);
        assert_eq!(px(&pixels2, 32, 32), [0, 220, 0, 255]);

        // Frame 3: ScopedFullOpaqueFill on [16, 16, 48, 48] with blue.
        let mut frame3 = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        frame3.clip_rect(Rect::new(16.0, 16.0, 48.0, 48.0));
        frame3.fill_rect_with_color(
            Rect::new(16.0, 16.0, 48.0, 48.0),
            Rgba8 {
                red: 10,
                green: 40,
                blue: 220,
                alpha: 255,
            },
        );
        let sub3 = frame3.finish_submission();
        assert_eq!(
            analyze_program_overwrite(&sub3.program.ops, size),
            ProgramOverwrite::ScopedFullOpaqueFill(ScissorRect {
                x: 16,
                y: 16,
                width: 32,
                height: 32,
            })
        );
        runtime
            .render(&sub3, &target, PixelFormat::Rgba8, true)
            .expect("render scoped opaque fill frame");
        let pixels3 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(px(&pixels3, 4, 4), [240, 20, 10, 255]);
        assert_eq!(px(&pixels3, 20, 20), [10, 40, 220, 255]);

        // Frame 4: Pure SourceOver semi-transparent green over blue center.
        let mut frame4 = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        frame4.fill_rect_with_color(
            Rect::new(24.0, 24.0, 40.0, 40.0),
            Rgba8 {
                red: 0,
                green: 200,
                blue: 0,
                alpha: 128,
            },
        );
        let sub4 = frame4.finish_submission();
        assert_eq!(
            analyze_program_overwrite(&sub4.program.ops, size),
            ProgramOverwrite::Partial
        );
        runtime
            .render(&sub4, &target, PixelFormat::Rgba8, true)
            .expect("render pure source-over blend frame");
        let pixels4 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(px(&pixels4, 4, 4), [240, 20, 10, 255]);
        assert_eq!(px(&pixels4, 18, 18), [10, 40, 220, 255]);
        let blended = px(&pixels4, 32, 32);
        assert!(
            blended[1] >= 100 && blended[2] >= 95 && blended[2] <= 125 && blended[3] == 255,
            "expected ~50% green over blue, got {blended:?}"
        );
    }

    #[test]
    fn analytic_primitive_blitter_renders_arcs_pies_and_lines() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(128).expect("nonzero width"),
            height: NonZeroU32::new(128).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("Monel analytic prim target"));
        let mut scene = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("page extent"));
        scene.clear_rect(Rect::new(0.0, 0.0, 128.0, 128.0));

        // 1. Stroked circular arc in top-left quadrant: center (32, 32), r=20, width=6,
        //    angle 0..PI/2 (right to bottom).
        scene.set_stroke_color(Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        });
        scene.set_stroke_width(6.0);
        assert!(scene.try_stroke_circular_arc(
            Point::new(32.0, 32.0),
            20.0,
            0.0,
            std::f64::consts::FRAC_PI_2,
        ));

        // 2. Filled reflex pie wedge in top-right quadrant: center (96, 32), r=20,
        //    angle 0..3*PI/2 (covers right, bottom, left; excludes top).
        scene.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        assert!(scene.try_fill_circular_pie(
            Point::new(96.0, 32.0),
            20.0,
            0.0,
            1.5 * std::f64::consts::PI,
        ));

        // 3. Stroked horizontal line in bottom half: (16, 96) -> (112, 96), width=6.
        scene.set_stroke_color(Rgba8 {
            red: 0,
            green: 0,
            blue: 255,
            alpha: 255,
        });
        scene.set_stroke_width(6.0);
        scene.draw_line(Point::new(16.0, 96.0), Point::new(112.0, 96.0));

        runtime
            .render(
                &scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("analytic primitive render");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 128 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };

        // Arc midpoint at 45 deg: (32 + 14, 32 + 14) = (46, 46) should be red.
        assert_eq!(px(46, 46), [255, 0, 0, 255]);
        // Center of stroked arc (32, 32) and opposite quadrant (18, 18) should be transparent.
        assert_eq!(px(32, 32), [0, 0, 0, 0]);
        assert_eq!(px(18, 18), [0, 0, 0, 0]);

        // Reflex pie wedge: inside bottom (96, 42) and left (86, 32) should be green;
        // excluded top-right (106, 22) should be transparent.
        assert_eq!(px(96, 42), [0, 255, 0, 255]);
        assert_eq!(px(86, 32), [0, 255, 0, 255]);
        assert_eq!(px(106, 22), [0, 0, 0, 0]);

        // Horizontal line: (64, 96) should be blue; outside butt cap (12, 96) should be transparent.
        assert_eq!(px(64, 96), [0, 0, 255, 255]);
        assert_eq!(px(12, 96), [0, 0, 0, 0]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn external_image_blitter_batches_multiple_sources_over_preserved_background() {
        use std::os::fd::AsRawFd;

        use crate::scene::{ExternalImageDraw, NativeImageDescriptor, Transform2d};

        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("Monel external blit target"));

        // Seed preserved background with blue.
        let mut bg = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        bg.fill_rect_with_color(
            Rect::new(0.0, 0.0, 64.0, 64.0),
            Rgba8 {
                red: 0,
                green: 0,
                blue: 200,
                alpha: 255,
            },
        );
        runtime
            .render(&bg.finish_submission(), &target, PixelFormat::Rgba8, false)
            .expect("seed background");

        // Allocate two 16x16 external DMA-BUF sources (red and green).
        let src_a = runtime
            .allocate_external_image(16, 16, PixelFormat::Rgba8)
            .expect("alloc src_a");
        let src_b = runtime
            .allocate_external_image(16, 16, PixelFormat::Rgba8)
            .expect("alloc src_b");
        let desc_a = NativeImageDescriptor::from_bridge(
            src_a.fd.as_raw_fd().try_into().expect("non-negative fd"),
            src_a.width.get(),
            src_a.height.get(),
            PixelFormat::Rgba8,
            src_a.modifier,
            src_a.stride,
            src_a.offset,
        );
        let desc_b = NativeImageDescriptor::from_bridge(
            src_b.fd.as_raw_fd().try_into().expect("non-negative fd"),
            src_b.width.get(),
            src_b.height.get(),
            PixelFormat::Rgba8,
            src_b.modifier,
            src_b.stride,
            src_b.offset,
        );
        let red_bytes: Vec<u8> = [255u8, 0, 0, 255].repeat(16 * 16);
        let green_bytes: Vec<u8> = [0u8, 255, 0, 255].repeat(16 * 16);
        unsafe {
            runtime
                .upload_external_image(desc_a, &red_bytes)
                .expect("upload src_a");
            runtime
                .upload_external_image(desc_b, &green_bytes)
                .expect("upload src_b");
        }

        let mut frame = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
        frame.draw_external_image(
            desc_a,
            ExternalImageDraw {
                destination: Rect::new(4.0, 4.0, 20.0, 20.0),
                image_transform: Transform2d {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 1.0,
                    e: 4.0,
                    f: 4.0,
                },
                interpolation_quality: 0,
                composite_operator: 2,
                blend_mode: 1,
            },
        );
        frame.draw_external_image(
            desc_b,
            ExternalImageDraw {
                destination: Rect::new(40.0, 40.0, 56.0, 56.0),
                image_transform: Transform2d {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 1.0,
                    e: 40.0,
                    f: 40.0,
                },
                interpolation_quality: 0,
                composite_operator: 2,
                blend_mode: 1,
            },
        );
        runtime
            .render(
                &frame.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                true,
            )
            .expect("batched external image blit");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        assert_eq!(px(12, 12), [255, 0, 0, 255]);
        assert_eq!(px(48, 48), [0, 255, 0, 255]);
        assert_eq!(px(30, 30), [0, 0, 200, 255]);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn chunked_direct_srgb_renders_mixed_gradient_lines_and_bevel_paths() {
        use super::{DirectChunk, extract_direct_srgb_plan};
        use crate::scene::{
            GradientDefinition, GradientGeometry, GradientStop, StrokeJoin, Transform2d,
        };

        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(128).expect("nonzero width"),
            height: NonZeroU32::new(128).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("Monel chunked direct target"));
        let mut scene = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("page extent"));
        scene.clear_rect(Rect::new(0.0, 0.0, 128.0, 128.0));

        // 1. Gradient rect (Cherenkov chunk) in top-left, like Canvas Lines' 4 gradient circles.
        scene.set_fill_gradient(
            GradientDefinition {
                geometry: GradientGeometry::Linear {
                    start: Point::new(8.0, 8.0),
                    end: Point::new(40.0, 8.0),
                },
                spread_method: 0,
                alpha_premultiplied: false,
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        components: [1.0, 0.0, 0.0, 1.0],
                    },
                    GradientStop {
                        offset: 1.0,
                        components: [0.0, 1.0, 0.0, 1.0],
                    },
                ],
            },
            Transform2d {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 0.0,
                f: 0.0,
            },
        );
        scene.fill_rect(Rect::new(8.0, 8.0, 40.0, 40.0));

        // 2. Stroked solid line (Analytic chunk) in top-right.
        scene.set_stroke_color(Rgba8 {
            red: 0,
            green: 0,
            blue: 255,
            alpha: 255,
        });
        scene.set_stroke_width(6.0);
        scene.draw_line(Point::new(64.0, 24.0), Point::new(112.0, 24.0));

        // 3. Opaque stroked BezPath with LineTo + QuadTo + CurveTo + Bevel join (Paths pattern).
        scene.set_stroke_color(Rgba8 {
            red: 255,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        scene.set_stroke_width(8.0);
        scene.set_line_join(StrokeJoin::Bevel);
        scene.begin_path();
        scene.path_move_to(Point::new(16.0, 96.0));
        scene.path_line_to(Point::new(48.0, 64.0));
        scene.path_quad_to(Point::new(80.0, 64.0), Point::new(80.0, 96.0));
        scene.path_curve_to(
            Point::new(90.0, 112.0),
            Point::new(106.0, 112.0),
            Point::new(116.0, 96.0),
        );
        scene.stroke_path();

        let sub = scene.finish_submission();
        let empty_cache = super::CachedImageCache::new(std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashSet::new(),
        )));
        let mut scratch = Vec::new();
        let mut path_mask_scratch = Vec::new();
        let plan = extract_direct_srgb_plan(
            &sub.program.ops,
            size,
            false,
            PixelFormat::Rgba8,
            ColorSpace::Srgb,
            &empty_cache,
            None,
            &mut scratch,
            &mut path_mask_scratch,
        )
        .expect("mixed gradient + lines + stroked path should use chunked direct sRGB plan");
        assert!(
            plan.chunks
                .iter()
                .any(|c| matches!(c, DirectChunk::Cherenkov(_))),
            "expected Cherenkov chunk for gradient rect"
        );
        assert!(
            plan.chunks
                .iter()
                .any(|c| matches!(c, DirectChunk::Analytic(_, _))),
            "expected Analytic chunk for lines and stroked path"
        );

        runtime
            .render(&sub, &target, PixelFormat::Rgba8, false)
            .expect("chunked direct sRGB render");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 128 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };

        // Gradient left side is reddish, right side is greenish.
        assert!(px(12, 24)[0] > 180 && px(12, 24)[1] < 80);
        assert!(px(36, 24)[1] > 180 && px(36, 24)[0] < 80);
        // Solid blue line in top-right.
        assert_eq!(px(88, 24), [0, 0, 255, 255]);
        // Yellow stroked path midpoint on LineTo segment (32, 80) and apex bevel (48, 64).
        assert_eq!(px(32, 80), [255, 255, 0, 255]);
        assert_eq!(px(48, 64), [255, 255, 0, 255]);
        // Yellow stroked path on QuadTo curve (x=70, y=74 is near Bezier t=0.5: (72, 72)).
        assert_eq!(px(72, 72), [255, 255, 0, 255]);
        // Background outside all shapes stays transparent.
        assert_eq!(px(2, 2), [0, 0, 0, 0]);
    }

    #[test]
    fn direct_blitter_renders_asymmetric_rounded_rect_cached_image_and_p3_target() {
        use crate::scene::{CachedImageDraw, Transform2d};
        use kurbo::RoundedRectRadii;

        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(128).expect("nonzero width"),
            height: NonZeroU32::new(128).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("Monel wave2d target"));

        // Register a 16x16 solid green cached image (Leaves pattern).
        let green_rgba: Vec<u8> = [0u8, 255, 0, 255].repeat(16 * 16);
        assert!(
            runtime
                .register_cached_image(
                    42,
                    16,
                    16,
                    &green_rgba,
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                    true,
                )
                .expect("register cached image")
        );

        let mut scene = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("page extent"));
        scene.clear_rect(Rect::new(0.0, 0.0, 128.0, 128.0));

        // 1. Asymmetric RoundedRect with top-right radius = 24px (Multiply pattern).
        scene.set_fill_color(Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        });
        scene.fill_rounded_rect(
            Rect::new(10.0, 10.0, 58.0, 58.0),
            RoundedRectRadii::new(0.0, 24.0, 0.0, 0.0),
        );

        // 2. Semi-transparent rotated CachedImage (Leaves pattern).
        scene.save();
        scene.set_alpha(0.5);
        scene.begin_transparency_layer(0.5);
        scene.concatenate_transform(Transform2d {
            a: 0.0,
            b: 1.0,
            c: -1.0,
            d: 0.0,
            e: 112.0,
            f: 64.0,
        });
        scene.draw_cached_image(CachedImageDraw {
            image_id: 42,
            destination: Rect::new(0.0, 0.0, 32.0, 32.0),
            image_transform: Transform2d {
                a: 2.0,
                b: 0.0,
                c: 0.0,
                d: 2.0,
                e: 0.0,
                f: 0.0,
            },
            interpolation_quality: 0,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: false,
        });
        scene.end_transparency_layer();
        scene.restore();

        let sub = scene.finish_submission();
        runtime
            .render_with_color_space(
                &sub,
                &target,
                PixelFormat::Rgba8,
                ColorSpace::DisplayP3,
                1.0,
                false,
            )
            .expect("render rounded rect + cached image on DisplayP3 target");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 128 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };

        // Top-left corner (12, 12) has radius 0 -> inside (DisplayP3 red has r>220, a=255).
        assert!(px(12, 12)[0] > 220 && px(12, 12)[3] == 255);
        // Top-right corner (56, 12) is cut off by radius 24 -> transparent!
        assert_eq!(px(56, 12), [0, 0, 0, 0]);
        // Bottom-right corner (56, 56) has radius 0 -> inside.
        assert!(px(56, 56)[0] > 220 && px(56, 56)[3] == 255);
        // Rotated cached image maps [0..32, 0..32] -> x in [80..112], y in [64..96],
        // with alpha ~ 0.5 (scene alpha 0.5 inside transparency layer 0.5 -> wait: layer resets alpha to 1.0, so 0.5).
        let leaf_px = px(96, 80);
        assert!(
            leaf_px[1] >= 100 && leaf_px[1] <= 145 && leaf_px[3] >= 120 && leaf_px[3] <= 135,
            "expected ~50% DisplayP3 green leaf pixel, got {leaf_px:?}"
        );
    }

    #[test]
    fn packed_analytic_instance_and_batched_async_p3_renders_correctly() {
        assert_eq!(std::mem::size_of::<super::AnalyticPrimInstance>(), 40);
        assert_eq!(super::f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(super::f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(super::f32_to_f16_bits(24.0), 0x4e00);

        let runtime = RenderRuntime::new().expect("runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("width"),
            height: NonZeroU32::new(64).expect("height"),
        };
        let colors = [
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
            Rgba8 {
                red: 0,
                green: 255,
                blue: 0,
                alpha: 255,
            },
            Rgba8 {
                red: 0,
                green: 0,
                blue: 255,
                alpha: 255,
            },
            Rgba8 {
                red: 255,
                green: 255,
                blue: 0,
                alpha: 255,
            },
        ];
        let mut targets = Vec::new();
        for color in colors {
            let target = PageTexture::new(runtime.device(), size, Some("Monel batched P3 target"));
            // Use a closed polygon Path fill so it goes through Cherenkov multi-surface batching.
            let mut scene = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("page extent"));
            scene.set_fill_color(color);
            scene.begin_path();
            scene.path_move_to(Point::new(0.0, 0.0));
            scene.path_line_to(Point::new(64.0, 0.0));
            scene.path_line_to(Point::new(64.0, 64.0));
            scene.path_line_to(Point::new(0.0, 64.0));
            scene.path_close();
            scene.fill_path(false);
            runtime
                .render_owned_with_color_space_async(
                    scene.finish_submission(),
                    &target,
                    PixelFormat::Rgba8,
                    ColorSpace::DisplayP3,
                    1.0,
                    false,
                )
                .expect("enqueue async P3 render");
            targets.push(target);
        }
        runtime.wait_for_submitted().expect("wait for submitted");
        runtime.wait_for_idle().expect("wait for idle");

        for (idx, target) in targets.iter().enumerate() {
            let pixels = readback_rgba8(runtime.device(), runtime.queue(), target);
            let center = (32 * 64 + 32) * 4;
            let px = [
                pixels[center],
                pixels[center + 1],
                pixels[center + 2],
                pixels[center + 3],
            ];
            match idx {
                0 => assert!(px[0] > 210 && px[1] < 90 && px[3] == 255, "red: {px:?}"),
                1 => assert!(px[1] > 210 && px[0] < 130 && px[3] == 255, "green: {px:?}"),
                2 => assert!(px[2] > 210 && px[0] < 60 && px[3] == 255, "blue: {px:?}"),
                3 => assert!(
                    px[0] > 210 && px[1] > 210 && px[2] < 100 && px[3] == 255,
                    "yellow: {px:?}"
                ),
                _ => unreachable!(),
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn path_mask_blitter_renders_solid_and_transformed_gradient_suits_and_clip_rects() {
        use super::{DirectChunk, extract_direct_srgb_plan};
        use crate::scene::{GradientDefinition, GradientGeometry, GradientStop, Transform2d};

        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(128).expect("width"),
            height: NonZeroU32::new(128).expect("height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("Monel path mask target"));
        let mut scene = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("page extent"));
        scene.clear_rect(Rect::new(0.0, 0.0, 128.0, 128.0));

        // Outer nested rect clip (like Suits SVG stage).
        scene.save();
        scene.clip_rect(Rect::new(4.0, 4.0, 124.0, 124.0));

        // 1. Direct Fill(Path, LinearGradient) diamond on left half [16..56, 16..56].
        scene.set_fill_gradient(
            GradientDefinition {
                geometry: GradientGeometry::Linear {
                    start: Point::new(0.0, 0.0),
                    end: Point::new(1.0, 0.0),
                },
                spread_method: 0,
                alpha_premultiplied: false,
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        components: [1.0, 0.0, 0.0, 1.0],
                    },
                    GradientStop {
                        offset: 1.0,
                        components: [0.0, 0.0, 1.0, 1.0],
                    },
                ],
            },
            Transform2d {
                a: 40.0,
                b: 0.0,
                c: 0.0,
                d: 40.0,
                e: 16.0,
                f: 16.0,
            },
        );
        scene.begin_path();
        scene.path_move_to(Point::new(36.0, 16.0));
        scene.path_line_to(Point::new(56.0, 36.0));
        scene.path_line_to(Point::new(36.0, 56.0));
        scene.path_line_to(Point::new(16.0, 36.0));
        scene.path_close();
        scene.fill_path(false);

        // 2. Clip(Path) { Fill(Rect, Solid) } collapsed to PathMask on right half [72..112, 72..112].
        scene.save();
        scene.begin_path();
        scene.path_move_to(Point::new(92.0, 72.0));
        scene.path_line_to(Point::new(112.0, 92.0));
        scene.path_line_to(Point::new(92.0, 112.0));
        scene.path_line_to(Point::new(72.0, 92.0));
        scene.path_close();
        scene.clip_path(false);
        scene.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(72.0, 72.0, 112.0, 112.0));
        scene.restore();

        scene.restore();

        let sub = scene.finish_submission();
        let empty_cache = super::CachedImageCache::new(std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashSet::new(),
        )));
        let mut analytic = Vec::new();
        let mut path_masks = Vec::new();
        let plan = extract_direct_srgb_plan(
            &sub.program.ops,
            size,
            false,
            PixelFormat::Rgba8,
            ColorSpace::DisplayP3,
            &empty_cache,
            None,
            &mut analytic,
            &mut path_masks,
        )
        .expect("suits-like path fills should produce DirectChunk::PathMasks");
        assert!(
            plan.chunks
                .iter()
                .any(|c| matches!(c, DirectChunk::PathMasks(_, _))),
            "expected PathMasks chunk"
        );
        assert_eq!(path_masks.len(), 2);

        runtime
            .render_with_color_space(
                &sub,
                &target,
                PixelFormat::Rgba8,
                ColorSpace::DisplayP3,
                1.0,
                false,
            )
            .expect("render path masks on DisplayP3");

        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 128 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        // Left corner of diamond 1 is red, right corner is blue, outside corner (18, 18) is transparent.
        assert!(px(22, 36)[0] > 160 && px(22, 36)[2] < 100 && px(22, 36)[3] == 255);
        assert!(px(50, 36)[2] > 160 && px(50, 36)[0] < 100 && px(50, 36)[3] == 255);
        assert_eq!(px(18, 18), [0, 0, 0, 0]);
        // Center of clipped diamond 2 is green, outside corner (74, 74) is transparent.
        assert!(px(92, 92)[1] > 210 && px(92, 92)[3] == 255);
        assert_eq!(px(74, 74), [0, 0, 0, 0]);
    }

    #[test]
    fn rotated_clip_path_shares_canonical_key_with_fill_path_and_rejects_interleaved_cherenkov() {
        use super::{DirectChunk, extract_direct_srgb_plan};

        let size = RenderSize {
            width: NonZeroU32::new(128).expect("width"),
            height: NonZeroU32::new(128).expect("height"),
        };
        let empty_cache = super::CachedImageCache::new(std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashSet::new(),
        )));

        // Rotating Suits-like scene: alternating direct fill_path and rotated
        // clip_path + fill_rect with the same canonical diamond outline.
        let mut scene = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("extent"));
        let push_unit_diamond = |scene: &mut CherenkovScene| {
            scene.begin_path();
            scene.path_move_to(Point::new(0.5, 0.0));
            scene.path_line_to(Point::new(1.0, 0.5));
            scene.path_line_to(Point::new(0.5, 1.0));
            scene.path_line_to(Point::new(0.0, 0.5));
            scene.path_close();
        };

        scene.save();
        scene.translate(36.0, 36.0);
        scene.rotate(0.45);
        scene.scale(40.0, 40.0);
        scene.translate(-0.5, -0.5);
        scene.set_fill_color(Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        });
        push_unit_diamond(&mut scene);
        scene.fill_path(false);
        scene.restore();

        scene.save();
        scene.translate(90.0, 90.0);
        scene.rotate(1.15);
        scene.scale(40.0, 40.0);
        scene.translate(-0.5, -0.5);
        push_unit_diamond(&mut scene);
        scene.clip_path(false);
        scene.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(0.0, 0.0, 1.0, 1.0));
        scene.restore();

        let sub = scene.finish_submission();
        let mut analytic = Vec::new();
        let mut path_masks = Vec::new();
        let plan = extract_direct_srgb_plan(
            &sub.program.ops,
            size,
            false,
            PixelFormat::Rgba8,
            ColorSpace::DisplayP3,
            &empty_cache,
            None,
            &mut analytic,
            &mut path_masks,
        )
        .expect("rotated fill_path + rotated clip_path should both use PathMasks");
        assert_eq!(plan.chunks.len(), 1);
        assert!(matches!(plan.chunks[0], DirectChunk::PathMasks(_, _)));
        assert_eq!(path_masks.len(), 2);
        assert_eq!(
            path_masks[0].key, path_masks[1].key,
            "rotated clip_path must match canonical key of direct fill_path"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn multi_dirty_rect_scoped_clear_and_deferred_batch_render_accurately() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(128).expect("width"),
            height: NonZeroU32::new(128).expect("height"),
        };
        let target_a = PageTexture::new(runtime.device(), size, Some("Monel multi dirty A"));
        let target_b = PageTexture::new(runtime.device(), size, Some("Monel multi dirty B"));

        // Seed both targets with solid blue.
        let mut seed = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("extent"));
        seed.set_fill_color(Rgba8 {
            red: 0,
            green: 0,
            blue: 255,
            alpha: 255,
        });
        seed.fill_rect(Rect::new(0.0, 0.0, 128.0, 128.0));
        let seed_sub = seed.finish_submission();
        runtime
            .render_owned_with_color_space(
                seed_sub.clone(),
                &target_a,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
                false,
            )
            .expect("seed A");
        runtime
            .render_owned_with_color_space(
                seed_sub,
                &target_b,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
                false,
            )
            .expect("seed B");

        // Target A: two disjoint dirty rects inside a Retina 2x scale transform.
        let mut dirty_a = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("extent"));
        dirty_a.scale(2.0, 2.0);
        dirty_a.save();
        dirty_a.clip_rect(Rect::new(4.0, 4.0, 16.0, 16.0));
        dirty_a.clear_rect(Rect::new(4.0, 4.0, 16.0, 16.0));
        dirty_a.set_fill_color(Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        });
        dirty_a.fill_rect(Rect::new(4.0, 4.0, 16.0, 16.0));
        dirty_a.restore();
        dirty_a.save();
        dirty_a.clip_rect(Rect::new(40.0, 40.0, 56.0, 56.0));
        dirty_a.clear_rect(Rect::new(40.0, 40.0, 56.0, 56.0));
        dirty_a.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        dirty_a.fill_rect(Rect::new(40.0, 40.0, 56.0, 56.0));
        dirty_a.restore();

        let sub_a = dirty_a.finish_submission();
        assert!(matches!(
            super::analyze_program_overwrite(&sub_a.program.ops, size),
            super::ProgramOverwrite::MultiScopedReplace(ref rects) if rects.len() == 2
        ));

        // Target B: single dirty rect queued into the same deferred batch.
        let mut dirty_b = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("extent"));
        dirty_b.save();
        dirty_b.clip_rect(Rect::new(16.0, 16.0, 48.0, 48.0));
        dirty_b.clear_rect(Rect::new(16.0, 16.0, 48.0, 48.0));
        dirty_b.set_fill_color(Rgba8 {
            red: 255,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        dirty_b.fill_rect(Rect::new(16.0, 16.0, 48.0, 48.0));
        dirty_b.restore();
        let sub_b = dirty_b.finish_submission();

        runtime
            .render_owned_with_color_space_deferred(
                sub_a,
                &target_a,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
                true,
            )
            .expect("defer A");
        runtime
            .render_owned_with_color_space_deferred(
                sub_b,
                &target_b,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
                true,
            )
            .expect("defer B");
        runtime.flush_deferred_renders().expect("flush batch");
        runtime.wait_for_idle().expect("idle");

        let px_a = readback_rgba8(runtime.device(), runtime.queue(), &target_a);
        let at = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 128 + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        assert_eq!(at(&px_a, 16, 16), [255, 0, 0, 255]);
        assert_eq!(at(&px_a, 96, 96), [0, 255, 0, 255]);
        assert_eq!(at(&px_a, 60, 60), [0, 0, 255, 255]);

        let px_b = readback_rgba8(runtime.device(), runtime.queue(), &target_b);
        assert_eq!(at(&px_b, 32, 32), [255, 255, 0, 255]);
        assert_eq!(at(&px_b, 4, 4), [0, 0, 255, 255]);
    }

    #[test]
    fn fractional_viewport_preserves_a_touching_tip_but_clips_a_crossing_fill() {
        let runtime = RenderRuntime::new().expect("GPU runtime");
        let dimension = NonZeroU32::new(64).expect("nonzero");
        let size = RenderSize {
            width: dimension,
            height: dimension,
        };
        let target = PageTexture::new(runtime.device(), size, Some("fractional viewport"));
        let render = |right: Option<f64>| {
            let mut scene = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("extent"));
            scene.save();
            if let Some(x) = right {
                scene.clip_rect(Rect::new(2.0, 2.0, 62.0, 62.0));
                scene.clip_rect(Rect::new(8.5, 8.0, x, 56.0));
            }
            scene.begin_path();
            scene.path_move_to(Point::new(8.5, 32.0));
            scene.path_line_to(Point::new(32.0, 10.0));
            scene.path_line_to(Point::new(55.5, 32.0));
            scene.path_line_to(Point::new(32.0, 54.0));
            scene.path_close();
            scene.fill_path(false);
            scene.restore();
            runtime
                .render(
                    &scene.finish_submission(),
                    &target,
                    PixelFormat::Rgba8,
                    false,
                )
                .expect("render diamond");
            readback_rgba8(runtime.device(), runtime.queue(), &target)
        };
        let plain = render(None);
        let touching = render(Some(55.5));
        let crossing = render(Some(40.5));
        let alpha = |pixels: &[u8], x: usize| pixels[(32 * 64 + x) * 4 + 3];
        for x in [8, 55] {
            let coverage = alpha(&plain, x);
            assert!((1..255).contains(&coverage));
            assert!(coverage.abs_diff(alpha(&touching, x)) <= 1);
        }
        assert_eq!(alpha(&plain, 41), 255);
        assert_eq!(alpha(&crossing, 41), 0);
        assert!((126..=129).contains(&alpha(&crossing, 40)));
    }

    #[test]
    fn vector_clip_checks_every_transformed_fill_and_nested_viewport() {
        use super::{BlendMode, Paint, SceneOp, SceneShape, WorkingColor, clip_contains_draws};
        use kurbo::{Affine, BezPath};

        let triangle = |offset, bottom_x| {
            let mut path = BezPath::new();
            path.move_to((0.0, 0.0));
            path.line_to((4.0, 1.0));
            path.line_to((bottom_x, 4.0));
            path.close_path();
            SceneOp::Fill {
                shape: SceneShape::Path {
                    path,
                    fill_rule: super::FillRule::NonZero,
                },
                transform: Affine::translate((offset, 2.0)),
                paint: Paint::Solid(WorkingColor::WHITE),
                blend: BlendMode::Normal,
            }
        };
        let fill = triangle(1.0, 2.0);
        let scale = Affine::scale(2.0);
        let clip = Rect::new(2.0, 4.0, 10.0, 12.0);
        assert!(clip_contains_draws(
            clip,
            scale,
            std::slice::from_ref(&fill)
        ));
        let shifted = triangle(1.25, 2.0);
        let touching = Rect::new(2.0, 4.0, 10.5, 12.0);
        assert!(clip_contains_draws(
            touching,
            scale,
            std::slice::from_ref(&shifted)
        ));
        // The two left vertices share an edge, not just a single tip.
        let along_edge = Rect::new(2.5, 4.0, 11.0, 12.0);
        let edge = triangle(1.25, 0.0);
        assert!(!clip_contains_draws(along_edge, scale, &[edge]));
        // The second fill reaches x=10.5, past the fractional clip edge.
        let fractional = Rect::new(2.0, 4.0, 10.25, 12.0);
        assert!(!clip_contains_draws(
            fractional,
            scale,
            &[fill, shifted.clone()]
        ));
        let nested = SceneOp::Clip {
            shape: SceneShape::Rect(Rect::new(1.0, 2.0, 5.0, 6.0)),
            children: vec![shifted],
        };
        assert!(clip_contains_draws(
            clip,
            scale,
            std::slice::from_ref(&nested)
        ));
        assert!(!clip_contains_draws(clip, Affine::IDENTITY, &[nested]));
    }

    #[test]
    fn partial_scissor_elides_matching_outer_clip_without_leaking_outside_scissor() {
        let runtime = RenderRuntime::new().expect("wgpu render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(128).expect("width"),
            height: NonZeroU32::new(128).expect("height"),
        };
        let target = PageTexture::new(
            runtime.device(),
            size,
            Some("visible-bounds-clip-elision-target"),
        );

        // Seed entire tile with solid blue.
        let mut seed = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("extent"));
        seed.set_fill_color(Rgba8 {
            red: 0,
            green: 0,
            blue: 255,
            alpha: 255,
        });
        seed.fill_rect(Rect::new(0.0, 0.0, 128.0, 128.0));
        runtime
            .render_owned_with_color_space(
                seed.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
                false,
            )
            .expect("seed");

        // Dirty rect covers >75% of the tile (128x100 = 78.1%), so
        // `cropped_dirty_surface` keeps a 128x128 Cherenkov surface while
        // `present_mode.bounding_scissor()` is (0, 28, 128, 100).
        // Drawing an oversized green rect + bezier path that extends into y=0..28
        // inside Clip(0, 28, 128, 128) must preserve blue in y=0..27 and paint
        // green/red in y=28..127.
        let mut dirty = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("extent"));
        dirty.save();
        dirty.clip_rect(Rect::new(0.0, 28.0, 128.0, 128.0));
        dirty.clear_rect(Rect::new(0.0, 28.0, 128.0, 128.0));
        dirty.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        dirty.fill_rect(Rect::new(0.0, 0.0, 128.0, 128.0));
        dirty.set_fill_color(Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        });
        dirty.begin_path();
        dirty.path_move_to(kurbo::Point::new(10.0, 10.0));
        dirty.path_curve_to(
            kurbo::Point::new(64.0, 10.0),
            kurbo::Point::new(118.0, 64.0),
            kurbo::Point::new(118.0, 118.0),
        );
        dirty.path_line_to(kurbo::Point::new(10.0, 118.0));
        dirty.path_close();
        dirty.fill_path(false);
        dirty.restore();

        let sub = dirty.finish_submission();
        assert!(matches!(
            super::analyze_program_overwrite(&sub.program.ops, size),
            super::ProgramOverwrite::ScopedLeadingClear(super::ScissorRect {
                x: 0,
                y: 28,
                width: 128,
                height: 100,
            })
        ));
        assert!(
            super::cropped_dirty_surface(
                super::ScissorRect {
                    x: 0,
                    y: 28,
                    width: 128,
                    height: 100,
                },
                size,
                0,
            )
            .is_none()
        );

        runtime
            .render_owned_with_color_space_deferred(
                sub,
                &target,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
                true,
            )
            .expect("defer dirty");
        runtime.flush_deferred_renders().expect("flush");
        runtime.wait_for_idle().expect("idle");

        let px = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let at = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 128 + x) * 4;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        assert_eq!(at(20, 16), [0, 0, 255, 255]);
        assert_eq!(at(64, 27), [0, 0, 255, 255]);
        assert_eq!(at(20, 40), [255, 0, 0, 255]);
        assert_eq!(at(110, 40), [0, 255, 0, 255]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn peeled_copy_external_blit_replaces_stale_pixels_and_batches_dirty_vectors() {
        use std::os::fd::AsRawFd;

        use crate::scene::{ExternalImageDraw, NativeImageDescriptor, Transform2d};

        let runtime = RenderRuntime::new().expect("wgpu render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("width"),
            height: NonZeroU32::new(64).expect("height"),
        };
        let target = PageTexture::new(
            runtime.device(),
            size,
            Some("peeled-copy-external-blit-target"),
        );

        // Seed stale pixels in target with solid blue.
        let mut stale = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("extent"));
        stale.fill_rect_with_color(
            Rect::new(0.0, 0.0, 64.0, 64.0),
            Rgba8 {
                red: 0,
                green: 0,
                blue: 255,
                alpha: 255,
            },
        );
        runtime
            .render_owned_with_color_space(
                stale.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
                false,
            )
            .expect("seed stale");

        // External source is 64x64 semi-transparent premultiplied red (128, 0, 0, 128).
        let src = runtime
            .allocate_external_image(64, 64, PixelFormat::Rgba8)
            .expect("alloc src");
        let desc = NativeImageDescriptor::from_bridge(
            src.fd.as_raw_fd().try_into().expect("non-negative fd"),
            src.width.get(),
            src.height.get(),
            PixelFormat::Rgba8,
            src.modifier,
            src.stride,
            src.offset,
        );
        let semi_red: Vec<u8> = [128u8, 0, 0, 128].repeat(64 * 64);
        unsafe {
            runtime
                .upload_external_image(desc, &semi_red)
                .expect("upload src");
        }

        // Emulate WebKit ImageBufferSet::prepareBufferForDisplay:
        // 1) Copy (CompositeOperator::Copy = 1) the undirty top strip (0, 0, 64, 20) from prev buffer
        //    -> emits Clear(0, 0, 64, 20) + ExternalImage(0, 0, 64, 20)
        // 2) Clip(0, 20, 64, 64) + Clear(0, 20, 64, 64) + vector bezier path in bottom strip
        let mut frame = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("extent"));
        frame.draw_external_image(
            desc,
            ExternalImageDraw {
                destination: Rect::new(0.0, 0.0, 64.0, 20.0),
                image_transform: Transform2d {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 1.0,
                    e: 0.0,
                    f: 0.0,
                },
                interpolation_quality: 0,
                composite_operator: 1, // CompositeOperator::Copy
                blend_mode: 1,         // BlendMode::Normal
            },
        );
        frame.save();
        frame.clip_rect(Rect::new(0.0, 20.0, 64.0, 64.0));
        frame.clear_rect(Rect::new(0.0, 20.0, 64.0, 64.0));
        frame.set_fill_color(Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        });
        frame.begin_path();
        frame.path_move_to(kurbo::Point::new(4.0, 4.0));
        frame.path_curve_to(
            kurbo::Point::new(32.0, 4.0),
            kurbo::Point::new(60.0, 32.0),
            kurbo::Point::new(60.0, 60.0),
        );
        frame.path_line_to(kurbo::Point::new(4.0, 60.0));
        frame.path_close();
        frame.fill_path(false);
        frame.restore();

        let sub = frame.finish_submission();
        let (prefix, rest) = super::peel_leading_external_blits(&sub.program.ops, size)
            .expect("Clear + ExternalImage copy-forward must peel cleanly");
        assert_eq!(prefix, 2);
        assert!(matches!(
            super::analyze_program_overwrite(rest, size),
            super::ProgramOverwrite::ScopedLeadingClear(super::ScissorRect {
                x: 0,
                y: 20,
                width: 64,
                height: 44,
            })
        ));

        // Render with preserve_contents = true to prove REPLACE replaces stale blue under semi-alpha.
        runtime
            .render_owned_with_color_space_deferred(
                sub,
                &target,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
                true,
            )
            .expect("defer frame");
        runtime.flush_deferred_renders().expect("flush");
        runtime.wait_for_idle().expect("idle");

        let px = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let at = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        // Top strip replaced stale blue with exact semi-transparent red (128, 0, 0, 128), NOT blended with blue!
        assert_eq!(at(10, 10), [128, 0, 0, 128]);
        // Bottom strip inside path is solid green, and outside path was cleared to transparent black.
        assert_eq!(at(16, 40), [0, 255, 0, 255]);
        assert_eq!(at(58, 22), [0, 0, 0, 0]);
    }

    #[test]
    fn path_mask_blitter_pins_referenced_slots_within_a_batch() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let mut blitter = super::PathMaskBlitter::new(runtime.device());
        let mut pinned = [false; super::PATH_MASK_ATLAS_SLOTS];

        let key_a = super::PathMaskKey {
            fill_rule: 0,
            quantized: vec![1, 0, 0, 2, 100, 0, 2, 100, 100, 5],
        };
        let slot_a = blitter.allocate_slot(key_a.clone(), &mut pinned);
        assert_eq!(slot_a, 0);

        // Wrap next_slot back to 0 as if earlier frames filled the ring buffer.
        blitter.next_slot = slot_a;
        let mut next_batch_pinned = [false; super::PATH_MASK_ATLAS_SLOTS];
        next_batch_pinned[blitter.lookup(&key_a).expect("key_a cached")] = true;

        let key_b = super::PathMaskKey {
            fill_rule: 0,
            quantized: vec![1, 0, 0, 2, 200, 50, 2, 50, 200, 5],
        };
        let slot_b = blitter.allocate_slot(key_b.clone(), &mut next_batch_pinned);
        assert_ne!(
            slot_b, slot_a,
            "allocating a new path must not evict a slot pinned by the same batch"
        );
        assert_eq!(blitter.lookup(&key_a), Some(slot_a));
        assert_eq!(blitter.lookup(&key_b), Some(slot_b));
    }

    #[test]
    fn plus_lighter_sdr_clamps_per_channel_without_tonemap_hue_shift() {
        let runtime = RenderRuntime::new().expect("real Monel render runtime");
        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let size = RenderSize {
            width: NonZeroU32::new(16).expect("width"),
            height: NonZeroU32::new(16).expect("height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("plus_lighter_sdr"));

        // Reproduce WPT html/canvas/element/compositing/2d.composite.canvas.lighter.html:
        // dst = rgba(0, 255, 255, 0.5) -> premul (0, 0.5, 0.5, 0.5)
        // src = rgba(255, 255, 0, 0.75) -> premul (0.75, 0.75, 0, 0.75)
        // PlusLighter sum = (0.75, 1.25, 0.50, 1.0) -> SDR per-channel clamp = (191, 255, 128, 255).
        let mut scene = CherenkovScene::new(extent);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 0,
                green: 255,
                blue: 255,
                alpha: 128,
            },
        );
        scene.set_composite_mode(12 /* PlusLighter */, 1 /* Normal */);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 0,
                alpha: 191,
            },
        );

        let submission = scene.finish_submission();
        runtime
            .render_with_color_space(
                &submission,
                &target,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
                1.0,
                false,
            )
            .expect("render PlusLighter SDR scene");
        runtime.wait_for_idle().expect("idle");

        let px = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let idx = (8 * 16 + 8) * 4;
        let pixel = [px[idx], px[idx + 1], px[idx + 2], px[idx + 3]];
        assert!(
            (i16::from(pixel[0]) - 191).abs() <= 2
                && pixel[1] == 255
                && (i16::from(pixel[2]) - 128).abs() <= 2
                && pixel[3] == 255,
            "expected PlusLighter SDR pixel near [191, 255, 128, 255], got {pixel:?}"
        );
    }

    #[test]
    fn replace_cached_image_owned_updates_in_place_and_handles_resize_and_4k_budget() {
        use super::{CACHED_IMAGE_MAX_BYTES, CACHED_IMAGE_MAX_SINGLE_BYTES};
        use crate::scene::{CachedImageDraw, Transform2d};

        const { assert!(CACHED_IMAGE_MAX_SINGLE_BYTES >= 3840 * 2160 * 4) };
        const { assert!(CACHED_IMAGE_MAX_BYTES >= 256 * 1024 * 1024) };

        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("replace_cached_image_test"));
        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let image_id = 0x8000_0000_0000_0123_u64;

        let make_scene = |scale: f64| {
            let mut scene = CherenkovScene::new(extent);
            scene.draw_cached_image(CachedImageDraw {
                image_id,
                destination: Rect::new(0.0, 0.0, 16.0, 16.0),
                image_transform: Transform2d {
                    a: scale,
                    b: 0.0,
                    c: 0.0,
                    d: scale,
                    e: 0.0,
                    f: 0.0,
                },
                interpolation_quality: 1,
                composite_operator: 2,
                blend_mode: 1,
                is_opaque: true,
            });
            scene.finish_submission()
        };
        let scene_16 = make_scene(1.0);

        // 1) Initial upload: red 16x16 BGRA8.
        assert!(
            runtime
                .replace_cached_image_owned(
                    image_id,
                    16,
                    16,
                    [0_u8, 0, 255, 255].repeat(16 * 16),
                    PixelFormat::Bgra8,
                    ColorSpace::Srgb,
                    true,
                )
                .expect("initial upload")
        );
        runtime
            .render(&scene_16, &target, PixelFormat::Rgba8, false)
            .expect("render red frame");
        let px1 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert!(
            px1[0] > 230 && px1[1] < 20 && px1[2] < 20,
            "expected red, got {:?}",
            &px1[0..4]
        );

        // 2) Same-dimension in-place replace: green 16x16 BGRA8.
        assert!(
            runtime
                .replace_cached_image_owned(
                    image_id,
                    16,
                    16,
                    [0_u8, 255, 0, 255].repeat(16 * 16),
                    PixelFormat::Bgra8,
                    ColorSpace::Srgb,
                    true,
                )
                .expect("in-place replace")
        );
        runtime
            .render(&scene_16, &target, PixelFormat::Rgba8, false)
            .expect("render green frame");
        let px2 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert!(
            px2[1] > 230 && px2[0] < 20 && px2[2] < 20,
            "expected green after in-place replace, got {:?}",
            &px2[0..4]
        );

        // 3) Adaptive resolution switch: blue 8x8 RGBA8 scaled 2x to 16x16.
        assert!(
            runtime
                .replace_cached_image_owned(
                    image_id,
                    8,
                    8,
                    [0_u8, 0, 255, 255].repeat(8 * 8),
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                    true,
                )
                .expect("resized replace")
        );
        let scene_8 = make_scene(2.0);
        runtime
            .render(&scene_8, &target, PixelFormat::Rgba8, false)
            .expect("render blue resized frame");
        let px3 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert!(
            px3[2] > 230 && px3[0] < 20 && px3[1] < 20,
            "expected blue after resize replace, got {:?}",
            &px3[0..4]
        );
    }

    fn mixed_16x16_cached_image_scene(image_id: u64) -> crate::scene::SceneSubmission {
        use crate::scene::{CachedImageDraw, Transform2d};

        let mut scene = CherenkovScene::new(PageExtent::new(16.0, 16.0).expect("extent"));
        scene.set_fill_color(Rgba8 {
            red: 16,
            green: 16,
            blue: 16,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(0.0, 0.0, 16.0, 16.0));
        scene.draw_cached_image(CachedImageDraw {
            image_id,
            destination: Rect::new(0.0, 0.0, 16.0, 16.0),
            image_transform: Transform2d::IDENTITY,
            interpolation_quality: 1,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: true,
        });
        scene.finish_submission()
    }

    #[test]
    fn video_slot_bgra_uses_direct_gpu_texture_while_static_image_keeps_cpu_backing() {
        use std::sync::Arc;

        use super::{
            RetainedLayerCommit, RetainedLayerContent, RetainedLayerOp, RetainedLayerProps,
            VIDEO_IMAGE_ID_MASK,
        };
        use crate::scene::InterpolationQuality;

        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let video_id = VIDEO_IMAGE_ID_MASK | 0x2A;
        let static_id = 0x2A_u64;
        let upload = |id: u64, dim: u32, bgra: [u8; 4]| {
            assert!(
                runtime
                    .replace_cached_image_owned(
                        id,
                        dim,
                        dim,
                        bgra.repeat((dim * dim) as usize),
                        PixelFormat::Bgra8,
                        ColorSpace::Srgb,
                        true,
                    )
                    .expect("upload BGRA8 cached image")
            );
        };

        upload(video_id, 16, [0, 0, 255, 255]); // BGRA red
        assert_eq!(
            runtime.cached_image_backing_for_test(video_id),
            Some((true, Some(wgpu::TextureFormat::Bgra8Unorm))),
        );
        upload(static_id, 8, [0, 255, 0, 255]);
        assert_eq!(
            runtime.cached_image_backing_for_test(static_id),
            Some((false, Some(wgpu::TextureFormat::Rgba8Unorm))),
        );

        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let target = PageTexture::new(runtime.device(), size, Some("video_bgra_retained_test"));
        let commit = RetainedLayerCommit {
            viewport_width: 16,
            viewport_height: 16,
            scale: 1.0,
            root_layers: vec![1],
            mutations: vec![
                RetainedLayerOp::Create {
                    layer_id: 1,
                    parent_id: None,
                    properties: RetainedLayerProps {
                        bounds: Rect::new(0.0, 0.0, 16.0, 16.0),
                        ..RetainedLayerProps::default()
                    },
                },
                RetainedLayerOp::UpdateContent {
                    layer_id: 1,
                    content: RetainedLayerContent::ExternalSlot {
                        image_id: video_id,
                        src_size: [16, 16],
                        sampling: InterpolationQuality::Linear,
                    },
                },
            ],
        };
        runtime
            .apply_retained_layer_commit(&commit)
            .expect("apply retained video commit");

        upload(video_id, 16, [255, 0, 0, 255]); // in-place BGRA blue
        assert_eq!(
            runtime.cached_image_backing_for_test(video_id),
            Some((true, Some(wgpu::TextureFormat::Bgra8Unorm))),
        );
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render direct retained BGRA8 video");
        let direct_px = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert!(direct_px[2] > 230 && direct_px[0] < 20 && direct_px[1] < 20);

        runtime.set_force_cherenkov_retained_for_test(true);
        let mixed_commit = RetainedLayerCommit {
            viewport_width: 16,
            viewport_height: 16,
            scale: 1.0,
            root_layers: vec![1],
            mutations: vec![RetainedLayerOp::UpdateContent {
                layer_id: 1,
                content: RetainedLayerContent::Picture {
                    submission: Arc::new(mixed_16x16_cached_image_scene(video_id)),
                    content_size: [16, 16],
                },
            }],
        };
        runtime
            .apply_retained_layer_commit(&mixed_commit)
            .expect("apply mixed retained commit");
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render forced-Cherenkov BGRA8 video");
        let fallback_px = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert!(fallback_px[2] > 230 && fallback_px[0] < 20 && fallback_px[1] < 20);
    }

    fn build_split_cached_image_scene(
        left_id: u64,
        right_id: u64,
    ) -> crate::scene::SceneSubmission {
        use crate::scene::{CachedImageDraw, Transform2d};

        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        scene.draw_cached_image(CachedImageDraw {
            image_id: left_id,
            destination: Rect::new(0.0, 0.0, 8.0, 16.0),
            image_transform: Transform2d::IDENTITY,
            interpolation_quality: 1,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: true,
        });
        scene.draw_cached_image(CachedImageDraw {
            image_id: right_id,
            destination: Rect::new(8.0, 0.0, 16.0, 16.0),
            image_transform: Transform2d {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 8.0,
                f: 0.0,
            },
            interpolation_quality: 1,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: true,
        });
        scene.finish_submission()
    }

    #[test]
    fn cached_image_lru_eviction_protects_video_and_skips_evicted_ops() {
        use super::{CACHED_IMAGE_MAX_BYTES, CACHED_IMAGE_MAX_ENTRIES};

        const { assert!(CACHED_IMAGE_MAX_ENTRIES >= 8192) };
        const { assert!(CACHED_IMAGE_MAX_BYTES >= 512 * 1024 * 1024) };

        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        runtime.set_cached_image_limits_for_test(2, 64 * 1024 * 1024);

        let size = RenderSize {
            width: NonZeroU32::new(16).expect("nonzero width"),
            height: NonZeroU32::new(16).expect("nonzero height"),
        };
        let target_srgb = PageTexture::new(runtime.device(), size, Some("lru_eviction_srgb"));
        let target_hdr = PageTexture::new_with_format(
            runtime.device(),
            size,
            Some("lru_eviction_hdr"),
            wgpu::TextureFormat::Rgba16Float,
        );

        // 1) Never-registered image_id must still fail strictly with InvalidCachedImage.
        let bogus_submission = build_split_cached_image_scene(999_999, 999_999);
        let bogus_err = runtime
            .render(&bogus_submission, &target_srgb, PixelFormat::Rgba8, false)
            .expect_err("never-registered image_id must fail");
        assert!(matches!(
            bogus_err,
            RenderRuntimeError::InvalidCachedImage(999_999)
        ));

        // 2) Register video slot first (oldest), then icon 58, then icon 59 under max_entries=2.
        //    Video slot must be protected from LRU eviction; icon 58 is evicted instead.
        let video_id = 0x8000_0000_0000_0001_u64;
        let icon_evicted = 58_u64;
        let icon_kept = 59_u64;
        for (id, bgra) in [
            (video_id, [0_u8, 255, 0, 255]),
            (icon_evicted, [0_u8, 0, 255, 255]),
            (icon_kept, [255_u8, 0, 0, 255]),
        ] {
            assert!(
                runtime
                    .replace_cached_image_owned(
                        id,
                        8,
                        16,
                        bgra.repeat(8 * 16),
                        PixelFormat::Bgra8,
                        ColorSpace::Srgb,
                        true,
                    )
                    .expect("register cached image")
            );
        }

        let submission = build_split_cached_image_scene(icon_evicted, video_id);

        // Direct sRGB path must succeed: left stays white, right renders green video.
        runtime
            .render(&submission, &target_srgb, PixelFormat::Rgba8, false)
            .expect("direct sRGB render must skip evicted op without failing frame");
        let px = readback_rgba8(runtime.device(), runtime.queue(), &target_srgb);
        let left_idx = (8 * 16 + 4) * 4;
        let right_idx = (8 * 16 + 12) * 4;
        assert_eq!(
            &px[left_idx..left_idx + 4],
            &[255, 255, 255, 255],
            "evicted left image must be skipped cleanly leaving white background"
        );
        assert!(
            px[right_idx + 1] > 230 && px[right_idx] < 20 && px[right_idx + 2] < 20,
            "protected video slot must still render green, got {:?}",
            &px[right_idx..right_idx + 4]
        );

        // Cherenkov P3/HDR path (used by MonelGpuSurface) must also succeed cleanly.
        runtime
            .render_with_color_space(
                &submission,
                &target_hdr,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                1.0,
                false,
            )
            .expect("Cherenkov HDR render must skip evicted op without failing frame");

        // Explicit unregistration clears evicted tracking so stale draws are rejected again.
        runtime.unregister_cached_image(icon_evicted);
        let after_unreg = runtime
            .render(&submission, &target_srgb, PixelFormat::Rgba8, false)
            .expect_err("explicitly unregistered image_id must be rejected");
        assert!(matches!(
            after_unreg,
            RenderRuntimeError::InvalidCachedImage(58)
        ));
    }

    fn solid_rect_scene(w: f64, h: f64, rect: Rect, color: Rgba8) -> crate::scene::SceneSubmission {
        let extent = PageExtent::new(w, h).expect("extent");
        let mut scene = CherenkovScene::new(extent);
        scene.fill_rect_with_color(rect, color);
        scene.finish_submission()
    }

    #[test]
    fn remote_canvas_2d_incremental_ops_put_pixels_readback_and_zero_copy_draw() {
        use super::canvas_2d_image_id;
        use crate::scene::{CachedImageDraw, Transform2d};

        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let canvas_id = 7_u64;
        let canvas_image_id = canvas_2d_image_id(canvas_id);
        runtime
            .create_canvas_2d(canvas_id, 64, 64, PixelFormat::Rgba8, ColorSpace::Srgb)
            .expect("create Canvas2D");

        let red = Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        };
        let blue = Rgba8 {
            red: 0,
            green: 0,
            blue: 255,
            alpha: 255,
        };
        runtime
            .commit_canvas_2d_ops(
                canvas_id,
                &solid_rect_scene(64.0, 64.0, Rect::new(0.0, 0.0, 32.0, 64.0), red),
                true,
            )
            .expect("commit red rect");
        runtime
            .commit_canvas_2d_ops(
                canvas_id,
                &solid_rect_scene(64.0, 64.0, Rect::new(32.0, 0.0, 64.0, 64.0), blue),
                false,
            )
            .expect("commit incremental blue rect");
        runtime
            .put_canvas_2d_pixels(
                canvas_id,
                24,
                24,
                16,
                16,
                [0_u8, 255, 0, 255].repeat(16 * 16),
                PixelFormat::Rgba8,
                true,
            )
            .expect("put green subrect");

        let rb = runtime
            .readback_canvas_2d(canvas_id, 0, 0, 64, 64, PixelFormat::Rgba8, true)
            .expect("readback Canvas2D");
        let px_at = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        assert_eq!(px_at(&rb, 10, 10), [255, 0, 0, 255]);
        assert_eq!(px_at(&rb, 50, 10), [0, 0, 255, 255]);
        assert_eq!(px_at(&rb, 30, 30), [0, 255, 0, 255]);

        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(64).expect("nonzero"),
                height: NonZeroU32::new(64).expect("nonzero"),
            },
            Some("canvas2d_zero_copy_draw"),
        );
        let mut main_scene = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("extent"));
        main_scene.draw_cached_image(CachedImageDraw {
            image_id: canvas_image_id,
            destination: Rect::new(0.0, 0.0, 64.0, 64.0),
            image_transform: Transform2d::IDENTITY,
            interpolation_quality: 1,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: false,
        });
        runtime
            .render(
                &main_scene.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("render zero-copy Canvas2D into main scene");
        let main_px = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(px_at(&main_px, 10, 10), [255, 0, 0, 255]);
        assert_eq!(px_at(&main_px, 50, 10), [0, 0, 255, 255]);
        assert_eq!(px_at(&main_px, 30, 30), [0, 255, 0, 255]);

        runtime.destroy_canvas_2d(canvas_id);
        assert!(!runtime.has_cached_image(canvas_image_id));
    }

    #[test]
    fn remote_canvas_2d_put_pixels_async_preserves_fifo_order() {
        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let canvas_id = 8_u64;
        runtime
            .create_canvas_2d(canvas_id, 16, 16, PixelFormat::Rgba8, ColorSpace::Srgb)
            .expect("create Remote 2D Canvas");

        let mut red_patch = vec![0_u8; 4 * 4 * 4];
        for px in red_patch.as_chunks_mut::<4>().0 {
            *px = [255, 0, 0, 255];
        }
        let mut yellow_patch = vec![0_u8; 4 * 4 * 4];
        for px in yellow_patch.as_chunks_mut::<4>().0 {
            *px = [255, 255, 0, 255];
        }
        runtime
            .put_canvas_2d_pixels_async(canvas_id, 0, 0, 4, 4, red_patch, PixelFormat::Rgba8, true)
            .expect("enqueue first async put_canvas_2d_pixels");
        runtime
            .put_canvas_2d_pixels_async(
                canvas_id,
                0,
                0,
                4,
                4,
                yellow_patch,
                PixelFormat::Rgba8,
                true,
            )
            .expect("enqueue second async put_canvas_2d_pixels");

        let rb = runtime
            .readback_canvas_2d(canvas_id, 0, 0, 4, 4, PixelFormat::Rgba8, false)
            .expect("readback after async put_canvas_2d_pixels");
        assert_eq!(&rb[0..4], &[255, 255, 0, 255]);
        runtime.destroy_canvas_2d(canvas_id);
    }

    fn build_initial_retained_layer_commit(canvas_id: u64) -> super::RetainedLayerCommit {
        use std::sync::Arc;

        use super::{
            InterpolationQuality, RetainedLayerCommit, RetainedLayerContent, RetainedLayerOp,
            RetainedLayerProps, canvas_2d_image_id,
        };
        let white = Rgba8 {
            red: 255,
            green: 255,
            blue: 255,
            alpha: 255,
        };
        let red = Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        };
        RetainedLayerCommit {
            viewport_width: 128,
            viewport_height: 128,
            scale: 1.0,
            root_layers: vec![1, 2, 3],
            mutations: vec![
                RetainedLayerOp::Create {
                    layer_id: 1,
                    parent_id: None,
                    properties: RetainedLayerProps {
                        bounds: Rect::new(0.0, 0.0, 128.0, 128.0),
                        z_order: 0,
                        ..RetainedLayerProps::default()
                    },
                },
                RetainedLayerOp::UpdateContent {
                    layer_id: 1,
                    content: RetainedLayerContent::Picture {
                        submission: Arc::new(solid_rect_scene(
                            128.0,
                            128.0,
                            Rect::new(0.0, 0.0, 128.0, 128.0),
                            white,
                        )),
                        content_size: [128, 128],
                    },
                },
                RetainedLayerOp::Create {
                    layer_id: 2,
                    parent_id: None,
                    properties: RetainedLayerProps {
                        bounds: Rect::new(10.0, 10.0, 34.0, 34.0),
                        z_order: 1,
                        ..RetainedLayerProps::default()
                    },
                },
                RetainedLayerOp::UpdateContent {
                    layer_id: 2,
                    content: RetainedLayerContent::Picture {
                        submission: Arc::new(solid_rect_scene(
                            24.0,
                            24.0,
                            Rect::new(0.0, 0.0, 24.0, 24.0),
                            red,
                        )),
                        content_size: [24, 24],
                    },
                },
                RetainedLayerOp::Create {
                    layer_id: 3,
                    parent_id: None,
                    properties: RetainedLayerProps {
                        bounds: Rect::new(90.0, 90.0, 114.0, 114.0),
                        z_order: 2,
                        ..RetainedLayerProps::default()
                    },
                },
                RetainedLayerOp::UpdateContent {
                    layer_id: 3,
                    content: RetainedLayerContent::ExternalSlot {
                        image_id: canvas_2d_image_id(canvas_id),
                        src_size: [24, 24],
                        sampling: InterpolationQuality::Linear,
                    },
                },
            ],
        }
    }

    #[test]
    fn retained_layer_tree_transform_update_without_rerasterize_and_external_slot() {
        use super::{RetainedLayerCommit, RetainedLayerOp, RetainedLayerProps};
        use crate::scene::Transform2d;

        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(128).expect("nonzero"),
                height: NonZeroU32::new(128).expect("nonzero"),
            },
            Some("retained_layer_tree_test"),
        );

        let canvas_id = 11_u64;
        let green = Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        };
        runtime
            .create_canvas_2d(canvas_id, 24, 24, PixelFormat::Rgba8, ColorSpace::Srgb)
            .expect("create external canvas");
        runtime
            .commit_canvas_2d_ops(
                canvas_id,
                &solid_rect_scene(24.0, 24.0, Rect::new(0.0, 0.0, 24.0, 24.0), green),
                true,
            )
            .expect("draw green canvas");

        runtime
            .apply_retained_layer_commit(&build_initial_retained_layer_commit(canvas_id))
            .expect("apply initial commit");
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render initial retained layers");
        assert_eq!(runtime.retained_layer_rasterize_count_for_test(), 2);

        let px_at = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 128 + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        let px1 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(px_at(&px1, 20, 20), [255, 0, 0, 255]);
        assert_eq!(px_at(&px1, 60, 40), [255, 255, 255, 255]);
        assert_eq!(px_at(&px1, 100, 100), [0, 255, 0, 255]);

        let commit2 = RetainedLayerCommit {
            viewport_width: 128,
            viewport_height: 128,
            scale: 1.0,
            root_layers: vec![1, 2, 3],
            mutations: vec![RetainedLayerOp::UpdateProperties {
                layer_id: 2,
                properties: RetainedLayerProps {
                    bounds: Rect::new(10.0, 10.0, 34.0, 34.0),
                    transform: Transform2d {
                        a: 1.0,
                        b: 0.0,
                        c: 0.0,
                        d: 1.0,
                        e: 40.0,
                        f: 20.0,
                    },
                    z_order: 1,
                    ..RetainedLayerProps::default()
                },
            }],
        };
        runtime
            .apply_retained_layer_commit(&commit2)
            .expect("apply transform-only commit");
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render shifted retained layers");
        assert_eq!(runtime.retained_layer_rasterize_count_for_test(), 2);

        let px2 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(px_at(&px2, 20, 20), [255, 255, 255, 255]);
        assert_eq!(px_at(&px2, 60, 40), [255, 0, 0, 255]);
        assert_eq!(px_at(&px2, 100, 100), [0, 255, 0, 255]);

        runtime.clear_retained_layers();
        runtime.destroy_canvas_2d(canvas_id);
    }

    fn single_cached_image_scene(
        width: f64,
        height: f64,
        image_id: u64,
    ) -> crate::scene::SceneSubmission {
        use crate::scene::{CachedImageDraw, CherenkovScene, PageExtent, Transform2d};

        let mut scene = CherenkovScene::new(PageExtent::new(width, height).expect("valid extent"));
        scene.draw_cached_image(CachedImageDraw {
            image_id,
            destination: Rect::new(0.0, 0.0, width, height),
            image_transform: Transform2d::IDENTITY,
            interpolation_quality: 2,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: false,
        });
        scene.finish_submission()
    }

    fn make_solid_picture_ops(
        layer_id: u64,
        parent_id: Option<u64>,
        properties: super::RetainedLayerProps,
        size: [u32; 2],
        color: Rgba8,
    ) -> [super::RetainedLayerOp; 2] {
        use std::sync::Arc;

        use super::{RetainedLayerContent, RetainedLayerOp};

        let w = f64::from(size[0]);
        let h = f64::from(size[1]);
        [
            RetainedLayerOp::Create {
                layer_id,
                parent_id,
                properties,
            },
            RetainedLayerOp::UpdateContent {
                layer_id,
                content: RetainedLayerContent::Picture {
                    submission: Arc::new(solid_rect_scene(w, h, Rect::new(0.0, 0.0, w, h), color)),
                    content_size: size,
                },
            },
        ]
    }

    fn make_slot_and_passthrough_ops(
        slot_canvas_id: u64,
        passthrough_canvas_id: u64,
    ) -> [super::RetainedLayerOp; 4] {
        use std::sync::Arc;

        use super::{
            InterpolationQuality, RetainedLayerContent, RetainedLayerOp, RetainedLayerProps,
            canvas_2d_image_id,
        };

        [
            RetainedLayerOp::Create {
                layer_id: 5,
                parent_id: None,
                properties: RetainedLayerProps {
                    bounds: Rect::new(16.0, 100.0, 56.0, 140.0),
                    z_order: 3,
                    ..RetainedLayerProps::default()
                },
            },
            RetainedLayerOp::UpdateContent {
                layer_id: 5,
                content: RetainedLayerContent::ExternalSlot {
                    image_id: canvas_2d_image_id(slot_canvas_id),
                    src_size: [40, 40],
                    sampling: InterpolationQuality::Linear,
                },
            },
            RetainedLayerOp::Create {
                layer_id: 6,
                parent_id: None,
                properties: RetainedLayerProps {
                    bounds: Rect::new(96.0, 96.0, 136.0, 136.0),
                    z_order: 4,
                    ..RetainedLayerProps::default()
                },
            },
            RetainedLayerOp::UpdateContent {
                layer_id: 6,
                content: RetainedLayerContent::Picture {
                    submission: Arc::new(single_cached_image_scene(
                        40.0,
                        40.0,
                        canvas_2d_image_id(passthrough_canvas_id),
                    )),
                    content_size: [40, 40],
                },
            },
        ]
    }

    fn build_direct_vs_cherenkov_retained_commit(
        slot_canvas_id: u64,
        passthrough_canvas_id: u64,
    ) -> super::RetainedLayerCommit {
        use super::{RetainedLayerCommit, RetainedLayerOp, RetainedLayerProps};
        use crate::scene::Transform2d;

        let rgba = |red, green, blue| Rgba8 {
            red,
            green,
            blue,
            alpha: 255,
        };
        let (sin_a, cos_a) = std::f64::consts::FRAC_PI_6.sin_cos();

        let mut mutations = Vec::new();
        mutations.extend(make_solid_picture_ops(
            1,
            None,
            RetainedLayerProps {
                bounds: Rect::new(0.0, 0.0, 160.0, 160.0),
                z_order: 0,
                ..RetainedLayerProps::default()
            },
            [160, 160],
            rgba(255, 255, 255),
        ));
        mutations.extend(make_solid_picture_ops(
            2,
            None,
            RetainedLayerProps {
                bounds: Rect::new(20.0, 20.0, 68.0, 68.0),
                anchor_point: [0.5, 0.5],
                transform: Transform2d {
                    a: cos_a,
                    b: sin_a,
                    c: -sin_a,
                    d: cos_a,
                    e: 6.0,
                    f: 4.0,
                },
                opacity: 0.6,
                z_order: 1,
                ..RetainedLayerProps::default()
            },
            [48, 48],
            rgba(240, 32, 48),
        ));
        mutations.push(RetainedLayerOp::Create {
            layer_id: 3,
            parent_id: None,
            properties: RetainedLayerProps {
                bounds: Rect::new(100.0, 16.0, 140.0, 56.0),
                scroll_offset: [8.0, 6.0],
                masks_to_bounds: true,
                z_order: 2,
                ..RetainedLayerProps::default()
            },
        });
        mutations.extend(make_solid_picture_ops(
            4,
            Some(3),
            RetainedLayerProps {
                bounds: Rect::new(0.0, 0.0, 60.0, 60.0),
                z_order: 0,
                ..RetainedLayerProps::default()
            },
            [60, 60],
            rgba(30, 90, 235),
        ));
        mutations.extend(make_slot_and_passthrough_ops(
            slot_canvas_id,
            passthrough_canvas_id,
        ));

        RetainedLayerCommit {
            viewport_width: 160,
            viewport_height: 160,
            scale: 1.0,
            root_layers: vec![1, 2, 3, 5, 6],
            mutations,
        }
    }

    fn verify_retained_direct_vs_cherenkov_srgb(
        runtime: &RenderRuntime,
        size: RenderSize,
        passthrough_canvas_id: u64,
        sample_points: &[(usize, usize)],
    ) {
        let srgb_direct = PageTexture::new(runtime.device(), size, Some("retained_srgb_direct"));
        let srgb_cherenkov =
            PageTexture::new(runtime.device(), size, Some("retained_srgb_cherenkov"));

        runtime
            .render_retained_layers(&srgb_direct, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render direct sRGB");
        assert_eq!(runtime.retained_layer_rasterize_count_for_test(), 3);
        assert_eq!(runtime.retained_direct_blit_count_for_test(), 1);

        runtime.set_force_cherenkov_retained_for_test(true);
        runtime
            .render_retained_layers(&srgb_cherenkov, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render cherenkov sRGB");
        assert_eq!(runtime.retained_direct_blit_count_for_test(), 1);

        let direct_px = readback_rgba8(runtime.device(), runtime.queue(), &srgb_direct);
        let cherenkov_px = readback_rgba8(runtime.device(), runtime.queue(), &srgb_cherenkov);
        for &(x, y) in sample_points {
            let idx = (y * 160 + x) * 4;
            for c in 0..4 {
                let diff = direct_px[idx + c].abs_diff(cherenkov_px[idx + c]);
                assert!(
                    diff <= 2,
                    "sRGB mismatch at ({x},{y}) channel {c}: direct={} cherenkov={}",
                    direct_px[idx + c],
                    cherenkov_px[idx + c]
                );
            }
        }
        let clip_out_idx = (36 * 160 + 145) * 4;
        assert_eq!(
            &direct_px[clip_out_idx..clip_out_idx + 4],
            &[255, 255, 255, 255]
        );
        let pt_idx = (116 * 160 + 116) * 4;
        assert_eq!(&direct_px[pt_idx..pt_idx + 4], &[24, 200, 220, 255]);

        // Updating passthrough canvas updates rendered pixels with ZERO extra layer rasterizations.
        let yellow = Rgba8 {
            red: 245,
            green: 220,
            blue: 15,
            alpha: 255,
        };
        runtime
            .commit_canvas_2d_ops_async(
                passthrough_canvas_id,
                solid_rect_scene(40.0, 40.0, Rect::new(0.0, 0.0, 40.0, 40.0), yellow),
                true,
            )
            .expect("update passthrough canvas");
        runtime.set_force_cherenkov_retained_for_test(false);
        runtime
            .render_retained_layers(&srgb_direct, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("re-render direct sRGB after canvas update");
        assert_eq!(runtime.retained_layer_rasterize_count_for_test(), 3);
        let updated_px = readback_rgba8(runtime.device(), runtime.queue(), &srgb_direct);
        assert_eq!(&updated_px[pt_idx..pt_idx + 4], &[245, 220, 15, 255]);
    }

    #[allow(clippy::too_many_lines)]
    fn verify_retained_direct_vs_cherenkov_f16(
        runtime: &RenderRuntime,
        size: RenderSize,
        sample_points: &[(usize, usize)],
    ) {
        use super::{RetainedLayerCommit, RetainedLayerOp, RetainedLayerProps};
        use crate::scene::RoundedRectRadii;

        let f16_direct = PageTexture::new_with_format(
            runtime.device(),
            size,
            Some("retained_f16_direct"),
            wgpu::TextureFormat::Rgba16Float,
        );
        let f16_cherenkov = PageTexture::new_with_format(
            runtime.device(),
            size,
            Some("retained_f16_cherenkov"),
            wgpu::TextureFormat::Rgba16Float,
        );
        runtime
            .render_retained_layers(
                &f16_direct,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                1.0,
            )
            .expect("render direct Rgba16F LinearDisplayP3");
        // SDR direct-eligible Picture layers stay cached in Rgba8Unorm and are
        // composited directly to Rgba16F LinearDisplayP3 without re-rasterizing.
        assert_eq!(runtime.retained_layer_rasterize_count_for_test(), 3);
        assert_eq!(runtime.retained_direct_blit_count_for_test(), 3);

        runtime.set_force_cherenkov_retained_for_test(true);
        runtime
            .render_retained_layers(
                &f16_cherenkov,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                1.0,
            )
            .expect("render cherenkov Rgba16F LinearDisplayP3");
        assert_eq!(runtime.retained_direct_blit_count_for_test(), 3);

        let f16_direct_px = readback_rgba16f(runtime.device(), runtime.queue(), &f16_direct);
        let f16_cherenkov_px = readback_rgba16f(runtime.device(), runtime.queue(), &f16_cherenkov);
        for &(x, y) in sample_points {
            let idx = y * 160 + x;
            for c in 0..4 {
                let diff = (f16_direct_px[idx][c] - f16_cherenkov_px[idx][c]).abs();
                assert!(
                    diff <= 0.015,
                    "Rgba16F LinearDisplayP3 mismatch at ({x},{y}) ch {c}: direct={} cherenkov={}",
                    f16_direct_px[idx][c],
                    f16_cherenkov_px[idx][c]
                );
            }
        }

        // Verify rounded_clip triggers seamless Cherenkov fallback.
        runtime.set_force_cherenkov_retained_for_test(false);
        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 160,
                viewport_height: 160,
                scale: 1.0,
                root_layers: vec![1, 2, 3, 5, 6],
                mutations: vec![RetainedLayerOp::UpdateProperties {
                    layer_id: 2,
                    properties: RetainedLayerProps {
                        bounds: Rect::new(20.0, 20.0, 68.0, 68.0),
                        rounded_clip: Some((
                            Rect::new(0.0, 0.0, 48.0, 48.0),
                            RoundedRectRadii::from_single_radius(10.0),
                        )),
                        z_order: 1,
                        ..RetainedLayerProps::default()
                    },
                }],
            })
            .expect("apply rounded_clip commit");
        let direct_before = runtime.retained_direct_blit_count_for_test();
        runtime
            .render_retained_layers(
                &f16_direct,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                1.0,
            )
            .expect("render rounded_clip direct");
        assert_eq!(
            runtime.retained_direct_blit_count_for_test(),
            direct_before + 1
        );

        // Gaussian blur also runs on the direct-blit fast path via offscreen scratch group.
        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 160,
                viewport_height: 160,
                scale: 1.0,
                root_layers: vec![1, 2, 3, 5, 6],
                mutations: vec![RetainedLayerOp::UpdateProperties {
                    layer_id: 2,
                    properties: RetainedLayerProps {
                        bounds: Rect::new(20.0, 20.0, 68.0, 68.0),
                        blur_sigma: Some(4.0),
                        z_order: 1,
                        ..RetainedLayerProps::default()
                    },
                }],
            })
            .expect("apply blur_sigma commit");
        let direct_before_blur = runtime.retained_direct_blit_count_for_test();
        runtime
            .render_retained_layers(
                &f16_direct,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                1.0,
            )
            .expect("render blur_sigma direct");
        assert_eq!(
            runtime.retained_direct_blit_count_for_test(),
            direct_before_blur + 1
        );

        // Backdrop sampling also stays on the direct path for linear P3.
        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 160,
                viewport_height: 160,
                scale: 1.0,
                root_layers: vec![1, 2, 3, 5, 6],
                mutations: vec![RetainedLayerOp::UpdateProperties {
                    layer_id: 2,
                    properties: RetainedLayerProps {
                        bounds: Rect::new(20.0, 20.0, 68.0, 68.0),
                        backdrop_blur_sigma: Some(4.0),
                        z_order: 1,
                        ..RetainedLayerProps::default()
                    },
                }],
            })
            .expect("apply backdrop_blur_sigma commit");
        let direct_before_backdrop = runtime.retained_direct_blit_count_for_test();
        runtime
            .render_retained_layers(
                &f16_direct,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                1.0,
            )
            .expect("render backdrop_blur_sigma direct");
        assert_eq!(
            runtime.retained_direct_blit_count_for_test(),
            direct_before_backdrop + 1
        );
    }

    #[test]
    fn retained_layer_direct_blitter_matches_cherenkov_srgb_and_rgba16f_linear_p3() {
        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let size = RenderSize {
            width: NonZeroU32::new(160).expect("nonzero"),
            height: NonZeroU32::new(160).expect("nonzero"),
        };
        let slot_canvas_id = 21_u64;
        let passthrough_canvas_id = 22_u64;
        let green = Rgba8 {
            red: 20,
            green: 210,
            blue: 40,
            alpha: 255,
        };
        let cyan = Rgba8 {
            red: 24,
            green: 200,
            blue: 220,
            alpha: 255,
        };
        runtime
            .create_canvas_2d(slot_canvas_id, 40, 40, PixelFormat::Rgba8, ColorSpace::Srgb)
            .expect("create slot canvas");
        runtime
            .create_canvas_2d(
                passthrough_canvas_id,
                40,
                40,
                PixelFormat::Rgba8,
                ColorSpace::Srgb,
            )
            .expect("create passthrough canvas");
        runtime
            .commit_canvas_2d_ops_async(
                slot_canvas_id,
                solid_rect_scene(40.0, 40.0, Rect::new(0.0, 0.0, 40.0, 40.0), green),
                true,
            )
            .expect("async commit slot canvas");
        runtime
            .commit_canvas_2d_ops_async(
                passthrough_canvas_id,
                solid_rect_scene(40.0, 40.0, Rect::new(0.0, 0.0, 40.0, 40.0), cyan),
                true,
            )
            .expect("async commit passthrough canvas");
        runtime
            .apply_retained_layer_commit_async(build_direct_vs_cherenkov_retained_commit(
                slot_canvas_id,
                passthrough_canvas_id,
            ))
            .expect("async apply retained commit");

        let sample_points = [
            (8, 8),
            (50, 48),
            (120, 36),
            (145, 36),
            (36, 120),
            (116, 116),
        ];
        verify_retained_direct_vs_cherenkov_srgb(
            &runtime,
            size,
            passthrough_canvas_id,
            &sample_points,
        );
        verify_retained_direct_vs_cherenkov_f16(&runtime, size, &sample_points);

        runtime.clear_retained_layers();
        runtime.destroy_canvas_2d(slot_canvas_id);
        runtime.destroy_canvas_2d(passthrough_canvas_id);
    }

    fn vram_test_layer_props(opacity: f32, z_order: i32) -> super::RetainedLayerProps {
        super::RetainedLayerProps {
            bounds: Rect::new(0.0, 0.0, 64.0, 64.0),
            opacity,
            z_order,
            ..super::RetainedLayerProps::default()
        }
    }

    fn build_two_layer_vram_init_commit() -> super::RetainedLayerCommit {
        let mut mutations = Vec::new();
        mutations.extend(make_solid_picture_ops(
            1,
            None,
            vram_test_layer_props(1.0, 0),
            [64, 64],
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
        ));
        mutations.extend(make_solid_picture_ops(
            2,
            None,
            vram_test_layer_props(0.0, 1),
            [64, 64],
            Rgba8 {
                red: 0,
                green: 255,
                blue: 0,
                alpha: 255,
            },
        ));
        super::RetainedLayerCommit {
            viewport_width: 64,
            viewport_height: 64,
            scale: 1.0,
            root_layers: vec![1, 2],
            mutations,
        }
    }

    #[test]
    fn retained_layer_tree_vram_budget_evicts_lru_and_rerasterizes_cleanly() {
        use super::{RetainedLayerCommit, RetainedLayerOp};

        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        // Budget fits one 64x64 Rgba8 layer (16,384 bytes) but not two (32,768 bytes).
        runtime.set_retained_layer_cache_max_bytes_for_test(20_000);
        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(64).expect("nonzero"),
                height: NonZeroU32::new(64).expect("nonzero"),
            },
            Some("retained_vram_budget_test"),
        );
        let update_opacities = |o1: f32, o2: f32| RetainedLayerCommit {
            viewport_width: 64,
            viewport_height: 64,
            scale: 1.0,
            root_layers: vec![1, 2],
            mutations: vec![
                RetainedLayerOp::UpdateProperties {
                    layer_id: 1,
                    properties: vram_test_layer_props(o1, 0),
                },
                RetainedLayerOp::UpdateProperties {
                    layer_id: 2,
                    properties: vram_test_layer_props(o2, 1),
                },
            ],
        };
        let render_and_check = |commit: RetainedLayerCommit,
                                expected_rast: u64,
                                expected_bytes: usize,
                                expected_px: Option<[u8; 4]>| {
            runtime
                .apply_retained_layer_commit(&commit)
                .expect("apply commit");
            runtime
                .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
                .expect("render retained layers");
            assert_eq!(
                runtime.retained_layer_rasterize_count_for_test(),
                expected_rast
            );
            assert_eq!(
                runtime.retained_layer_cached_bytes_for_test(),
                expected_bytes
            );
            if let Some(px) = expected_px {
                assert_eq!(
                    &readback_rgba8(runtime.device(), runtime.queue(), &target)[0..4],
                    &px
                );
            }
        };

        // Frame 1: layer 1 visible -> 16 KiB cached.
        render_and_check(
            build_two_layer_vram_init_commit(),
            1,
            64 * 64 * 4,
            Some([255, 0, 0, 255]),
        );
        // Frame 2: switch to layer 2 -> layer 1 evicted by LRU budget.
        render_and_check(
            update_opacities(0.0, 1.0),
            2,
            64 * 64 * 4,
            Some([0, 255, 0, 255]),
        );
        // Frame 3: switch back to layer 1 -> re-rasterizes cleanly, evicts layer 2.
        render_and_check(
            update_opacities(1.0, 0.0),
            3,
            64 * 64 * 4,
            Some([255, 0, 0, 255]),
        );
        // Frame 4: both layers visible -> neither current-frame layer is evicted.
        render_and_check(update_opacities(1.0, 1.0), 4, 2 * 64 * 64 * 4, None);
        runtime.clear_retained_layers();
    }

    fn mixed_fill_and_cached_image_scene(video_image_id: u64) -> crate::scene::SceneSubmission {
        use crate::scene::{CachedImageDraw, CherenkovScene, PageExtent, Transform2d};

        let mut scene = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("extent"));
        scene.set_fill_color(Rgba8 {
            red: 16,
            green: 16,
            blue: 16,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(0.0, 0.0, 64.0, 64.0));
        scene.draw_cached_image(CachedImageDraw {
            image_id: video_image_id,
            destination: Rect::new(8.0, 8.0, 24.0, 24.0),
            image_transform: Transform2d {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 8.0,
                f: 8.0,
            },
            interpolation_quality: 1,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: false,
        });
        scene.finish_submission()
    }

    #[test]
    fn retained_layer_picture_invalidates_only_layers_referencing_updated_image() {
        use std::sync::Arc;

        use super::{
            RetainedLayerCommit, RetainedLayerContent, RetainedLayerOp, RetainedLayerProps,
        };

        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let video_image_id = 0x8000_0001_u64;
        let upload_frame = |rgba: [u8; 4]| {
            runtime
                .replace_cached_image_owned(
                    video_image_id,
                    16,
                    16,
                    [rgba; 16 * 16].as_flattened().to_vec(),
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                    true,
                )
                .expect("replace video frame")
        };
        upload_frame([255, 0, 0, 255]);

        let mut mutations = vec![
            RetainedLayerOp::Create {
                layer_id: 1,
                parent_id: None,
                properties: RetainedLayerProps {
                    bounds: Rect::new(0.0, 0.0, 64.0, 64.0),
                    z_order: 0,
                    ..RetainedLayerProps::default()
                },
            },
            RetainedLayerOp::UpdateContent {
                layer_id: 1,
                content: RetainedLayerContent::Picture {
                    submission: Arc::new(mixed_fill_and_cached_image_scene(video_image_id)),
                    content_size: [64, 64],
                },
            },
        ];
        mutations.extend(make_solid_picture_ops(
            2,
            None,
            RetainedLayerProps {
                bounds: Rect::new(64.0, 0.0, 128.0, 64.0),
                z_order: 1,
                ..RetainedLayerProps::default()
            },
            [64, 64],
            Rgba8 {
                red: 0,
                green: 0,
                blue: 255,
                alpha: 255,
            },
        ));
        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 128,
                viewport_height: 64,
                scale: 1.0,
                root_layers: vec![1, 2],
                mutations,
            })
            .expect("apply initial commit");

        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(128).expect("nonzero"),
                height: NonZeroU32::new(64).expect("nonzero"),
            },
            Some("retained_live_video_invalidation"),
        );
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render frame 1");
        assert_eq!(runtime.retained_layer_rasterize_count_for_test(), 2);
        let px1 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let video_idx = (16 * 128 + 16) * 4;
        let sibling_idx = (16 * 128 + 96) * 4;
        assert_eq!(&px1[video_idx..video_idx + 4], &[255, 0, 0, 255]);
        assert_eq!(&px1[sibling_idx..sibling_idx + 4], &[0, 0, 255, 255]);

        // Update video image in place WITHOUT a new CommitLayerTree: only layer 1 re-rasterizes.
        upload_frame([0, 255, 0, 255]);
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render frame 2");
        assert_eq!(runtime.retained_layer_rasterize_count_for_test(), 3);
        let px2 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(&px2[video_idx..video_idx + 4], &[0, 255, 0, 255]);
        assert_eq!(&px2[sibling_idx..sibling_idx + 4], &[0, 0, 255, 255]);

        runtime.clear_retained_layers();
        runtime.unregister_cached_image(video_image_id);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn mixed_picture_with_remote_canvas_gpu_texture_renders_rgba16f_linear_p3() {
        use std::sync::Arc;

        use super::{
            RetainedLayerCommit, RetainedLayerContent, RetainedLayerOp, RetainedLayerProps,
            canvas_2d_image_id,
        };
        use crate::scene::{CachedImageDraw, Transform2d};

        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let canvas_id = 77_u64;
        runtime
            .create_canvas_2d(canvas_id, 64, 64, PixelFormat::Rgba8, ColorSpace::Srgb)
            .expect("create remote canvas 2d");

        let mut canvas_scene = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("extent"));
        canvas_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 32.0, 32.0),
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
        );
        runtime
            .commit_canvas_2d_ops(canvas_id, &canvas_scene.finish_submission(), true)
            .expect("commit canvas ops");

        // Build a mixed Picture layer (background FillRect + Remote Canvas2D GpuTexture)
        // rendered into an Rgba16F / LinearDisplayP3 target — the exact MonelGpuSurface path
        // that executes `lower_ops_into_layer` on `SceneOp::CachedImage` with `GpuTexture`.
        let mut page = CherenkovScene::new(PageExtent::new(128.0, 128.0).expect("extent"));
        page.fill_rect_with_color(
            Rect::new(0.0, 0.0, 128.0, 128.0),
            Rgba8 {
                red: 0,
                green: 0,
                blue: 255,
                alpha: 255,
            },
        );
        page.draw_cached_image(CachedImageDraw {
            image_id: canvas_2d_image_id(canvas_id),
            destination: Rect::new(16.0, 16.0, 80.0, 80.0),
            image_transform: Transform2d {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 16.0,
                f: 16.0,
            },
            interpolation_quality: 1,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: false,
        });
        let submission = Arc::new(page.finish_submission());
        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 128,
                viewport_height: 128,
                scale: 1.0,
                root_layers: vec![1],
                mutations: vec![
                    RetainedLayerOp::Create {
                        layer_id: 1,
                        parent_id: None,
                        properties: RetainedLayerProps {
                            bounds: Rect::new(0.0, 0.0, 128.0, 128.0),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 1,
                        content: RetainedLayerContent::Picture {
                            submission,
                            content_size: [128, 128],
                        },
                    },
                ],
            })
            .expect("apply retained commit");

        let target = PageTexture::new_with_format(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(128).expect("nonzero"),
                height: NonZeroU32::new(128).expect("nonzero"),
            },
            Some("mixed_canvas_rgba16f"),
            wgpu::TextureFormat::Rgba16Float,
        );
        runtime
            .render_retained_layers(
                &target,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                1.0,
            )
            .expect("render mixed picture with Remote Canvas2D into Rgba16F LinearDisplayP3");

        let pixels = readback_rgba16f(runtime.device(), runtime.queue(), &target);
        // Inside red quadrant of the embedded Remote Canvas2D (16 + 10, 16 + 10) = (26, 26)
        let red_px = pixels[26 * 128 + 26];
        assert!(
            red_px[0] > 0.7 && red_px[1] < 0.15 && red_px[2] < 0.15 && red_px[3] > 0.95,
            "expected red canvas pixel in Rgba16F LinearDisplayP3, got {red_px:?}"
        );
        // Background outside the canvas at (4, 4) must remain blue
        let bg_px = pixels[4 * 128 + 4];
        assert!(
            bg_px[2] > 0.7 && bg_px[0] < 0.15 && bg_px[1] < 0.15 && bg_px[3] > 0.95,
            "expected blue background pixel in Rgba16F LinearDisplayP3, got {bg_px:?}"
        );

        // Subsequent GPU readback on the same canvas must complete immediately without stall.
        let mut canvas_scene2 = CherenkovScene::new(PageExtent::new(64.0, 64.0).expect("extent"));
        canvas_scene2.fill_rect_with_color(
            Rect::new(0.0, 0.0, 32.0, 32.0),
            Rgba8 {
                red: 0,
                green: 255,
                blue: 0,
                alpha: 255,
            },
        );
        runtime
            .commit_canvas_2d_ops(canvas_id, &canvas_scene2.finish_submission(), false)
            .expect("second canvas ops commit");
        let rb = runtime
            .readback_canvas_2d(canvas_id, 10, 10, 1, 1, PixelFormat::Rgba8, false)
            .expect("readback after Rgba16F retained layer render");
        assert_eq!(rb, vec![0, 255, 0, 255]);

        runtime.destroy_canvas_2d(canvas_id);
        assert!(!runtime.has_cached_image(canvas_2d_image_id(canvas_id)));
        assert!(
            runtime
                .readback_canvas_2d(canvas_id, 10, 10, 1, 1, PixelFormat::Rgba8, false)
                .is_err()
        );
        // The page can release a canvas before replacing the displayed picture.
        // Its last pixels still belong to that picture, not to a new canvas.
        for recreate in [false, true] {
            if recreate {
                runtime
                    .create_canvas_2d(canvas_id, 64, 64, PixelFormat::Rgba8, ColorSpace::Srgb)
                    .expect("reuse the canvas id with a transparent texture");
            }
            runtime
                .render_retained_layers(
                    &target,
                    PixelFormat::Rgba16F,
                    ColorSpace::LinearDisplayP3,
                    1.0,
                )
                .expect("repaint the retained picture after canvas destruction");
            let pixel = readback_rgba16f(runtime.device(), runtime.queue(), &target)[26 * 128 + 26];
            assert!(pixel[1] > 0.7 && pixel[2] < 0.15, "canvas pixel: {pixel:?}");
        }
        runtime.clear_retained_layers();
        runtime.destroy_canvas_2d(canvas_id);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn retained_layers_retina_scale_2x_fills_viewport_and_aligns_children() {
        use std::sync::Arc;

        use super::{
            RetainedLayerCommit, RetainedLayerContent, RetainedLayerOp, RetainedLayerProps,
            canvas_2d_image_id,
        };
        use crate::scene::{CachedImageDraw, Transform2d};

        let Ok(runtime) = RenderRuntime::new() else {
            return;
        };

        // Logical 160x120 root Picture layer with distinct colors in all 4 quadrants.
        let mut root_scene = CherenkovScene::new(PageExtent::new(160.0, 120.0).expect("extent"));
        // Top-left (0..80, 0..60): red
        root_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 80.0, 60.0),
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
        );
        // Top-right (80..160, 0..60): green
        root_scene.fill_rect_with_color(
            Rect::new(80.0, 0.0, 160.0, 60.0),
            Rgba8 {
                red: 0,
                green: 255,
                blue: 0,
                alpha: 255,
            },
        );
        // Bottom-left (0..80, 60..120): blue
        root_scene.fill_rect_with_color(
            Rect::new(0.0, 60.0, 80.0, 120.0),
            Rgba8 {
                red: 0,
                green: 0,
                blue: 255,
                alpha: 255,
            },
        );
        // Bottom-right (80..160, 60..120): yellow
        root_scene.fill_rect_with_color(
            Rect::new(80.0, 60.0, 160.0, 120.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 0,
                alpha: 255,
            },
        );
        let root_submission = Arc::new(root_scene.finish_submission());

        // Positioned composited child Picture layer at logical (100, 70), size 40x30:
        // left half cyan, right half magenta — verifies child content fills its full 80x60
        // physical bounds rather than shrinking to its top-left 40x30 corner.
        let mut child_scene = CherenkovScene::new(PageExtent::new(40.0, 30.0).expect("extent"));
        child_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 20.0, 30.0),
            Rgba8 {
                red: 0,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        child_scene.fill_rect_with_color(
            Rect::new(20.0, 0.0, 40.0, 30.0),
            Rgba8 {
                red: 255,
                green: 0,
                blue: 255,
                alpha: 255,
            },
        );
        let child_submission = Arc::new(child_scene.finish_submission());

        // Single-CachedImage passthrough child Picture layer at logical (10, 70), size 40x30:
        // filled with solid white via Remote 2D Canvas so try_extract_passthrough_cached_image
        // takes the zero-copy path.
        let canvas_id = 777;
        runtime
            .create_canvas_2d(canvas_id, 40, 30, PixelFormat::Rgba8, ColorSpace::Srgb)
            .expect("create passthrough canvas");
        let mut canvas_scene = CherenkovScene::new(PageExtent::new(40.0, 30.0).expect("extent"));
        canvas_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 40.0, 30.0),
            Rgba8 {
                red: 255,
                green: 255,
                blue: 255,
                alpha: 255,
            },
        );
        runtime
            .commit_canvas_2d_ops(canvas_id, &canvas_scene.finish_submission(), true)
            .expect("commit passthrough canvas");

        let mut pass_scene = CherenkovScene::new(PageExtent::new(40.0, 30.0).expect("extent"));
        pass_scene.draw_cached_image(CachedImageDraw {
            image_id: canvas_2d_image_id(canvas_id),
            destination: Rect::new(0.0, 0.0, 40.0, 30.0),
            image_transform: Transform2d {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 0.0,
                f: 0.0,
            },
            interpolation_quality: 1,
            composite_operator: 2,
            blend_mode: 1,
            is_opaque: true,
        });
        let pass_submission = Arc::new(pass_scene.finish_submission());

        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 160,
                viewport_height: 120,
                scale: 2.0,
                root_layers: vec![1],
                mutations: vec![
                    RetainedLayerOp::Create {
                        layer_id: 1,
                        parent_id: None,
                        properties: RetainedLayerProps {
                            bounds: Rect::new(0.0, 0.0, 160.0, 120.0),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 1,
                        content: RetainedLayerContent::Picture {
                            submission: root_submission,
                            content_size: [160, 120],
                        },
                    },
                    RetainedLayerOp::Create {
                        layer_id: 2,
                        parent_id: Some(1),
                        properties: RetainedLayerProps {
                            bounds: Rect::new(100.0, 70.0, 140.0, 100.0),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 2,
                        content: RetainedLayerContent::Picture {
                            submission: child_submission,
                            content_size: [40, 30],
                        },
                    },
                    RetainedLayerOp::Create {
                        layer_id: 3,
                        parent_id: Some(1),
                        properties: RetainedLayerProps {
                            bounds: Rect::new(10.0, 70.0, 50.0, 100.0),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 3,
                        content: RetainedLayerContent::Picture {
                            submission: pass_submission,
                            content_size: [40, 30],
                        },
                    },
                ],
            })
            .expect("apply 2x retained commit");

        // First render at 1x to also verify dynamic 1.0 -> 2.0 HiDPI scale switching
        // re-rasterizes cached layer textures without requiring a new content commit.
        let target_1x = PageTexture::new_with_format(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(160).expect("nonzero"),
                height: NonZeroU32::new(120).expect("nonzero"),
            },
            Some("retina_test_1x"),
            wgpu::TextureFormat::Rgba16Float,
        );
        runtime
            .render_retained_layers(
                &target_1x,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                1.0,
            )
            .expect("render 1x");

        let target_2x = PageTexture::new_with_format(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(320).expect("nonzero"),
                height: NonZeroU32::new(240).expect("nonzero"),
            },
            Some("retina_test_2x"),
            wgpu::TextureFormat::Rgba16Float,
        );

        let verify_2x_pixels = |pixels: &[[f32; 4]], label: &str| {
            let at = |x: usize, y: usize| pixels[y * 320 + x];
            // Note: sRGB primaries converted into LinearDisplayP3 have small off-diagonal
            // components (e.g. sRGB pure green -> Display-P3 ~ [0.177, 0.967, 0.072]).
            // Root top-left (red): physical (20, 20)
            let tl = at(20, 20);
            assert!(
                tl[0] > 0.7 && tl[1] < 0.1 && tl[2] < 0.1 && tl[3] > 0.95,
                "{label}: expected red in top-left quadrant, got {tl:?}"
            );
            // Root top-right (green): physical (300, 20) — beyond x=160!
            let tr = at(300, 20);
            assert!(
                tr[1] > 0.85 && tr[0] < 0.25 && tr[2] < 0.15 && tr[3] > 0.95,
                "{label}: expected green in top-right quadrant at (300,20), got {tr:?}"
            );
            // Root bottom-left (blue): physical (140, 220) — beyond y=120!
            let bl = at(140, 220);
            assert!(
                bl[2] > 0.85 && bl[0] < 0.1 && bl[1] < 0.1 && bl[3] > 0.95,
                "{label}: expected blue in bottom-left quadrant at (140,220), got {bl:?}"
            );
            // Root bottom-right (yellow): physical (300, 220) — previously completely blank!
            let br = at(300, 220);
            assert!(
                br[0] > 0.85 && br[1] > 0.85 && br[2] < 0.15 && br[3] > 0.95,
                "{label}: expected yellow in bottom-right quadrant at (300,220), got {br:?}"
            );
            // Positioned child Picture at logical (100..140, 70..100) => physical (200..280, 140..200).
            // Left half cyan at (220, 185); right half magenta at (260, 185) — bottom-right of child!
            let child_l = at(220, 185);
            assert!(
                child_l[0] < 0.25 && child_l[1] > 0.85 && child_l[2] > 0.85 && child_l[3] > 0.95,
                "{label}: expected cyan in child Picture left half at (220,185), got {child_l:?}"
            );
            let child_r = at(260, 185);
            assert!(
                child_r[0] > 0.7 && child_r[1] < 0.15 && child_r[2] > 0.85 && child_r[3] > 0.95,
                "{label}: expected magenta in child Picture right half at (260,185), got {child_r:?}"
            );
            // Passthrough CachedImage child at logical (10..50, 70..100) => physical (20..100, 140..200).
            // Check bottom-right interior at (90, 190) — previously shrank to (20..60, 140..170)!
            let pass_br = at(90, 190);
            assert!(
                pass_br[0] > 0.85 && pass_br[1] > 0.85 && pass_br[2] > 0.85 && pass_br[3] > 0.95,
                "{label}: expected white in passthrough child bottom-right at (90,190), got {pass_br:?}"
            );
        };

        // 1) Fast direct-blit retained compositor path at 2x Retina.
        runtime.set_force_cherenkov_retained_for_test(false);
        let direct_before = runtime.retained_direct_blit_count_for_test();
        runtime
            .render_retained_layers(
                &target_2x,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                2.0,
            )
            .expect("render 2x direct-blit");
        assert_eq!(
            runtime.retained_direct_blit_count_for_test(),
            direct_before + 1,
            "expected 2x retained render to use direct-blit fast path"
        );
        let direct_pixels = readback_rgba16f(runtime.device(), runtime.queue(), &target_2x);
        verify_2x_pixels(&direct_pixels, "direct_2x");

        // 2) Full Cherenkov Surface<Gpu> compositor fallback path at 2x Retina.
        runtime.set_force_cherenkov_retained_for_test(true);
        runtime
            .render_retained_layers(
                &target_2x,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                2.0,
            )
            .expect("render 2x cherenkov fallback");
        let cherenkov_pixels = readback_rgba16f(runtime.device(), runtime.queue(), &target_2x);
        verify_2x_pixels(&cherenkov_pixels, "cherenkov_2x");

        runtime.set_force_cherenkov_retained_for_test(false);
        runtime.clear_retained_layers();
        runtime.destroy_canvas_2d(canvas_id);
    }

    #[test]
    fn retained_backdrop_samples_prior_layers_only_inside_the_clip() {
        use super::{RetainedLayerCommit, RetainedLayerOp, RetainedLayerProps};
        let runtime = RenderRuntime::new().expect("GPU");
        let mut mutations = Vec::new();
        for (id, bounds, color) in [
            (
                1,
                Rect::new(0., 0., 64., 32.),
                Rgba8 {
                    red: 255,
                    green: 0,
                    blue: 0,
                    alpha: 255,
                },
            ),
            (
                2,
                Rect::new(32., 0., 64., 32.),
                Rgba8 {
                    red: 0,
                    green: 0,
                    blue: 255,
                    alpha: 255,
                },
            ),
            (
                4,
                Rect::new(30., 16., 34., 20.),
                Rgba8 {
                    red: 0,
                    green: 255,
                    blue: 0,
                    alpha: 255,
                },
            ),
        ] {
            mutations.extend(make_solid_picture_ops(
                id,
                None,
                RetainedLayerProps {
                    bounds,
                    ..Default::default()
                },
                [64, 32],
                color,
            ));
        }
        mutations.push(RetainedLayerOp::Create {
            layer_id: 3,
            parent_id: None,
            properties: RetainedLayerProps {
                bounds: Rect::new(32., 8., 52., 24.),
                backdrop_blur_sigma: Some(4.0),
                ..Default::default()
            },
        });
        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 64,
                viewport_height: 32,
                scale: 1.0,
                root_layers: vec![1, 2, 3, 4],
                mutations,
            })
            .expect("scene");
        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(64).unwrap(),
                height: NonZeroU32::new(32).unwrap(),
            },
            None,
        );
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let pixel = |x: usize, y: usize| &pixels[(64 * y + x) * 4..(64 * y + x + 1) * 4];
        let edge = pixel(32, 12);
        assert!(
            edge[0] > 80 && edge[2] > 100 && edge[1] == 0,
            "background mix: {edge:?}"
        );
        assert_eq!(pixel(31, 12), [255, 0, 0, 255]);
        assert_eq!(pixel(32, 7), [0, 0, 255, 255]);
        assert_eq!(pixel(32, 16), [0, 255, 0, 255]);
        assert_eq!(runtime.retained_direct_blit_count_for_test(), 1);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn retained_layers_rounded_clip_uses_direct_blit_and_clips_corners() {
        use std::sync::Arc;

        use super::{
            RetainedLayerCommit, RetainedLayerContent, RetainedLayerOp, RetainedLayerProps,
        };

        let Ok(runtime) = RenderRuntime::new() else {
            return;
        };

        let mut root_scene = CherenkovScene::new(PageExtent::new(100.0, 100.0).expect("extent"));
        root_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 100.0, 100.0),
            Rgba8 {
                red: 0,
                green: 0,
                blue: 255,
                alpha: 255,
            },
        );
        let root_submission = Arc::new(root_scene.finish_submission());

        let mut card_scene = CherenkovScene::new(PageExtent::new(60.0, 60.0).expect("extent"));
        card_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 60.0, 60.0),
            Rgba8 {
                red: 255,
                green: 0,
                blue: 0,
                alpha: 255,
            },
        );
        let card_submission = Arc::new(card_scene.finish_submission());

        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 100,
                viewport_height: 100,
                scale: 2.0,
                root_layers: vec![1],
                mutations: vec![
                    RetainedLayerOp::Create {
                        layer_id: 1,
                        parent_id: None,
                        properties: RetainedLayerProps {
                            bounds: Rect::new(0.0, 0.0, 100.0, 100.0),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 1,
                        content: RetainedLayerContent::Picture {
                            submission: root_submission,
                            content_size: [100, 100],
                        },
                    },
                    RetainedLayerOp::Create {
                        layer_id: 2,
                        parent_id: Some(1),
                        properties: RetainedLayerProps {
                            bounds: Rect::new(20.0, 20.0, 80.0, 80.0),
                            rounded_clip: Some((
                                Rect::new(0.0, 0.0, 60.0, 60.0),
                                kurbo::RoundedRectRadii::from_single_radius(20.0),
                            )),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 2,
                        content: RetainedLayerContent::Picture {
                            submission: card_submission,
                            content_size: [60, 60],
                        },
                    },
                ],
            })
            .expect("apply rounded_clip retained commit");

        let target = PageTexture::new_with_format(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(200).expect("nonzero"),
                height: NonZeroU32::new(200).expect("nonzero"),
            },
            Some("rounded_clip_test_2x"),
            wgpu::TextureFormat::Rgba16Float,
        );

        let verify = |pixels: &[[f32; 4]], label: &str| {
            let at = |x: usize, y: usize| pixels[y * 200 + x];
            // Center of card at logical (50, 50) -> physical (100, 100): must be red.
            let center = at(100, 100);
            assert!(
                center[0] > 0.7 && center[2] < 0.1,
                "{label}: expected red at center (100,100), got {center:?}"
            );
            // Card physical rect is [40..160, 40..160] with radius 40px.
            // Each corner pixel 2px inside the rect is outside the rounded corner arc -> blue!
            for (x, y) in [(42, 42), (157, 42), (42, 157), (157, 157)] {
                let corner = at(x, y);
                assert!(
                    corner[2] > 0.7 && corner[0] < 0.1,
                    "{label}: expected clipped blue corner at ({x},{y}), got {corner:?}"
                );
            }
        };

        runtime.set_force_cherenkov_retained_for_test(false);
        let direct_before = runtime.retained_direct_blit_count_for_test();
        runtime
            .render_retained_layers(
                &target,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                2.0,
            )
            .expect("render rounded_clip direct");
        assert_eq!(
            runtime.retained_direct_blit_count_for_test(),
            direct_before + 1,
            "rounded_clip layer must use direct-blit fast path"
        );
        let direct_pixels = readback_rgba16f(runtime.device(), runtime.queue(), &target);
        verify(&direct_pixels, "direct_rounded_clip");

        runtime.set_force_cherenkov_retained_for_test(true);
        runtime
            .render_retained_layers(
                &target,
                PixelFormat::Rgba16F,
                ColorSpace::LinearDisplayP3,
                2.0,
            )
            .expect("render rounded_clip cherenkov");
        let cherenkov_pixels = readback_rgba16f(runtime.device(), runtime.queue(), &target);
        verify(&cherenkov_pixels, "cherenkov_rounded_clip");

        runtime.set_force_cherenkov_retained_for_test(false);
        runtime.clear_retained_layers();
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn retained_layers_nested_rounded_clip_group_opacity_and_blur_use_direct_blit() {
        use std::sync::Arc;

        use super::{
            RetainedLayerCommit, RetainedLayerContent, RetainedLayerOp, RetainedLayerProps,
        };

        let Ok(runtime) = RenderRuntime::new() else {
            return;
        };

        let solid_submission = |w: f64, h: f64, color: Rgba8| {
            let mut s = CherenkovScene::new(PageExtent::new(w, h).expect("extent"));
            s.fill_rect_with_color(Rect::new(0.0, 0.0, w, h), color);
            Arc::new(s.finish_submission())
        };
        let black = Rgba8 {
            red: 0,
            green: 0,
            blue: 0,
            alpha: 255,
        };
        let red = Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        };
        let green = Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        };
        let white = Rgba8 {
            red: 255,
            green: 255,
            blue: 255,
            alpha: 255,
        };

        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 200,
                viewport_height: 120,
                scale: 1.0,
                root_layers: vec![1],
                mutations: vec![
                    // Root: black background
                    RetainedLayerOp::Create {
                        layer_id: 1,
                        parent_id: None,
                        properties: RetainedLayerProps {
                            bounds: Rect::new(0.0, 0.0, 200.0, 120.0),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 1,
                        content: RetainedLayerContent::Picture {
                            submission: solid_submission(200.0, 120.0, black),
                            content_size: [200, 120],
                        },
                    },
                    // 1) Nested rounded clip (outer 20px radius, inner overlapping 15px radius)
                    RetainedLayerOp::Create {
                        layer_id: 2,
                        parent_id: Some(1),
                        properties: RetainedLayerProps {
                            bounds: Rect::new(10.0, 10.0, 70.0, 70.0),
                            rounded_clip: Some((
                                Rect::new(0.0, 0.0, 60.0, 60.0),
                                kurbo::RoundedRectRadii::from_single_radius(20.0),
                            )),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::Create {
                        layer_id: 3,
                        parent_id: Some(2),
                        properties: RetainedLayerProps {
                            bounds: Rect::new(0.0, 0.0, 50.0, 50.0),
                            rounded_clip: Some((
                                Rect::new(0.0, 0.0, 50.0, 50.0),
                                kurbo::RoundedRectRadii::from_single_radius(15.0),
                            )),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 3,
                        content: RetainedLayerContent::Picture {
                            submission: solid_submission(50.0, 50.0, red),
                            content_size: [50, 50],
                        },
                    },
                    // 2) Group opacity (0.5) with 2 overlapping opaque children:
                    // overlap must stay 0.5 intensity (NOT 0.75 from flat unisolated alpha!)
                    RetainedLayerOp::Create {
                        layer_id: 4,
                        parent_id: Some(1),
                        properties: RetainedLayerProps {
                            bounds: Rect::new(80.0, 10.0, 130.0, 60.0),
                            opacity: 0.5,
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::Create {
                        layer_id: 5,
                        parent_id: Some(4),
                        properties: RetainedLayerProps {
                            bounds: Rect::new(0.0, 0.0, 40.0, 40.0),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 5,
                        content: RetainedLayerContent::Picture {
                            submission: solid_submission(40.0, 40.0, red),
                            content_size: [40, 40],
                        },
                    },
                    RetainedLayerOp::Create {
                        layer_id: 6,
                        parent_id: Some(4),
                        properties: RetainedLayerProps {
                            bounds: Rect::new(10.0, 10.0, 50.0, 50.0),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 6,
                        content: RetainedLayerContent::Picture {
                            submission: solid_submission(40.0, 40.0, green),
                            content_size: [40, 40],
                        },
                    },
                    // 3) Gaussian blur (large sigma=12.0 exercising downsampled separable blur)
                    RetainedLayerOp::Create {
                        layer_id: 7,
                        parent_id: Some(1),
                        properties: RetainedLayerProps {
                            bounds: Rect::new(150.0, 30.0, 180.0, 60.0),
                            blur_sigma: Some(12.0),
                            ..RetainedLayerProps::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 7,
                        content: RetainedLayerContent::Picture {
                            submission: solid_submission(30.0, 30.0, white),
                            content_size: [30, 30],
                        },
                    },
                ],
            })
            .expect("apply combined direct-blit commit");

        let target = PageTexture::new_with_format(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(200).expect("nonzero"),
                height: NonZeroU32::new(120).expect("nonzero"),
            },
            Some("combined_direct_blit_test"),
            wgpu::TextureFormat::Rgba8Unorm,
        );

        runtime.set_force_cherenkov_retained_for_test(false);
        let direct_before = runtime.retained_direct_blit_count_for_test();
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render combined direct");
        assert_eq!(
            runtime.retained_direct_blit_count_for_test(),
            direct_before + 1,
            "nested rounded_clip + group_opacity + blur_sigma must stay on direct-blit fast path"
        );

        let bytes = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| {
            let i = (y * 200 + x) * 4;
            [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
        };

        // 1) Nested rounded clip: center (35,35) is red; top-left corner (12,12) clipped by outer r=20 -> black;
        // bottom-right corner of inner (58,58) clipped by inner r=15 -> black.
        assert!(
            px(35, 35)[0] > 240,
            "nested clip center must be red: {:?}",
            px(35, 35)
        );
        assert!(
            px(12, 12)[0] < 10,
            "outer rounded corner must be clipped: {:?}",
            px(12, 12)
        );
        assert!(
            px(58, 58)[0] < 10,
            "inner rounded corner must be clipped: {:?}",
            px(58, 58)
        );

        // 2) Group opacity: overlap at (105,35) is opaque green over red inside 0.5 group -> ~[0, 128, 0]
        // (If unisolated, red would bleed through as ~64!).
        let grp = px(105, 35);
        assert!(
            grp[0] < 5 && (115..=140).contains(&grp[1]),
            "group opacity overlap must isolate green over red without red bleed: {grp:?}"
        );

        // 3) Gaussian blur: center (165,45) is bright white/gray and halo outside box at (146,45) is > 10.
        assert!(
            px(165, 45)[0] > 80,
            "blur center must be bright: {:?}",
            px(165, 45)
        );
        assert!(
            px(146, 45)[0] > 10,
            "blur halo must spread outside box: {:?}",
            px(146, 45)
        );

        runtime.clear_retained_layers();
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn retained_layers_async_scroll_shifts_without_rerasterize() {
        use super::{RetainedLayerCommit, RetainedLayerOp, RetainedLayerProps};

        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(128).expect("nonzero"),
                height: NonZeroU32::new(128).expect("nonzero"),
            },
            Some("retained_async_scroll_test"),
        );

        // Root scrolled layer 1 carries two green child bands at local
        // y 0..50 and 200..250; a +100 staged scroll delta must move the
        // whole subtree up by 100 without re-rasterizing any content.
        let green = Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        };
        let mut mutations = vec![RetainedLayerOp::Create {
            layer_id: 1,
            parent_id: None,
            properties: RetainedLayerProps {
                bounds: Rect::new(0.0, 0.0, 128.0, 256.0),
                scroll_offset: [0.0, 0.0],
                ..RetainedLayerProps::default()
            },
        }];
        mutations.extend(make_solid_picture_ops(
            2,
            Some(1),
            RetainedLayerProps {
                bounds: Rect::new(0.0, 0.0, 128.0, 50.0),
                ..RetainedLayerProps::default()
            },
            [128, 50],
            green,
        ));
        mutations.extend(make_solid_picture_ops(
            3,
            Some(1),
            RetainedLayerProps {
                bounds: Rect::new(0.0, 200.0, 128.0, 250.0),
                ..RetainedLayerProps::default()
            },
            [128, 50],
            green,
        ));

        runtime
            .apply_retained_layer_commit(&RetainedLayerCommit {
                viewport_width: 128,
                viewport_height: 128,
                scale: 1.0,
                root_layers: vec![1],
                mutations,
            })
            .expect("apply initial commit");
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render baseline");
        let rasters = runtime.retained_layer_rasterize_count_for_test();

        let px_at = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 128 + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        let px0 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(px_at(&px0, 64, 10), [0, 255, 0, 255], "first band visible");
        assert_ne!(
            px_at(&px0, 64, 120),
            [0, 255, 0, 255],
            "second band below fold"
        );

        runtime
            .set_retained_scroll(Some((1, [0.0, 100.0])))
            .expect("stage async scroll delta");
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render shifted");
        assert_eq!(
            runtime.retained_layer_rasterize_count_for_test(),
            rasters,
            "async scroll shift must not re-rasterize layer content"
        );
        let px1 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_ne!(
            px_at(&px1, 64, 10),
            [0, 255, 0, 255],
            "first band must scroll out after +100"
        );
        assert_eq!(
            px_at(&px1, 64, 120),
            [0, 255, 0, 255],
            "second band must scroll into view after +100"
        );

        // Clearing the grant restores the committed position exactly.
        runtime
            .set_retained_scroll(None)
            .expect("clear async scroll grant");
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render restored");
        let px2 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(px_at(&px2, 64, 10), [0, 255, 0, 255]);
        assert_ne!(px_at(&px2, 64, 120), [0, 255, 0, 255]);

        runtime.clear_retained_layers();
    }
}
