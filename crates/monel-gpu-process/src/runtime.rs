//! GPUProcess-scoped Cherenkov device, render thread, and native render-target
//! ownership.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    num::{NonZeroU32, NonZeroUsize},
    sync::{Arc, Mutex, mpsc},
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
use kurbo::{Affine, Rect, Shape as _};
use lru::LruCache;
use num_traits::ToPrimitive;
use thiserror::Error;
use wgpu::util::DeviceExt;

#[cfg(target_os = "macos")]
use objc2::{rc::Retained, runtime::ProtocolObject};
#[cfg(target_os = "macos")]
use objc2_metal::MTLSharedEvent;

use crate::{
    renderer::{PageTexture, RenderSize},
    scene::{
        ColorSpace, ExternalImage, FilterImageSource, FilteredImage, ImageFilterNode,
        ImageFilterOperation, NativeImageDescriptor, PixelFormat, PositionedGlyph, Rgba8,
        SceneBlend, SceneOp, SceneProgram, SceneShape, SceneSubmission, VariationSetting,
    },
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
    ] {
        if adapter_features.contains(optional) {
            required_features |= optional;
        }
    }
    required_features |= shaderloom::required_features(adapter_features);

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

enum RenderCommand {
    RegisterFont {
        font_id: u64,
        data: Vec<u8>,
        face_index: u32,
        reply: mpsc::Sender<Result<(), RenderRuntimeError>>,
    },
    UnregisterFont {
        font_id: u64,
        reply: mpsc::Sender<()>,
    },
    RegisterCachedImage {
        image_id: u64,
        width: u32,
        height: u32,
        rgba_bytes: Vec<u8>,
        color_space: ImageColorSpace,
        premultiplied: bool,
        reply: mpsc::Sender<Result<bool, RenderRuntimeError>>,
    },
    UnregisterCachedImage {
        image_id: u64,
        reply: mpsc::Sender<()>,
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
        reply: mpsc::Sender<Result<(), RenderRuntimeError>>,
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
    Shutdown,
}

/// Thread-safe handle to a real native wgpu device and Cherenkov renderer
/// pinned to a dedicated `monel-gpu-render` thread.
pub struct RenderRuntime {
    shared: SharedDevice,
    sender: Mutex<Option<mpsc::Sender<RenderCommand>>>,
    worker_thread: Mutex<Option<JoinHandle<()>>>,
    cached_image_ids: Arc<Mutex<HashSet<u64>>>,
    #[cfg(target_os = "macos")]
    metal_frame_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    #[cfg(target_os = "macos")]
    next_metal_frame_value: u64,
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
        let (tx, rx) = mpsc::channel::<RenderCommand>();
        let (init_tx, init_rx) = mpsc::channel::<Result<(), RenderRuntimeError>>();
        let cached_image_ids = Arc::new(Mutex::new(HashSet::new()));
        let worker_cached_image_ids = Arc::clone(&cached_image_ids);
        let worker_shared = shared.clone();
        let thread = std::thread::Builder::new()
            .name("monel-gpu-render".to_owned())
            .spawn(move || {
                let mut worker = match RenderWorker::new(worker_shared, worker_cached_image_ids) {
                    Ok(worker) => {
                        let _ = init_tx.send(Ok(()));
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

        init_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)??;

        #[cfg(target_os = "macos")]
        let metal_frame_event = create_metal_frame_event(&shared.device);

        Ok(Self {
            shared,
            sender: Mutex::new(Some(tx)),
            worker_thread: Mutex::new(Some(thread)),
            cached_image_ids,
            #[cfg(target_os = "macos")]
            metal_frame_event,
            #[cfg(target_os = "macos")]
            next_metal_frame_value: 0,
            #[cfg(test)]
            _test_gpu_permit: test_gpu_permit,
        })
    }

    fn send_command(&self, command: RenderCommand) -> Result<(), RenderRuntimeError> {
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

    /// Registers a font face with Cherenkov for direct Phase B glyph runs.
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
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::RegisterFont {
            font_id,
            data: data.to_vec(),
            face_index,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Unregisters a previously registered font face.
    pub fn unregister_font(&self, font_id: u64) {
        let (reply_tx, reply_rx) = mpsc::channel();
        if self
            .send_command(RenderCommand::UnregisterFont {
                font_id,
                reply: reply_tx,
            })
            .is_ok()
        {
            let _ = reply_rx.recv();
        }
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
        if width == 0 || height == 0 {
            return Ok(false);
        }
        if self.has_cached_image(image_id) {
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
        let (rgba_bytes, effective_premultiplied) = match format {
            PixelFormat::Rgba8 => (bytes.to_vec(), premultiplied),
            PixelFormat::Rgba8Unpremultiplied => (bytes.to_vec(), false),
            PixelFormat::Bgra8 => {
                let mut out = Vec::with_capacity(expected_len);
                for px in bytes.as_chunks::<4>().0 {
                    out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
                (out, premultiplied)
            }
            PixelFormat::Bgrx8 => {
                let mut out = Vec::with_capacity(expected_len);
                for px in bytes.as_chunks::<4>().0 {
                    out.extend_from_slice(&[px[2], px[1], px[0], 255]);
                }
                (out, true)
            }
            PixelFormat::Rgb10 | PixelFormat::Rgb10A8 | PixelFormat::Rgba16F => return Ok(false),
        };
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::RegisterCachedImage {
            image_id,
            width,
            height,
            rgba_bytes,
            color_space: image_color_space,
            premultiplied: effective_premultiplied,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Removes `image_id` from Cherenkov's persistent GPU image cache.
    pub fn unregister_cached_image(&self, image_id: u64) {
        let (reply_tx, reply_rx) = mpsc::channel();
        if self
            .send_command(RenderCommand::UnregisterCachedImage {
                image_id,
                reply: reply_tx,
            })
            .is_ok()
        {
            let _ = reply_rx.recv();
        }
    }

    /// Signals all prior wgpu writes through a shareable Metal event and
    /// transfers one retained event-port capability to the caller.
    ///
    /// # Panics
    ///
    /// Panics if the frame sequence overflows, Metal cannot allocate a command
    /// buffer, or the event handle does not expose a valid Mach send right.
    #[cfg(target_os = "macos")]
    pub fn signal_metal_frame_completion(&mut self) -> MetalFrameCompletion {
        use mach2::{
            kern_return::KERN_SUCCESS, mach_port::mach_port_mod_refs, port::MACH_PORT_RIGHT_SEND,
            traps::mach_task_self,
        };
        use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};
        use wgpu_hal::api::Metal;

        self.next_metal_frame_value = self
            .next_metal_frame_value
            .checked_add(1)
            .expect("Monel exhausted the Metal frame-event sequence");
        let value = self.next_metal_frame_value;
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
        &mut self,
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
        &mut self,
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
        &mut self,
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
            false,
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
        &mut self,
        submission: &SceneSubmission,
        target: &PageTexture,
        target_format: PixelFormat,
        output_space: ColorSpace,
        headroom: f32,
        preserve_contents: bool,
        wait_for_completion: bool,
    ) -> Result<(), RenderRuntimeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_command(RenderCommand::Render {
            submission: submission.clone(),
            target_texture: target.texture().clone(),
            target_size: target.size(),
            target_format,
            output_space,
            headroom,
            preserve_contents,
            wait_for_completion,
            reply: reply_tx,
        })?;
        reply_rx
            .recv()
            .map_err(|_| RenderRuntimeError::RenderThreadStopped)?
    }

    /// Converts a native texture to a luminance alpha mask without a CPU
    /// readback.
    ///
    /// # Errors
    ///
    /// Returns the exact device completion failure.
    pub fn convert_to_luminance_mask(
        &mut self,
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
    #[cfg(target_os = "macos")]
    #[must_use]
    pub unsafe fn import_iosurface(
        &self,
        surface: *mut objc2_io_surface::IOSurfaceRef,
        width: NonZeroU32,
        height: NonZeroU32,
        format: PixelFormat,
    ) -> PageTexture {
        unsafe { import_iosurface(&self.shared.device, surface, width, height, format) }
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

const PRIMARY_SURFACE_CACHE_CAPACITY: usize = 16;
const SCRATCH_SURFACE_CACHE_CAPACITY: usize = 8;
const CACHED_IMAGE_MAX_ENTRIES: usize = 512;
const CACHED_IMAGE_MAX_BYTES: usize = 128 * 1024 * 1024;
const CACHED_IMAGE_MAX_SINGLE_BYTES: usize = 16 * 1024 * 1024;

struct CachedImageEntry {
    image: Image<CherenkovRgba8>,
    bytes: usize,
}

struct CachedImageCache {
    entries: HashMap<u64, CachedImageEntry>,
    order: VecDeque<u64>,
    total_bytes: usize,
    shared_ids: Arc<Mutex<HashSet<u64>>>,
}

impl CachedImageCache {
    fn new(shared_ids: Arc<Mutex<HashSet<u64>>>) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            shared_ids,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
        if let Ok(mut guard) = self.shared_ids.lock() {
            guard.clear();
        }
    }

    fn get_id(&self, image_id: u64) -> Option<ImageId> {
        self.entries.get(&image_id).map(|entry| entry.image.id())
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

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        engine: &Engine<Gpu>,
        image_id: u64,
        width: u32,
        height: u32,
        rgba_bytes: Vec<u8>,
        color_space: ImageColorSpace,
        premultiplied: bool,
    ) -> Result<bool, RenderRuntimeError> {
        if self.entries.contains_key(&image_id) {
            self.touch(image_id);
            return Ok(true);
        }
        let limits = engine.image_limits();
        if width == 0
            || height == 0
            || width > limits.max_dimension
            || height > limits.max_dimension
        {
            return Ok(false);
        }
        let byte_len = rgba_bytes.len();
        if byte_len > CACHED_IMAGE_MAX_SINGLE_BYTES {
            return Ok(false);
        }
        let mut data = ImageData::<CherenkovRgba8>::new(width, height, rgba_bytes)?;
        data.color_space = color_space;
        data.premultiplied = premultiplied;
        let Ok(image) = engine.image(data) else {
            return Ok(false);
        };
        while self.entries.len() >= CACHED_IMAGE_MAX_ENTRIES
            || (self.total_bytes + byte_len > CACHED_IMAGE_MAX_BYTES && !self.order.is_empty())
        {
            if let Some(evicted_id) = self.order.pop_front()
                && let Some(evicted) = self.entries.remove(&evicted_id)
            {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
                if let Ok(mut guard) = self.shared_ids.lock() {
                    guard.remove(&evicted_id);
                }
            } else {
                break;
            }
        }
        self.entries.insert(
            image_id,
            CachedImageEntry {
                image,
                bytes: byte_len,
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

type SurfaceCacheKey = (BlendSpace, (u32, u32));

struct SurfaceCache {
    entries: HashMap<SurfaceCacheKey, CachedSurface>,
    order: std::collections::VecDeque<SurfaceCacheKey>,
    capacity: usize,
}

impl SurfaceCache {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: std::collections::VecDeque::new(),
            capacity,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn acquire(
        &mut self,
        engine: &Engine<Gpu>,
        size: (u32, u32),
        storage_space: BlendSpace,
    ) -> Result<&mut CachedSurface, RenderRuntimeError> {
        let key = (storage_space, size);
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
        let (wake_tx, wake_rx) = mpsc::channel();
        let surface = engine.surface(target, move || {
            let _ = wake_tx.send(());
        })?;
        surface.storage_space(storage_space);
        surface.clear_color(WorkingColor::TRANSPARENT);
        self.entries.insert(
            key,
            CachedSurface {
                surface,
                textures,
                wake_rx,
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
    wake_rx: mpsc::Receiver<()>,
    current: Option<wgpu::Texture>,
    live_root_children: Vec<Layer>,
    live_layers: Vec<Layer>,
    live_producers: Vec<GpuProducer<Gpu>>,
}

struct RenderWorker {
    shared: SharedDevice,
    engine: Engine<Gpu>,
    presenter: Presenter,
    fonts: HashMap<u64, Font>,
    cached_images: CachedImageCache,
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
}

struct PresentationPipelines {
    rgba: TextureConverter,
    bgra: TextureConverter,
    bgrx: TextureConverter,
}

impl RenderWorker {
    fn new(
        shared: SharedDevice,
        cached_image_ids: Arc<Mutex<HashSet<u64>>>,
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
        let presenters = PresentationPipelines {
            rgba: TextureConverter::new(
                device,
                "Monel RGBA presenter",
                wgpu::TextureFormat::Rgba8Unorm,
                include_str!("shaders/present_rgba_iosurface.wgsl"),
            ),
            bgra: TextureConverter::new(
                device,
                "Monel BGRA presenter",
                wgpu::TextureFormat::Bgra8Unorm,
                include_str!("shaders/present_iosurface.wgsl"),
            ),
            bgrx: TextureConverter::new(
                device,
                "Monel opaque BGRX presenter",
                wgpu::TextureFormat::Bgra8Unorm,
                include_str!("shaders/present_opaque_iosurface.wgsl"),
            ),
        };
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
            cached_images: CachedImageCache::new(cached_image_ids),
            blur_filters: HashMap::new(),
            primary_surfaces: SurfaceCache::new(PRIMARY_SURFACE_CACHE_CAPACITY),
            scratch_surfaces: SurfaceCache::new(SCRATCH_SURFACE_CACHE_CAPACITY),
            external_sampler,
            plus_darker,
            luminance_mask,
            presenters,
        })
    }

    fn run(&mut self, rx: &mpsc::Receiver<RenderCommand>) {
        while let Ok(command) = rx.recv() {
            match command {
                RenderCommand::RegisterFont {
                    font_id,
                    data,
                    face_index,
                    reply,
                } => {
                    let result = self
                        .engine
                        .font(FontSource::bytes(data).with_index(face_index))
                        .map(|font| {
                            self.fonts.insert(font_id, font);
                        })
                        .map_err(RenderRuntimeError::from);
                    let _ = reply.send(result);
                }
                RenderCommand::UnregisterFont { font_id, reply } => {
                    self.fonts.remove(&font_id);
                    let _ = reply.send(());
                }
                RenderCommand::RegisterCachedImage {
                    image_id,
                    width,
                    height,
                    rgba_bytes,
                    color_space,
                    premultiplied,
                    reply,
                } => {
                    let result = self.cached_images.insert(
                        &self.engine,
                        image_id,
                        width,
                        height,
                        rgba_bytes,
                        color_space,
                        premultiplied,
                    );
                    let _ = reply.send(result);
                }
                RenderCommand::UnregisterCachedImage { image_id, reply } => {
                    self.cached_images.remove(image_id);
                    let _ = reply.send(());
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
                    reply,
                } => {
                    let result = self.render_submission(
                        &submission,
                        &target_texture,
                        target_size,
                        target_format,
                        output_space,
                        headroom,
                        preserve_contents,
                        wait_for_completion,
                    );
                    let _ = reply.send(result);
                }
                RenderCommand::WaitForIdle { reply } => {
                    let result = self
                        .shared
                        .device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .map(|_| ())
                        .map_err(RenderRuntimeError::from);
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
                RenderCommand::Shutdown => break,
            }
        }
    }

    fn shutdown(mut self) {
        self.primary_surfaces.clear();
        self.scratch_surfaces.clear();
        self.fonts.clear();
        self.cached_images.clear();
        self.blur_filters.clear();
        self.engine.shutdown_and_join();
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

    #[allow(clippy::too_many_arguments)]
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

        let filtered_textures = self.evaluate_filtered_images(&submission.filtered_images)?;

        let overwrite = analyze_program_overwrite(&submission.program.ops, target_size);
        let effective_preserve =
            preserve_contents && matches!(overwrite, ProgramOverwrite::Partial);
        let backdrop = if effective_preserve {
            let snapshot = self.snapshot_texture(target, target_size, target.format());
            let source_kind = source_kind_for_preserved(target_format, output_space);
            Some(BackdropSource {
                texture: snapshot,
                source_kind,
            })
        } else {
            None
        };

        let stripped_program;
        let program_to_render =
            if backdrop.is_none() && matches!(overwrite, ProgramOverwrite::LeadingFullClear) {
                stripped_program = SceneProgram {
                    ops: strip_leading_full_clear(&submission.program.ops, target_size),
                };
                &stripped_program
            } else {
                &submission.program
            };

        let rendered = self.render_program_to_surface(
            program_to_render,
            target_size,
            storage_space,
            backdrop,
            &filtered_textures,
            false,
        )?;

        self.present_to_target(
            &rendered,
            storage_space,
            target,
            target_size,
            target_format,
            output_space,
            headroom,
        );
        if wait_for_completion {
            self.shared
                .device
                .poll(wgpu::PollType::wait_indefinitely())?;
        } else {
            self.shared.device.poll(wgpu::PollType::Poll)?;
        }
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

    fn render_program_to_surface(
        &mut self,
        program: &SceneProgram,
        size: RenderSize,
        storage_space: BlendSpace,
        backdrop: Option<BackdropSource>,
        filtered_textures: &[wgpu::Texture],
        use_scratch_surface: bool,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        self.render_ops_with_multipass(
            &program.ops,
            size,
            storage_space,
            backdrop,
            filtered_textures,
            use_scratch_surface,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn render_ops_with_multipass(
        &mut self,
        ops: &[SceneOp],
        size: RenderSize,
        storage_space: BlendSpace,
        backdrop: Option<BackdropSource>,
        filtered_textures: &[wgpu::Texture],
        use_scratch_surface: bool,
    ) -> Result<wgpu::Texture, RenderRuntimeError> {
        if !program_needs_multipass(ops, &[], Affine::IDENTITY) {
            return self.render_ops_single_pass(
                ops,
                size,
                storage_space,
                backdrop,
                filtered_textures,
                use_scratch_surface,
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

        while cached.wake_rx.try_recv().is_ok() {}
        let mut next = self.engine.render(FrameTime::now())?;
        while self.engine.stats().filters_pending > 0 {
            if matches!(next, cherenkov::Next::Idle) {
                let _ = cached
                    .wake_rx
                    .recv_timeout(std::time::Duration::from_secs(30));
            }
            while cached.wake_rx.try_recv().is_ok() {}
            next = self.engine.render(FrameTime::now())?;
        }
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

    #[allow(clippy::too_many_lines)]
    fn render_ops_single_pass(
        &mut self,
        ops: &[SceneOp],
        size: RenderSize,
        storage_space: BlendSpace,
        backdrop: Option<BackdropSource>,
        filtered_textures: &[wgpu::Texture],
        use_scratch_surface: bool,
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
        validate_fonts(ops, &self.fonts)?;
        validate_cached_images(ops, &mut self.cached_images)?;

        let dims = (size.width.get(), size.height.get());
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
            filtered_textures,
            size: dims,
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
            } else if is_pure_vector_slice(ops) && new_root_children.is_empty() {
                let picture = record_vector_ops(ops, ctx.fonts, ctx.cached_images, ctx.blur_map);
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

        while cached.wake_rx.try_recv().is_ok() {}
        let mut next = self.engine.render(FrameTime::now())?;
        while self.engine.stats().filters_pending > 0 {
            if matches!(next, cherenkov::Next::Idle) {
                let _ = cached
                    .wake_rx
                    .recv_timeout(std::time::Duration::from_secs(30));
            }
            while cached.wake_rx.try_recv().is_ok() {}
            next = self.engine.render(FrameTime::now())?;
        }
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
        if target
            .usage()
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            self.presenter.texture_in(
                &self.shared.device,
                &self.shared.queue,
                (&src_view, storage_space),
                TextureOutput {
                    texture: target,
                    color: output_color,
                    alpha: output_alpha,
                    headroom: safe_headroom,
                },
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
        self.presenter.texture_in(
            &self.shared.device,
            &self.shared.queue,
            (&src_view, storage_space),
            TextureOutput {
                texture: &staging,
                color: output_color,
                alpha: output_alpha,
                headroom: safe_headroom,
            },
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
                PixelFormat::Bgrx8 => &self.presenters.bgrx,
                PixelFormat::Bgra8 => &self.presenters.bgra,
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
            PixelFormat::Bgrx8 => &self.presenters.bgrx,
            PixelFormat::Bgra8 => &self.presenters.bgra,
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
        SceneOp::Shadow { .. } | SceneOp::Clear { .. } | SceneOp::ClearStroke { .. } => false,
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

fn validate_fonts(ops: &[SceneOp], fonts: &HashMap<u64, Font>) -> Result<(), RenderRuntimeError> {
    for op in ops {
        match op {
            SceneOp::GlyphRun { font_id, .. } => {
                if !fonts.contains_key(font_id) {
                    return Err(RenderRuntimeError::InvalidFont(*font_id));
                }
            }
            SceneOp::Clip { children, .. }
            | SceneOp::Transform { children, .. }
            | SceneOp::Group { children, .. }
            | SceneOp::ImageMask { children, .. } => validate_fonts(children, fonts)?,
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
            SceneOp::CachedImage { image_id, .. } => {
                if cached_images.get_id(*image_id).is_none() {
                    return Err(RenderRuntimeError::InvalidCachedImage(*image_id));
                }
                cached_images.touch(*image_id);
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
enum ProgramOverwrite {
    Partial,
    LeadingFullClear,
    FullOpaqueFill,
}

fn axis_aligned_rect_covers(shape: &SceneShape, transform: Affine, target: Rect) -> bool {
    let SceneShape::Rect(rect) = shape else {
        return false;
    };
    let coeffs = transform.as_coeffs();
    if coeffs[1].abs() > 1e-6 || coeffs[2].abs() > 1e-6 {
        return false;
    }
    let normalized = rect.abs();
    let p0 = transform * kurbo::Point::new(normalized.x0, normalized.y0);
    let p1 = transform * kurbo::Point::new(normalized.x1, normalized.y1);
    let covered = Rect::new(
        p0.x.min(p1.x),
        p0.y.min(p1.y),
        p0.x.max(p1.x),
        p0.y.max(p1.y),
    );
    rect_contains_rect(covered, target)
}

fn paint_is_opaque(paint: &Paint) -> bool {
    match paint {
        Paint::Solid(color) => color.components[3] >= 1.0 - 1e-6,
        _ => false,
    }
}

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
            } else {
                ProgramOverwrite::Partial
            }
        }
        SceneOp::Transform {
            transform,
            children,
        } => analyze_ops_overwrite(children, active_transform * *transform, target),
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

fn is_pure_vector_op(op: &SceneOp) -> bool {
    match op {
        SceneOp::Shadow { .. } => true,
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

fn record_vector_ops(
    ops: &[SceneOp],
    fonts: &HashMap<u64, Font>,
    cached_images: &CachedImageCache,
    blur_map: &HashMap<u32, FilterId>,
) -> Picture {
    Picture::record(|r| {
        for op in ops {
            record_vector_op(r, op, false, fonts, cached_images, blur_map);
        }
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
        for op in ops {
            record_vector_op(r, op, in_curved_clip, fonts, cached_images, blur_map);
        }
    } else {
        r.transform(transform, |r| {
            for op in ops {
                record_vector_op(r, op, in_curved_clip, fonts, cached_images, blur_map);
            }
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
        SceneOp::Shadow { .. } | SceneOp::ImageMask { .. } => false,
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

/// Intersects axis-aligned rect clips and drops any rect clip that completely
/// encloses another clip shape.
fn simplify_clips(clips: &[SceneShape]) -> SimplifiedClips {
    let mut merged_rect: Option<Rect> = None;
    let mut non_rects: Vec<SceneShape> = Vec::new();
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
                let bbox = shape_bounding_box(other);
                if bbox.width() <= 0.0 || bbox.height() <= 0.0 {
                    return SimplifiedClips::Empty;
                }
                if !non_rects.contains(other) {
                    non_rects.push(other.clone());
                }
            }
        }
    }
    if let Some(mr) = merged_rect {
        let mut rect_is_redundant = false;
        for shape in &non_rects {
            let bbox = shape_bounding_box(shape);
            let inter = mr.intersect(bbox);
            if inter.width() <= 0.0 || inter.height() <= 0.0 {
                return SimplifiedClips::Empty;
            }
            if rect_contains_rect(mr, bbox) {
                rect_is_redundant = true;
            }
        }
        if !rect_is_redundant {
            let mut result = Vec::with_capacity(non_rects.len() + 1);
            result.push(SceneShape::Rect(mr));
            result.extend(non_rects);
            return SimplifiedClips::Shapes(result);
        }
    }
    SimplifiedClips::Shapes(non_rects)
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
fn record_vector_op(
    r: &mut StaticRecorder,
    op: &SceneOp,
    in_curved_clip: bool,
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
            let font = fonts
                .get(font_id)
                .expect("font_id was validated before recording");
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
            r.transform(*transform, |r| {
                for child in children {
                    record_vector_op(r, child, in_curved_clip, fonts, cached_images, blur_map);
                }
            });
        }
        SceneOp::Clip { shape, children } => {
            if in_curved_clip && matches!(shape, SceneShape::Path { .. }) {
                r.group(Group::new(), |r| {
                    for child in children {
                        record_vector_op(r, child, false, fonts, cached_images, blur_map);
                    }
                    r.group(Group::new().blend(BlendMode::DestIn), |r| {
                        record_shape_fill(r, shape, Paint::Solid(WorkingColor::WHITE));
                    });
                });
            } else {
                let next_curved = in_curved_clip || is_curved_analytic_clip(shape);
                record_shape_clip(r, shape, |r| {
                    for child in children {
                        record_vector_op(r, child, next_curved, fonts, cached_images, blur_map);
                    }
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
            r.group(group, |r| {
                for child in children {
                    record_vector_op(r, child, child_curved, fonts, cached_images, blur_map);
                }
            });
        }
        SceneOp::CachedImage {
            image_id,
            clip,
            image_to_device,
            extend_x,
            extend_y,
            sampling,
            alpha,
            blend: SceneBlend::Native(BlendMode::Normal),
        } => {
            let cherenkov_id = cached_images
                .get_id(*image_id)
                .expect("cached image_id was validated before recording");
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
        if is_pure_vector_op(&ops[index]) {
            let start = index;
            while index < ops.len() && is_pure_vector_op(&ops[index]) {
                index += 1;
            }
            let picture = if active_clips.is_empty() && active_transform == Affine::IDENTITY {
                record_vector_ops(
                    &ops[start..index],
                    ctx.fonts,
                    ctx.cached_images,
                    ctx.blur_map,
                )
            } else {
                let SimplifiedClips::Shapes(shapes) = simplify_clips(active_clips) else {
                    continue;
                };
                record_vector_ops_with_context(
                    &ops[start..index],
                    &shapes,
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
                let font = ctx
                    .fonts
                    .get(font_id)
                    .expect("font_id was validated before lowering");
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
                image_id,
                clip,
                image_to_device,
                extend_x,
                extend_y,
                sampling,
                alpha,
                blend: SceneBlend::Native(blend),
            } => {
                let cherenkov_id = ctx
                    .cached_images
                    .get_id(*image_id)
                    .expect("cached image_id was validated before lowering");
                let total_transform = active_transform * *image_to_device;
                let device_clip = clip.transformed(active_transform);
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
    _padding: [u32; 3],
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
        Self {
            bind_group_layout,
            pipeline,
        }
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
                    _padding: [0; 3],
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
                _padding: [0; 3],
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
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel Gaussian blur bind group"),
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
            label: Some("Monel Gaussian blur encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Monel Gaussian blur pass"),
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
        format: wgpu::TextureFormat::Rgba8Unorm,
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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

        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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

        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
            let mut runtime = RenderRuntime::new().expect("create Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");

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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");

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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");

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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");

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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");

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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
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
        let mut runtime = RenderRuntime::new().expect("create GPU runtime");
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
        let mut runtime = RenderRuntime::new().expect("create GPU runtime");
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

        let mut runtime = RenderRuntime::new().expect("create GPU runtime");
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
        let mut runtime = RenderRuntime::new().expect("create GPU runtime");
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
}
