//! Zero-copy GPU rendering surface bridging `monel-gpu-process` Cherenkov
//! scenes onto `WaterUI`'s [`GpuView`] (`GpuContent`).

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use cherenkov_gpu::interop::SharedDevice;
use monel_gpu_process::renderer::{PageTexture, RenderSize};
use monel_gpu_process::runtime::RenderRuntime;
use monel_gpu_process::scene::{ColorSpace, PixelFormat, SceneSubmission};
use tracing::{error, trace, warn};
use waterui::graphics::gpu::{Context, Frame, GpuContent, RedrawHandle};

const SCROLL_DAMPING_RATE: f32 = 22.0;
const SCROLL_SNAP_EPSILON_PX: f32 = 0.25;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BlitUniforms {
    scroll_uv: [f32; 2],
    viewport_px: [f32; 2],
}

#[derive(Debug)]
enum FontCommand {
    Register {
        font_id: u64,
        data: Arc<[u8]>,
        face_index: u32,
    },
    Unregister {
        font_id: u64,
    },
}

#[derive(Debug)]
enum ImageCommand {
    Register {
        image_id: u64,
        width: u32,
        height: u32,
        bytes: Vec<u8>,
        format: PixelFormat,
        color_space: ColorSpace,
        premultiplied: bool,
    },
    Unregister {
        image_id: u64,
    },
}

#[derive(Default)]
struct MailboxInner {
    submission: Option<SceneSubmission>,
    submission_generation: u64,
    fonts: VecDeque<FontCommand>,
    images: VecDeque<ImageCommand>,
    scroll_current: [f32; 2],
    scroll_target: [f32; 2],
    viewport_px: (u32, u32),
    redraw: Option<RedrawHandle>,
}

/// Thread-safe sink accepting committed [`SceneSubmission`]s, font/image
/// registrations, and smooth scroll targets for a [`MonelGpuSurface`].
///
/// Wave 2 IPC receivers and [`crate::LocalSceneBackend`] push frames into this
/// sink from any thread; `WaterUI` wakes the GPU render thread automatically.
#[derive(Clone)]
pub struct SceneReplaySink {
    inner: Arc<Mutex<MailboxInner>>,
}

impl std::fmt::Debug for SceneReplaySink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.inner.lock();
        match guard {
            Ok(inner) => f
                .debug_struct("SceneReplaySink")
                .field("generation", &inner.submission_generation)
                .field("viewport_px", &inner.viewport_px)
                .field("scroll_target", &inner.scroll_target)
                .finish(),
            Err(_) => f.debug_struct("SceneReplaySink").finish_non_exhaustive(),
        }
    }
}

impl Default for SceneReplaySink {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneReplaySink {
    /// Creates an empty [`SceneReplaySink`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(MailboxInner::default())),
        }
    }

    /// Submits a completed Cherenkov scene for zero-copy GPU rendering.
    pub fn submit_scene(&self, submission: SceneSubmission) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during submit_scene");
                return;
            };
            inner.submission = Some(submission);
            inner.submission_generation = inner.submission_generation.saturating_add(1);
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Enqueues a font face registration for Cherenkov glyph rendering.
    pub fn register_font(&self, font_id: u64, data: impl Into<Arc<[u8]>>, face_index: u32) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during register_font");
                return;
            };
            inner.fonts.push_back(FontCommand::Register {
                font_id,
                data: data.into(),
                face_index,
            });
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Enqueues font unregistration on the GPU render runtime.
    pub fn unregister_font(&self, font_id: u64) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        inner.fonts.push_back(FontCommand::Unregister { font_id });
    }

    /// Enqueues an image upload into Cherenkov's persistent GPU image cache.
    #[allow(clippy::too_many_arguments)]
    pub fn register_cached_image(
        &self,
        image_id: u64,
        width: u32,
        height: u32,
        bytes: Vec<u8>,
        format: PixelFormat,
        color_space: ColorSpace,
        premultiplied: bool,
    ) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during register_cached_image");
                return;
            };
            let mut pending_cmd = Some(ImageCommand::Register {
                image_id,
                width,
                height,
                bytes,
                format,
                color_space,
                premultiplied,
            });
            // Coalesce repeated Register updates to the same image_id (e.g., animated
            // canvas or video frames) while preserving ordering across any intervening
            // Unregister for that image_id so background tabs or throttled surfaces
            // never accumulate unbounded frame buffers.
            for entry in inner.images.iter_mut().rev() {
                match entry {
                    ImageCommand::Register {
                        image_id: existing_id,
                        ..
                    } if *existing_id == image_id => {
                        if let Some(cmd) = pending_cmd.take() {
                            *entry = cmd;
                        }
                        break;
                    }
                    ImageCommand::Unregister {
                        image_id: existing_id,
                    } if *existing_id == image_id => {
                        break;
                    }
                    _ => {}
                }
            }
            if let Some(cmd) = pending_cmd {
                inner.images.push_back(cmd);
            }
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Removes an image from Cherenkov's GPU image cache.
    pub fn unregister_cached_image(&self, image_id: u64) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            // Drop stale pending uploads for this image_id so we never upload
            // bytes that are immediately unregistered in the same drain.
            inner.images.retain(|entry| {
                !matches!(
                    entry,
                    ImageCommand::Register {
                        image_id: existing_id,
                        ..
                    } if *existing_id == image_id
                )
            });
            let already_unregistered = inner.images.iter().any(|entry| {
                matches!(
                    entry,
                    ImageCommand::Unregister {
                        image_id: existing_id,
                    } if *existing_id == image_id
                )
            });
            if !already_unregistered {
                inner
                    .images
                    .push_back(ImageCommand::Unregister { image_id });
            }
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Sets a smooth scroll target offset in physical pixels (interpolated at 120Hz).
    pub fn set_scroll_target(&self, x: f32, y: f32) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            inner.scroll_target = [x.max(0.0), y.max(0.0)];
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Applies an incremental scroll delta in physical pixels and schedules smooth animation.
    pub fn add_scroll_delta(&self, dx: f32, dy: f32) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            let next_x = (inner.scroll_target[0] + dx).clamp(0.0, 2000.0);
            let next_y = (inner.scroll_target[1] + dy).clamp(0.0, 4000.0);
            inner.scroll_target = [next_x, next_y];
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Jumps scroll offset immediately without animation.
    pub fn set_scroll_immediate(&self, x: f32, y: f32) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            let clamped = [x.max(0.0), y.max(0.0)];
            inner.scroll_current = clamped;
            inner.scroll_target = clamped;
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Returns the last observed physical viewport dimensions `(width, height)`.
    #[must_use]
    pub fn viewport_size(&self) -> (u32, u32) {
        self.inner.lock().map_or((0, 0), |inner| inner.viewport_px)
    }

    /// Returns the number of committed scene generations received so far.
    #[must_use]
    pub fn submission_generation(&self) -> u64 {
        self.inner
            .lock()
            .map_or(0, |inner| inner.submission_generation)
    }

    /// Returns the current smooth scroll offset `[x, y]` in pixels.
    #[must_use]
    pub fn scroll_offset(&self) -> [f32; 2] {
        self.inner
            .lock()
            .map_or([0.0, 0.0], |inner| inner.scroll_current)
    }

    /// Drains any queued font and image registrations into `runtime` and returns
    /// the latest [`SceneSubmission`] if its generation advanced past `last_generation`
    /// or any cached image/font resource updated in place.
    ///
    /// Used by offscreen visual end-to-end tests to replay the exact production
    /// scene stream through Cherenkov's [`RenderRuntime`].
    pub fn drain_into_runtime(
        &self,
        runtime: &RenderRuntime,
        last_generation: &mut u64,
        viewport_px: (u32, u32),
    ) -> Option<SceneSubmission> {
        let mut work = self.take_pending_updates(*last_generation, viewport_px);
        MonelGpuSurface::process_resources(runtime, &mut work);
        if work.generation > *last_generation {
            *last_generation = work.generation;
        }
        work.submission
    }

    /// Discards queued font, image, and scene updates when no GPU surface is attached
    /// (for example in headless JS/WPT/benchmark runs without frame rendering) so
    /// Process-1 memory stays bounded.
    pub fn discard_pending_resources(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.fonts.clear();
            inner.images.clear();
            inner.submission = None;
        }
    }

    fn install_redraw(&self, redraw: &RedrawHandle) {
        let should_wake = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            let pending =
                inner.submission.is_some() || !inner.images.is_empty() || !inner.fonts.is_empty();
            inner.redraw = Some(redraw.clone());
            pending
        };
        if should_wake {
            redraw.request_redraw();
        }
    }

    fn take_pending_updates(
        &self,
        last_generation: u64,
        viewport_px: (u32, u32),
    ) -> PendingSurfaceWork {
        let Ok(mut inner) = self.inner.lock() else {
            return PendingSurfaceWork::default();
        };
        inner.viewport_px = viewport_px;
        let fonts: Vec<_> = inner.fonts.drain(..).collect();
        let images: Vec<_> = inner.images.drain(..).collect();
        let resources_dirty = !fonts.is_empty() || !images.is_empty();
        let submission = if inner.submission_generation > last_generation || resources_dirty {
            inner.submission.clone()
        } else {
            None
        };
        PendingSurfaceWork {
            submission,
            generation: inner.submission_generation,
            fonts,
            images,
            resources_dirty,
            scroll_current: inner.scroll_current,
            scroll_target: inner.scroll_target,
        }
    }

    fn store_scroll_current(&self, current: [f32; 2]) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.scroll_current = current;
        }
    }
}

#[derive(Default)]
struct PendingSurfaceWork {
    submission: Option<SceneSubmission>,
    generation: u64,
    fonts: Vec<FontCommand>,
    images: Vec<ImageCommand>,
    resources_dirty: bool,
    scroll_current: [f32; 2],
    scroll_target: [f32; 2],
}

impl PendingSurfaceWork {
    const fn needs_scene_render(&self, last_rendered_generation: u64, resized: bool) -> bool {
        self.generation > last_rendered_generation || self.resources_dirty || resized
    }
}

struct BlitPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    format: wgpu::TextureFormat,
}

impl BlitPipeline {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("monel-waterui-blit-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("monel-waterui-blit-bgl"),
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
            label: Some("monel-waterui-blit-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("monel-waterui-blit-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("monel-waterui-blit-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("monel-waterui-blit-uniforms"),
            size: std::mem::size_of::<BlitUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            bind_group_layout,
            sampler,
            uniform_buffer,
            format: target_format,
        }
    }

    fn create_bind_group(
        &self,
        device: &wgpu::Device,
        page_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("monel-waterui-blit-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(page_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }
}

/// `WaterUI` [`GpuContent`] implementation that renders committed Monel
/// [`SceneSubmission`]s via Cherenkov on `WaterUI`'s shared `wgpu::Device` and
/// blits them into the `WaterUI` surface with 120Hz smooth scroll offsets.
pub struct MonelGpuSurface {
    sink: SceneReplaySink,
    runtime: Option<RenderRuntime>,
    offscreen: Option<PageTexture>,
    blit_pipeline: Option<BlitPipeline>,
    blit_bind_group: Option<wgpu::BindGroup>,
    last_submission: Option<SceneSubmission>,
    last_rendered_generation: u64,
    last_size: Option<(u32, u32)>,
    setup_error: Option<String>,
}

impl std::fmt::Debug for MonelGpuSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonelGpuSurface")
            .field("sink", &self.sink)
            .field("last_rendered_generation", &self.last_rendered_generation)
            .field("last_size", &self.last_size)
            .field("has_runtime", &self.runtime.is_some())
            .field("setup_error", &self.setup_error)
            .finish_non_exhaustive()
    }
}

impl MonelGpuSurface {
    /// Creates a new [`MonelGpuSurface`] consuming scenes from `sink`.
    #[must_use]
    pub const fn new(sink: SceneReplaySink) -> Self {
        Self {
            sink,
            runtime: None,
            offscreen: None,
            blit_pipeline: None,
            blit_bind_group: None,
            last_submission: None,
            last_rendered_generation: 0,
            last_size: None,
            setup_error: None,
        }
    }

    fn ensure_offscreen_target(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Option<(RenderSize, bool)> {
        let nz_w = NonZeroU32::new(width)?;
        let nz_h = NonZeroU32::new(height)?;
        let size = RenderSize {
            width: nz_w,
            height: nz_h,
        };
        let needs_alloc = self.last_size != Some((width, height)) || self.offscreen.is_none();
        if needs_alloc {
            let texture = PageTexture::new_with_format(
                device,
                size,
                Some("monel-waterui-page-offscreen"),
                wgpu::TextureFormat::Rgba16Float,
            );
            if let Some(pipeline) = &self.blit_pipeline {
                self.blit_bind_group = Some(pipeline.create_bind_group(device, texture.view()));
            }
            self.offscreen = Some(texture);
            self.last_size = Some((width, height));
        }
        Some((size, needs_alloc))
    }

    fn process_resources(runtime: &RenderRuntime, work: &mut PendingSurfaceWork) {
        for font in work.fonts.drain(..) {
            match font {
                FontCommand::Register {
                    font_id,
                    data,
                    face_index,
                } => {
                    if let Err(err) = runtime.register_font(font_id, &data, face_index) {
                        warn!(font_id, error = %err, "failed to register font in MonelGpuSurface");
                    }
                }
                FontCommand::Unregister { font_id } => {
                    runtime.unregister_font(font_id);
                }
            }
        }
        for image in work.images.drain(..) {
            match image {
                ImageCommand::Register {
                    image_id,
                    width,
                    height,
                    bytes,
                    format,
                    color_space,
                    premultiplied,
                } => {
                    if let Err(err) = runtime.replace_cached_image_owned(
                        image_id,
                        width,
                        height,
                        bytes,
                        format,
                        color_space,
                        premultiplied,
                    ) {
                        warn!(
                            image_id,
                            error = %err,
                            "failed to register cached image in MonelGpuSurface"
                        );
                    }
                }
                ImageCommand::Unregister { image_id } => {
                    runtime.unregister_cached_image(image_id);
                }
            }
        }
    }
}

impl GpuContent for MonelGpuSurface {
    type Params = ();

    fn setup(&mut self, gpu: &Context<'_>) {
        self.sink.install_redraw(gpu.redraw());
        self.offscreen = None;
        self.blit_bind_group = None;
        self.last_size = None;
        self.setup_error = None;

        let shared = SharedDevice {
            instance: gpu.instance().clone(),
            adapter: gpu.adapter().clone(),
            device: gpu.device().clone(),
            queue: gpu.queue().clone(),
        };
        match RenderRuntime::with_shared_device(shared) {
            Ok(runtime) => {
                self.runtime = Some(runtime);
            }
            Err(err) => {
                error!(error = %err, "failed to initialize Cherenkov RenderRuntime on WaterUI device");
                self.runtime = None;
                self.setup_error = Some(err.to_string());
            }
        }
        self.blit_pipeline = Some(BlitPipeline::new(gpu.device(), gpu.format()));
    }

    fn render(&mut self, frame: &mut Frame<'_>) {
        let width = frame.width();
        let height = frame.height();
        if width == 0 || height == 0 {
            return;
        }

        if self
            .blit_pipeline
            .as_ref()
            .is_none_or(|p| p.format != frame.format())
        {
            self.blit_pipeline = Some(BlitPipeline::new(frame.device(), frame.format()));
            self.blit_bind_group = None;
        }

        let Some((_render_size, resized)) =
            self.ensure_offscreen_target(frame.device(), width, height)
        else {
            return;
        };

        let mut work = self
            .sink
            .take_pending_updates(self.last_rendered_generation, (width, height));

        if let Some(submission) = work.submission.clone() {
            self.last_submission = Some(submission);
        }

        if let Some(runtime) = &self.runtime {
            Self::process_resources(runtime, &mut work);

            let needs_scene_render =
                work.needs_scene_render(self.last_rendered_generation, resized);
            if needs_scene_render
                && let (Some(submission), Some(target)) = (&self.last_submission, &self.offscreen)
            {
                if let Err(err) = runtime.render_with_color_space_pipelined(
                    submission,
                    target,
                    PixelFormat::Rgba16F,
                    ColorSpace::LinearDisplayP3,
                    1.0,
                    false,
                ) {
                    error!(error = %err, "Cherenkov scene render failed inside MonelGpuSurface");
                } else {
                    self.last_rendered_generation = work.generation;
                    trace!(
                        generation = self.last_rendered_generation,
                        width, height, "rendered Cherenkov scene to offscreen PageTexture"
                    );
                }
            }
        }

        // Smooth 120Hz scroll interpolation.
        let (next_scroll, animating) = step_smooth_scroll(
            work.scroll_current,
            work.scroll_target,
            frame.delta().as_secs_f32(),
        );
        self.sink.store_scroll_current(next_scroll);
        if animating {
            frame.request_redraw();
        }

        self.blit_to_frame(frame, next_scroll);
    }

    fn is_opaque(&self) -> bool {
        true
    }
}

impl MonelGpuSurface {
    fn blit_to_frame(&mut self, frame: &mut Frame<'_>, scroll_offset: [f32; 2]) {
        let Some(pipeline) = &self.blit_pipeline else {
            return;
        };
        if self.blit_bind_group.is_none()
            && let Some(offscreen) = &self.offscreen
        {
            self.blit_bind_group =
                Some(pipeline.create_bind_group(frame.device(), offscreen.view()));
        }
        let Some(bind_group) = &self.blit_bind_group else {
            return;
        };

        #[allow(clippy::cast_precision_loss)]
        let width_f = frame.width() as f32;
        #[allow(clippy::cast_precision_loss)]
        let height_f = frame.height() as f32;
        let uniforms = BlitUniforms {
            scroll_uv: [scroll_offset[0] / width_f, scroll_offset[1] / height_f],
            viewport_px: [width_f, height_f],
        };
        frame
            .queue()
            .write_buffer(&pipeline.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = frame
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("monel-waterui-blit-encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("monel-waterui-blit-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.06,
                            g: 0.07,
                            b: 0.09,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        frame.queue().submit([encoder.finish()]);
    }
}

/// Advances smooth scroll interpolation by `delta_secs`. Returns `(next, still_animating)`.
#[must_use]
pub fn step_smooth_scroll(
    current: [f32; 2],
    target: [f32; 2],
    delta_secs: f32,
) -> ([f32; 2], bool) {
    let dx = target[0] - current[0];
    let dy = target[1] - current[1];
    if dx.abs() <= SCROLL_SNAP_EPSILON_PX && dy.abs() <= SCROLL_SNAP_EPSILON_PX {
        return (target, false);
    }
    let dt = if delta_secs.is_finite() && delta_secs > 0.0 {
        delta_secs.clamp(0.001, 0.05)
    } else {
        1.0 / 120.0
    };
    let factor = 1.0 - (-SCROLL_DAMPING_RATE * dt).exp();
    let next = [current[0] + dx * factor, current[1] + dy * factor];
    let rem_x = (target[0] - next[0]).abs();
    let rem_y = (target[1] - next[1]).abs();
    if rem_x <= SCROLL_SNAP_EPSILON_PX && rem_y <= SCROLL_SNAP_EPSILON_PX {
        (target, false)
    } else {
        (next, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blit_pipeline_and_shared_runtime_work_without_bgra_storage() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let adapter_features = adapter.features();
        let mut required_features = wgpu::Features::empty();
        for feature in [
            wgpu::Features::PASSTHROUGH_SHADERS,
            wgpu::Features::SHADER_F16,
            wgpu::Features::FLOAT32_FILTERABLE,
            wgpu::Features::FLOAT32_BLENDABLE,
        ] {
            if adapter_features.contains(feature) {
                required_features |= feature;
            }
        }
        // Intentionally omit BGRA8UNORM_STORAGE to match WaterUI's shared GpuView device.
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("monel-waterui-no-bgra-storage-test"),
            required_features,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("request wgpu device without BGRA8UNORM_STORAGE");

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _pipeline = BlitPipeline::new(&device, wgpu::TextureFormat::Bgra8UnormSrgb);
        let err = pollster::block_on(guard.pop());
        assert!(err.is_none(), "blit.wgsl failed wgpu validation: {err:?}");

        if required_features.contains(wgpu::Features::SHADER_F16) {
            let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let shared = SharedDevice {
                instance,
                adapter,
                device: device.clone(),
                queue,
            };
            let runtime = RenderRuntime::with_shared_device(shared)
                .expect("RenderRuntime::with_shared_device must work without BGRA8UNORM_STORAGE");
            drop(runtime);
            let err = pollster::block_on(guard.pop());
            assert!(
                err.is_none(),
                "RenderRuntime produced wgpu validation error without BGRA8UNORM_STORAGE: {err:?}"
            );
        }
    }

    fn make_cached_image_scene(image_id: u64, width: u32, height: u32) -> SceneSubmission {
        use kurbo::Rect;
        use monel_gpu_process::scene::{CachedImageDraw, CherenkovScene, PageExtent, Transform2d};

        let extent =
            PageExtent::new(f64::from(width), f64::from(height)).expect("valid test extent");
        let mut scene = CherenkovScene::new(extent);
        scene.draw_cached_image(CachedImageDraw {
            image_id,
            destination: Rect::new(0.0, 0.0, f64::from(width), f64::from(height)),
            image_transform: Transform2d::IDENTITY,
            interpolation_quality: 1,
            composite_operator: 2, // SourceOver
            blend_mode: 1,         // Normal
            is_opaque: true,
        });
        scene.finish_submission()
    }

    #[test]
    fn cached_image_update_marks_scene_dirty_without_generation_bump() {
        let sink = SceneReplaySink::new();
        let video_id = 0x8000_0000_0000_0001_u64;

        sink.register_cached_image(
            video_id,
            2,
            2,
            [0, 0, 255, 255].repeat(4),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.submit_scene(make_cached_image_scene(video_id, 2, 2));

        let first = sink.take_pending_updates(0, (2, 2));
        assert_eq!(first.generation, 1);
        assert!(first.submission.is_some());
        assert!(first.needs_scene_render(0, false));

        // Idle drain with no new scene or resource updates must skip re-render.
        let idle = sink.take_pending_updates(1, (2, 2));
        assert_eq!(idle.generation, 1);
        assert!(!idle.resources_dirty);
        assert!(idle.submission.is_none());
        assert!(!idle.needs_scene_render(1, false));

        // In-place cached image update must trigger scene re-render with generation unchanged.
        sink.register_cached_image(
            video_id,
            2,
            2,
            [0, 255, 0, 255].repeat(4),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        let updated = sink.take_pending_updates(1, (2, 2));
        assert_eq!(updated.generation, 1);
        assert!(updated.resources_dirty);
        assert_eq!(updated.images.len(), 1);
        assert!(updated.submission.is_some());
        assert!(updated.needs_scene_render(1, false));

        // Subsequent idle drain must clear dirty state again.
        let idle_after = sink.take_pending_updates(1, (2, 2));
        assert!(!idle_after.resources_dirty);
        assert!(idle_after.submission.is_none());
        assert!(!idle_after.needs_scene_render(1, false));
    }

    #[test]
    fn register_cached_image_coalesces_same_id_and_preserves_unregister_order() {
        let sink = SceneReplaySink::new();
        let video_id = 0x8000_0000_0000_0007_u64;
        let other_id = 42_u64;

        sink.register_cached_image(
            video_id,
            2,
            2,
            vec![1; 16],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.register_cached_image(
            other_id,
            1,
            1,
            vec![9; 4],
            PixelFormat::Rgba8,
            ColorSpace::Srgb,
            true,
        );
        sink.register_cached_image(
            video_id,
            2,
            2,
            vec![2; 16],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.register_cached_image(
            video_id,
            4,
            4,
            vec![3; 64],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );

        let work = sink.take_pending_updates(0, (4, 4));
        assert_eq!(work.images.len(), 2);
        assert!(matches!(
            &work.images[0],
            ImageCommand::Register {
                image_id,
                width: 4,
                height: 4,
                bytes,
                ..
            } if *image_id == video_id && bytes.len() == 64 && bytes[0] == 3
        ));
        assert!(matches!(
            &work.images[1],
            ImageCommand::Register { image_id, .. } if *image_id == other_id
        ));

        // Stale pending Register is dropped by Unregister, and a subsequent Register stays ordered after Unregister.
        sink.register_cached_image(
            video_id,
            2,
            2,
            vec![4; 16],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.unregister_cached_image(video_id);
        sink.register_cached_image(
            video_id,
            2,
            2,
            vec![5; 16],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        let ordered = sink.take_pending_updates(0, (4, 4));
        assert_eq!(ordered.images.len(), 2);
        assert!(matches!(
            ordered.images[0],
            ImageCommand::Unregister { image_id } if image_id == video_id
        ));
        assert!(matches!(
            &ordered.images[1],
            ImageCommand::Register {
                image_id,
                bytes,
                ..
            } if *image_id == video_id && bytes[0] == 5
        ));
    }

    #[test]
    fn drain_into_runtime_rerenders_retained_scene_on_in_place_video_frame_update() {
        use monel_gpu_process::renderer::readback_rgba8;

        let Ok(runtime) = RenderRuntime::new() else {
            return;
        };
        let sink = SceneReplaySink::new();
        let video_id = 0x8000_0000_0000_0099_u64;
        let width = 16_u32;
        let height = 16_u32;
        let pixel_count = (width * height) as usize;

        // Frame 1: solid red in BGRA8 ([B=0, G=0, R=255, A=255]).
        sink.register_cached_image(
            video_id,
            width,
            height,
            [0_u8, 0, 255, 255].repeat(pixel_count),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.submit_scene(make_cached_image_scene(video_id, width, height));

        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(width).expect("nonzero width"),
                height: NonZeroU32::new(height).expect("nonzero height"),
            },
            Some("video_in_place_update_test"),
        );

        let mut last_gen = 0_u64;
        let sub1 = sink
            .drain_into_runtime(&runtime, &mut last_gen, (width, height))
            .expect("initial scene submission");
        assert_eq!(last_gen, 1);
        runtime
            .render(&sub1, &target, PixelFormat::Rgba8, false)
            .expect("render initial video frame");
        let px1 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert!(
            px1[0] > 230 && px1[1] < 20 && px1[2] < 20,
            "initial frame must be red, got {:?}",
            &px1[0..4]
        );

        // Queue two back-to-back in-place video frames (green, then blue) with ZERO submit_scene calls.
        sink.register_cached_image(
            video_id,
            width,
            height,
            [0_u8, 255, 0, 255].repeat(pixel_count),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.register_cached_image(
            video_id,
            width,
            height,
            [255_u8, 0, 0, 255].repeat(pixel_count),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );

        let sub2 = sink
            .drain_into_runtime(&runtime, &mut last_gen, (width, height))
            .expect("in-place video frame update must trigger retained scene re-render");
        assert_eq!(
            last_gen, 1,
            "generation stays unchanged when only cached video texture updated"
        );
        runtime
            .render(&sub2, &target, PixelFormat::Rgba8, false)
            .expect("re-render retained scene with updated video texture");
        let px2 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert!(
            px2[2] > 230 && px2[0] < 20 && px2[1] < 20,
            "coalesced in-place update must render blue frame, got {:?}",
            &px2[0..4]
        );
    }
}
