//! GPUProcess-scoped Vello device and native render-target ownership.

use std::num::{NonZeroU32, NonZeroUsize};

use bytemuck::{Pod, Zeroable};
use lru::LruCache;
use num_traits::ToPrimitive;
use thiserror::Error;
use vello::peniko::Color;
use wgpu::util::DeviceExt;

#[cfg(target_os = "macos")]
use objc2::{rc::Retained, runtime::ProtocolObject};
#[cfg(target_os = "macos")]
use objc2_metal::MTLSharedEvent;

use crate::renderer::{PageRenderer, PageTexture, RenderSize};
use crate::scene::{
    ExternalImage, FilterImageSource, FilteredImage, ImageFilterNode, ImageFilterOperation,
    NativeImageDescriptor, NativeImageFormat, PatternImage, Rgba8, SceneSubmission,
};

/// Failure to initialize or execute the production GPU renderer.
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
    /// The native adapter cannot expose a BGRA storage texture required by
    /// the platform's native page surface.
    #[error("native wgpu adapter '{name}' does not support BGRA8 storage textures")]
    MissingBgraStorage {
        /// Adapter name reported by wgpu.
        name: String,
    },
    /// Vello pipeline creation or submission failed.
    #[error("Vello rendering failed: {0}")]
    Vello(#[from] vello::Error),
    /// The native device failed while completing an `IOSurface` presentation.
    #[error("Monel failed to complete IOSurface presentation: {0}")]
    DevicePoll(#[from] wgpu::PollError),
}

/// A real native wgpu device and Vello renderer owned by one `GPUProcess`.
pub struct RenderRuntime {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: PageRenderer,
    bgra_to_rgba: TextureConverter,
    opaque_source_to_rgba: TextureConverter,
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
    /// Reused destination for the Vello pass, kept across frames.
    scratch_target: Option<PageTexture>,
    /// Reused copy of the previous frame, kept across frames.
    preserved_source: Option<wgpu::Texture>,
    #[cfg(target_os = "macos")]
    metal_frame_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    #[cfg(target_os = "macos")]
    next_metal_frame_value: u64,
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
    pub const fn into_bridge(self) -> (u32, u64) {
        (self.event_port, self.value)
    }
}

struct PresentationPipelines {
    rgba: TextureConverter,
    bgra: TextureConverter,
    bgrx: TextureConverter,
    rgb10a2: AttachmentPresenter,
}

impl PresentationPipelines {
    fn select(&self, format: NativeImageFormat) -> SurfacePresenter<'_> {
        match format {
            NativeImageFormat::Rgba8 => SurfacePresenter::Storage(&self.rgba),
            NativeImageFormat::Bgrx8 => SurfacePresenter::Storage(&self.bgrx),
            NativeImageFormat::Bgra8 => SurfacePresenter::Storage(&self.bgra),
            NativeImageFormat::Rgb10a2 => SurfacePresenter::Attachment(&self.rgb10a2),
        }
    }
}

/// The pass that writes a rendered scene into one surface format.
enum SurfacePresenter<'pipelines> {
    /// A compute pass writing a storage texture.
    Storage(&'pipelines TextureConverter),
    /// A render pass, for a format with no storage texture form.
    Attachment(&'pipelines AttachmentPresenter),
}

impl SurfacePresenter<'_> {
    fn convert(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        destination: &wgpu::Texture,
        size: RenderSize,
    ) {
        match self {
            Self::Storage(converter) => {
                converter.convert(device, queue, source, destination, size);
            }
            Self::Attachment(presenter) => {
                presenter.convert(device, queue, source, destination, size);
            }
        }
    }
}

struct RenderResources {
    renderer: PageRenderer,
    bgra_to_rgba: TextureConverter,
    opaque_source_to_rgba: TextureConverter,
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

fn create_render_resources(device: &wgpu::Device) -> Result<RenderResources, RenderRuntimeError> {
    Ok(RenderResources {
        renderer: PageRenderer::new(device)?,
        bgra_to_rgba: TextureConverter::new(
            device,
            "Monel BGRA to RGBA converter",
            wgpu::TextureFormat::Rgba8Unorm,
            include_str!("shaders/preserve_iosurface.wgsl"),
        ),
        opaque_source_to_rgba: TextureConverter::new(
            device,
            "Monel BGRX to RGBA converter",
            wgpu::TextureFormat::Rgba8Unorm,
            include_str!("shaders/preserve_opaque_iosurface.wgsl"),
        ),
        luminance_mask: TextureConverter::new(
            device,
            "Monel luminance mask converter",
            wgpu::TextureFormat::Rgba8Unorm,
            include_str!("shaders/luminance_mask.wgsl"),
        ),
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
        presenters: PresentationPipelines {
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
            rgb10a2: AttachmentPresenter::new(
                device,
                "Monel wide gamut presenter",
                wgpu::TextureFormat::Rgb10a2Unorm,
            ),
        },
    })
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
    pub fn max_texture_dimension_2d(&self) -> u32 {
        self.device.limits().max_texture_dimension_2d
    }

    /// Selects the high-performance native adapter and rejects software devices.
    ///
    /// # Errors
    ///
    /// Returns the exact adapter, device, or Vello initialization failure.
    ///
    /// # Panics
    ///
    /// On macOS, panics if wgpu did not select Metal or Metal refuses to
    /// create the shared event required for cross-process frame completion.
    pub fn new() -> Result<Self, RenderRuntimeError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(RenderRuntimeError::CpuAdapter { name: info.name });
        }
        let required_features = wgpu::Features::BGRA8UNORM_STORAGE;
        if !adapter.features().contains(required_features) {
            return Err(RenderRuntimeError::MissingBgraStorage { name: info.name });
        }
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features,
                ..Default::default()
            }))?;
        #[cfg(target_os = "macos")]
        let metal_frame_event = create_metal_frame_event(&device);
        let RenderResources {
            renderer,
            bgra_to_rgba,
            opaque_source_to_rgba,
            luminance_mask,
            gaussian_blur,
            drop_shadow,
            color_matrix,
            component_transfer,
            svg_filter,
            convolve_matrix,
            turbulence,
            lighting,
            image_filter,
            filter_bounds,
            presenters,
        } = create_render_resources(&device)?;
        Ok(Self {
            device,
            queue,
            renderer,
            bgra_to_rgba,
            opaque_source_to_rgba,
            luminance_mask,
            gaussian_blur,
            drop_shadow,
            color_matrix,
            component_transfer,
            svg_filter,
            convolve_matrix,
            turbulence,
            lighting,
            image_filter,
            filter_bounds,
            presenters,
            scratch_target: None,
            preserved_source: None,
            #[cfg(target_os = "macos")]
            metal_frame_event,
            #[cfg(target_os = "macos")]
            next_metal_frame_value: 0,
        })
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
        let hal_queue = unsafe { self.queue.as_hal::<Metal>() }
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

    /// Renders one complete scene into a native external texture.
    ///
    /// # Errors
    ///
    /// Returns Vello's exact command recording or submission failure.
    pub fn render(
        &mut self,
        submission: &SceneSubmission,
        target: &PageTexture,
        target_format: NativeImageFormat,
        preserve_contents: bool,
    ) -> Result<(), RenderRuntimeError> {
        self.bind_external_images(&submission.external_images);
        self.bind_pattern_images(&submission.pattern_images)?;
        self.bind_filtered_images(&submission.filtered_images)?;
        let base_color = Color::from_rgba8(0, 0, 0, 0);
        // Reuse the Vello destination across frames. It is written in full by
        // every render, so nothing carries over, and allocating one per frame
        // spends a texture allocation on every buffer of every frame.
        let render_target = match self.scratch_target.take() {
            Some(existing) if existing.size() == target.size() => existing,
            _ => PageTexture::new(
                &self.device,
                target.size(),
                Some("Monel Vello RGBA render target"),
            ),
        };
        if preserve_contents {
            // Reuse the previous-frame copy the same way. The converter fills
            // it completely before every render, so nothing survives a frame.
            let previous = match self.preserved_source.take() {
                Some(existing)
                    if existing.width() == target.size().width.get()
                        && existing.height() == target.size().height.get() =>
                {
                    existing
                }
                _ => self.create_rgba_texture(target.size(), "Monel preserved IOSurface content"),
            };
            let converter = match target_format {
                NativeImageFormat::Bgrx8 => &self.opaque_source_to_rgba,
                NativeImageFormat::Rgba8
                | NativeImageFormat::Bgra8
                | NativeImageFormat::Rgb10a2 => &self.bgra_to_rgba,
            };
            converter.convert(
                &self.device,
                &self.queue,
                target.texture(),
                &previous,
                target.size(),
            );
            self.preserved_source = Some(self.renderer.render_over_texture(
                &self.device,
                &self.queue,
                &submission.scene,
                &render_target,
                previous,
                base_color,
            )?);
        } else {
            self.renderer.render(
                &self.device,
                &self.queue,
                &submission.scene,
                &render_target,
                base_color,
            )?;
        }
        let presenter = self.presenters.select(target_format);
        presenter.convert(
            &self.device,
            &self.queue,
            render_target.texture(),
            target.texture(),
            target.size(),
        );
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        self.scratch_target = Some(render_target);
        for image in &submission.external_images {
            self.renderer.clear_image_override(&image.image);
        }
        for image in &submission.filtered_images {
            self.renderer.clear_image_override(&image.image);
        }
        for image in &submission.pattern_images {
            self.renderer.clear_image_override(&image.image);
        }
        Ok(())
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
        target_format: NativeImageFormat,
    ) -> Result<(), RenderRuntimeError> {
        let mask = self.create_rgba_texture(target.size(), "Monel luminance mask");
        self.luminance_mask.convert(
            &self.device,
            &self.queue,
            target.texture(),
            &mask,
            target.size(),
        );
        let presenter = self.presenters.select(target_format);
        presenter.convert(
            &self.device,
            &self.queue,
            &mask,
            target.texture(),
            target.size(),
        );
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        Ok(())
    }

    fn bind_pattern_images(&mut self, images: &[PatternImage]) -> Result<(), RenderRuntimeError> {
        for image in images {
            let size = RenderSize {
                width: NonZeroU32::new(image.image.width)
                    .expect("pattern Vello image has zero width"),
                height: NonZeroU32::new(image.image.height)
                    .expect("pattern Vello image has zero height"),
            };
            let texture = PageTexture::new(&self.device, size, Some("Monel Vello pattern cell"));
            self.renderer.render(
                &self.device,
                &self.queue,
                &image.scene,
                &texture,
                Color::from_rgba8(0, 0, 0, 0),
            )?;
            self.renderer
                .override_image(&image.image, texture.into_texture());
        }
        Ok(())
    }

    fn bind_filtered_images(&mut self, images: &[FilteredImage]) -> Result<(), RenderRuntimeError> {
        for image in images {
            let size = RenderSize {
                width: NonZeroU32::new(image.image.width)
                    .expect("filtered Vello image has zero width"),
                height: NonZeroU32::new(image.image.height)
                    .expect("filtered Vello image has zero height"),
            };
            let source = PageTexture::new(&self.device, size, Some("Monel Vello filtered source"));
            self.renderer.render(
                &self.device,
                &self.queue,
                &image.scene,
                &source,
                Color::from_rgba8(0, 0, 0, 0),
            )?;
            image.graph.validate();
            let mut textures = Vec::with_capacity(image.graph.nodes.len() + 1);
            textures.push(Some(source.into_texture()));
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
                            .expect("Vello filter bound exceeds f32"),
                        node.bounds
                            .y0
                            .to_f32()
                            .expect("Vello filter bound exceeds f32"),
                        node.bounds
                            .x1
                            .to_f32()
                            .expect("Vello filter bound exceeds f32"),
                        node.bounds
                            .y1
                            .to_f32()
                            .expect("Vello filter bound exceeds f32"),
                    ];
                    self.filter_bounds
                        .apply(&self.device, &self.queue, &filtered, size, &bounds)
                };
                textures.push(Some(filtered));
            }
            let filtered = textures[image.graph.output]
                .take()
                .expect("Vello filter graph output was already consumed");
            self.renderer.override_image(&image.image, filtered);
        }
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
            .expect("Vello filter graph input was already consumed");
        let backdrop = textures[*node.inputs.get(1).unwrap_or(&0)]
            .as_ref()
            .expect("Vello filter graph second input was already consumed");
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
                    tile_rect.x0.to_f32().expect("Vello tile x exceeds f32"),
                    tile_rect.y0.to_f32().expect("Vello tile y exceeds f32"),
                    tile_rect
                        .width()
                        .to_f32()
                        .expect("Vello tile width exceeds f32"),
                    tile_rect
                        .height()
                        .to_f32()
                        .expect("Vello tile height exceeds f32"),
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
            &self.device,
            &self.queue,
            input,
            backdrop,
            size,
            SvgFilterSpec { kind, mode, vector },
        )
    }

    fn execute_special_filter(
        &mut self,
        operation: &ImageFilterOperation,
        input: &wgpu::Texture,
        size: RenderSize,
        bounds: vello::kurbo::Rect,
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
                &self.device,
                &self.queue,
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
                &self.device,
                &self.queue,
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
                &self.device,
                &self.queue,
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
            ImageFilterOperation::ColorMatrix { values } => {
                self.color_matrix
                    .apply(&self.device, &self.queue, input, size, *values)
            }
            ImageFilterOperation::ComponentTransfer { values } => {
                self.component_transfer
                    .apply(&self.device, &self.queue, input, size, values)
            }
            _ => unreachable!("typed Vello special-filter dispatch invariant was violated"),
        }
    }

    fn execute_lighting_filter(
        &self,
        operation: &ImageFilterOperation,
        input: &wgpu::Texture,
        size: RenderSize,
        bounds: vello::kurbo::Rect,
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
            unreachable!("typed Vello lighting dispatch invariant was violated");
        };
        self.lighting.apply(
            &self.device,
            &self.queue,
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
                &self.device,
                &self.queue,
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
            &self.device,
            &self.queue,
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
        source_rect: vello::kurbo::Rect,
        destination_rect: vello::kurbo::Rect,
        size: RenderSize,
    ) -> wgpu::Texture {
        #[cfg(any(
            target_os = "android",
            target_os = "linux",
            target_os = "macos",
            target_os = "windows"
        ))]
        {
            let (width, height) = source.size();
            #[cfg(target_os = "android")]
            let imported = unsafe {
                self.import_android_hardware_buffer(
                    source.native_handle().hardware_buffer(),
                    width,
                    height,
                    source.format(),
                )
            };
            #[cfg(target_os = "macos")]
            let imported = unsafe {
                self.import_iosurface(
                    source.native_handle().surface().as_ptr(),
                    width,
                    height,
                    source.format(),
                )
            };
            #[cfg(target_os = "linux")]
            let imported = unsafe {
                self.import_dma_buf(
                    source.native_handle().descriptor(),
                    source.native_handle().dma_buf_layout(),
                    width,
                    height,
                    source.format(),
                )
            };
            #[cfg(target_os = "windows")]
            let imported = unsafe {
                self.import_d3d12_shared_texture(
                    source.native_handle().shared_handle(),
                    width,
                    height,
                    source.format(),
                )
            };
            self.image_filter.apply(
                &self.device,
                &self.queue,
                imported.texture(),
                size,
                source_rect,
                destination_rect,
            )
        }
        #[cfg(not(any(
            target_os = "android",
            target_os = "linux",
            target_os = "macos",
            target_os = "windows"
        )))]
        {
            let _ = (source, source_rect, destination_rect, size);
            panic!("FEImage import is not implemented for this Monel platform adapter");
        }
    }

    #[cfg(any(
        target_os = "android",
        target_os = "linux",
        target_os = "macos",
        target_os = "windows"
    ))]
    fn bind_external_images(&mut self, images: &[ExternalImage]) {
        for image in images {
            #[cfg(target_os = "android")]
            let source = unsafe {
                self.import_android_hardware_buffer(
                    image.native_handle.hardware_buffer(),
                    image.width,
                    image.height,
                    image.format,
                )
            };
            #[cfg(target_os = "macos")]
            let source = unsafe {
                self.import_iosurface(
                    image.native_handle.surface().as_ptr(),
                    image.width,
                    image.height,
                    image.format,
                )
            };
            #[cfg(target_os = "linux")]
            let source = unsafe {
                self.import_dma_buf(
                    image.native_handle.descriptor(),
                    image.native_handle.dma_buf_layout(),
                    image.width,
                    image.height,
                    image.format,
                )
            };
            #[cfg(target_os = "windows")]
            let source = unsafe {
                self.import_d3d12_shared_texture(
                    image.native_handle.shared_handle(),
                    image.width,
                    image.height,
                    image.format,
                )
            };
            let texture = self.create_rgba_texture(
                RenderSize {
                    width: image.width,
                    height: image.height,
                },
                "Monel Vello external image",
            );
            let converter = match image.format {
                NativeImageFormat::Bgrx8 => &self.opaque_source_to_rgba,
                NativeImageFormat::Rgba8
                | NativeImageFormat::Bgra8
                | NativeImageFormat::Rgb10a2 => &self.bgra_to_rgba,
            };
            converter.convert(
                &self.device,
                &self.queue,
                source.texture(),
                &texture,
                source.size(),
            );
            self.renderer.override_image(&image.image, texture);
        }
    }

    #[cfg(not(any(
        target_os = "android",
        target_os = "linux",
        target_os = "macos",
        target_os = "windows"
    )))]
    fn bind_external_images(&mut self, images: &[ExternalImage]) {
        assert!(
            images.is_empty(),
            "external image import is not implemented for this Monel platform adapter"
        );
    }

    fn create_rgba_texture(&self, size: RenderSize, label: &str) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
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
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        })
    }

    /// Imports a platform-native page target with writable GPU usage.
    ///
    /// # Safety
    ///
    /// The descriptor must name an image created for shader-write access by a
    /// graphics adapter compatible with this runtime.
    ///
    /// # Panics
    ///
    /// Panics when the handle cannot be represented on the selected platform
    /// or the native graphics API rejects the target.
    pub unsafe fn import_native_render_target(
        &self,
        image: NativeImageDescriptor,
    ) -> (PageTexture, NativeImageFormat) {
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
            unsafe {
                self.import_dma_buf_with_usage(
                    descriptor,
                    image.dma_buf_layout(),
                    image.width(),
                    image.height(),
                    format,
                    VulkanTextureUsage {
                        api: wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC,
                        hal: wgpu::TextureUses::STORAGE_WRITE_ONLY
                            | wgpu::TextureUses::RESOURCE
                            | wgpu::TextureUses::COPY_SRC,
                    },
                )
            }
        };
        #[cfg(target_os = "windows")]
        let target = {
            use std::os::windows::io::{BorrowedHandle, RawHandle};

            let raw = image.raw_handle() as RawHandle;
            assert!(
                !raw.is_null(),
                "WebCore supplied a null D3D12 target handle"
            );
            let handle = unsafe { BorrowedHandle::borrow_raw(raw) };
            unsafe {
                self.import_d3d12_shared_texture_with_usage(
                    handle,
                    image.width(),
                    image.height(),
                    format,
                    wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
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
                    &self.device,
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
    /// `surface` must remain a valid `IOSurface` for the lifetime of the returned
    /// texture. The caller owns that lifetime through `WebCore`'s `IOSurface`.
    ///
    /// # Panics
    ///
    /// Panics when the pointer is null, the device is not Metal, or Metal
    /// rejects the surface descriptor.
    #[cfg(target_os = "macos")]
    pub unsafe fn import_iosurface(
        &self,
        surface: *mut objc2_io_surface::IOSurfaceRef,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
    ) -> PageTexture {
        use objc2::rc::Retained;
        use objc2_metal::{
            MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor, MTLTextureType,
            MTLTextureUsage,
        };
        use wgpu_hal::api::Metal;

        let surface = std::ptr::NonNull::new(surface)
            .expect("WebCore supplied a null IOSurface to the Monel renderer");
        let size = RenderSize { width, height };
        let (wgpu_format, metal_format) = match format {
            NativeImageFormat::Rgba8 => {
                (wgpu::TextureFormat::Rgba8Unorm, MTLPixelFormat::RGBA8Unorm)
            }
            NativeImageFormat::Bgrx8 | NativeImageFormat::Bgra8 => {
                (wgpu::TextureFormat::Bgra8Unorm, MTLPixelFormat::BGRA8Unorm)
            }
            NativeImageFormat::Rgb10a2 => (
                wgpu::TextureFormat::Rgb10a2Unorm,
                MTLPixelFormat::RGB10A2Unorm,
            ),
        };
        let descriptor = wgpu::TextureDescriptor {
            label: Some("Monel Vello IOSurface"),
            size: wgpu::Extent3d {
                width: width.get(),
                height: height.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu_format,
            // A wide gamut surface is written by a render pass, because
            // rgb10a2unorm has no storage texture form; every other format is
            // written by a compute pass through a storage binding.
            usage: match format {
                NativeImageFormat::Rgb10a2 => wgpu::TextureUsages::RENDER_ATTACHMENT,
                _ => wgpu::TextureUsages::STORAGE_BINDING,
            } | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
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
            metal_descriptor.setUsage(
                MTLTextureUsage::ShaderRead
                    | MTLTextureUsage::ShaderWrite
                    | MTLTextureUsage::RenderTarget,
            );
            metal_descriptor.setStorageMode(MTLStorageMode::Shared);
        }

        let texture = {
            let hal_device = unsafe { self.device.as_hal::<Metal>() }
                .expect("Monel IOSurface rendering requires the wgpu Metal backend");
            let raw = hal_device
                .raw_device()
                .newTextureWithDescriptor_iosurface_plane(
                    &metal_descriptor,
                    unsafe { surface.as_ref() },
                    0,
                )
                .expect("Metal rejected the Monel IOSurface render target");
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
                )
            }
        };
        let texture = unsafe {
            self.device
                .create_texture_from_hal::<Metal>(texture, &descriptor)
        };
        PageTexture::from_imported(texture, size)
    }

    /// Opens a `D3D12` shared resource and imports it into this runtime's wgpu
    /// device without copying it through system memory.
    ///
    /// # Safety
    ///
    /// `handle` must name a shared `ID3D12Resource` created on an adapter
    /// compatible with this runtime. Its dimensions and format must match the
    /// typed arguments.
    ///
    /// # Panics
    ///
    /// Panics when the device is not `D3D12`, the handle cannot be opened, or
    /// the resource description does not match the `WebCore` image metadata.
    #[cfg(target_os = "windows")]
    pub unsafe fn import_d3d12_shared_texture(
        &self,
        handle: std::os::windows::io::BorrowedHandle<'_>,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
    ) -> PageTexture {
        unsafe {
            self.import_d3d12_shared_texture_with_usage(
                handle,
                width,
                height,
                format,
                wgpu::TextureUsages::TEXTURE_BINDING,
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE,
            )
        }
    }

    #[cfg(target_os = "windows")]
    unsafe fn import_d3d12_shared_texture_with_usage(
        &self,
        handle: std::os::windows::io::BorrowedHandle<'_>,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
        usage: wgpu::TextureUsages,
        required_flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    ) -> PageTexture {
        use std::os::windows::io::AsRawHandle;
        use wgpu_hal::api::Dx12;
        use windows::Win32::{
            Foundation::HANDLE,
            Graphics::{
                Direct3D12::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, ID3D12Resource},
                Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM},
            },
        };

        let size = RenderSize { width, height };
        let (wgpu_format, native_format) = match format {
            NativeImageFormat::Rgba8 => {
                (wgpu::TextureFormat::Rgba8Unorm, DXGI_FORMAT_R8G8B8A8_UNORM)
            }
            NativeImageFormat::Bgrx8 | NativeImageFormat::Bgra8 => {
                (wgpu::TextureFormat::Bgra8Unorm, DXGI_FORMAT_B8G8R8A8_UNORM)
            }
        };
        let descriptor = wgpu::TextureDescriptor {
            label: Some("Monel Vello D3D12 shared texture"),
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
        };
        let texture = {
            let hal_device = unsafe { self.device.as_hal::<Dx12>() }
                .expect("Monel D3D12 shared textures require the wgpu D3D12 backend");
            let mut resource = None;
            unsafe {
                hal_device
                    .raw_device()
                    .OpenSharedHandle::<ID3D12Resource>(
                        HANDLE(handle.as_raw_handle()),
                        &raw mut resource,
                    )
                    .expect("D3D12 rejected the Monel shared texture handle");
            }
            let resource = resource.expect("D3D12 returned a null shared texture resource");
            let native_descriptor = unsafe { resource.GetDesc() };
            assert_eq!(
                native_descriptor.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                "Monel received a shared D3D12 resource that is not a 2D texture"
            );
            assert_eq!(
                native_descriptor.Width,
                u64::from(width.get()),
                "Monel received a shared D3D12 texture with the wrong width"
            );
            assert_eq!(
                native_descriptor.Height,
                height.get(),
                "Monel received a shared D3D12 texture with the wrong height"
            );
            assert_eq!(
                native_descriptor.Format, native_format,
                "Monel received a shared D3D12 texture with the wrong pixel format"
            );
            assert_eq!(
                native_descriptor.MipLevels, 1,
                "Monel shared D3D12 page textures must have one mip level"
            );
            assert_eq!(
                native_descriptor.SampleDesc.Count, 1,
                "Monel shared D3D12 page textures must not be multisampled"
            );
            assert!(
                native_descriptor.Flags.contains(required_flags),
                "Monel shared D3D12 texture lacks its required resource flags"
            );
            unsafe {
                wgpu_hal::dx12::Device::texture_from_raw(
                    resource,
                    wgpu_format,
                    wgpu::TextureDimension::D2,
                    descriptor.size,
                    descriptor.mip_level_count,
                    descriptor.sample_count,
                )
            }
        };
        let texture = unsafe {
            self.device
                .create_texture_from_hal::<Dx12>(texture, &descriptor)
        };
        PageTexture::from_imported(texture, size)
    }

    /// Imports a single-plane DMA-BUF as a sampled Vulkan texture without a
    /// CPU copy.
    ///
    /// # Safety
    ///
    /// The descriptor and explicit plane layout must identify the same
    /// allocation produced by the compatible Vulkan adapter. The caller must
    /// wait for the acquire sync file before reading the returned texture.
    ///
    /// # Panics
    ///
    /// Panics when the runtime is not using Vulkan, the required external
    /// memory extensions are unavailable, or Vulkan rejects the metadata.
    #[cfg(target_os = "linux")]
    pub unsafe fn import_dma_buf(
        &self,
        dma_buf: std::os::fd::BorrowedFd<'_>,
        layout: crate::scene::DmaBufLayout,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
    ) -> PageTexture {
        unsafe {
            self.import_dma_buf_with_usage(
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

    #[cfg(target_os = "linux")]
    unsafe fn import_dma_buf_with_usage(
        &self,
        dma_buf: std::os::fd::BorrowedFd<'_>,
        layout: crate::scene::DmaBufLayout,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
        usage: VulkanTextureUsage,
    ) -> PageTexture {
        use wgpu_hal::api::Vulkan;

        let wgpu_format = match format {
            NativeImageFormat::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
            NativeImageFormat::Bgrx8 | NativeImageFormat::Bgra8 => wgpu::TextureFormat::Bgra8Unorm,
        };
        let descriptor = wgpu::TextureDescriptor {
            label: Some("Monel Vello DMA-BUF"),
            size: wgpu::Extent3d {
                width: width.get(),
                height: height.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu_format,
            usage: usage.api,
            view_formats: &[],
        };
        let texture = {
            let hal_device = unsafe { self.device.as_hal::<Vulkan>() }
                .expect("Monel DMA-BUF import requires the wgpu Vulkan backend");
            let owned_descriptor = dma_buf
                .try_clone_to_owned()
                .expect("Monel failed to transfer DMA-BUF ownership to Vulkan");
            let hal_descriptor = wgpu_hal::TextureDescriptor {
                label: descriptor.label,
                size: descriptor.size,
                mip_level_count: descriptor.mip_level_count,
                sample_count: descriptor.sample_count,
                dimension: descriptor.dimension,
                format: descriptor.format,
                usage: usage.hal,
                memory_flags: wgpu_hal::MemoryFlags::empty(),
                view_formats: Vec::new(),
            };
            unsafe {
                hal_device.texture_from_dmabuf_fd(
                    owned_descriptor,
                    &hal_descriptor,
                    layout.modifier(),
                    layout.stride(),
                    layout.offset(),
                )
            }
            .expect("Vulkan rejected the Monel DMA-BUF image")
        };
        let texture = unsafe {
            self.device
                .create_texture_from_hal::<Vulkan>(texture, &descriptor)
        };
        PageTexture::from_imported(texture, RenderSize { width, height })
    }

    /// Imports one strong `AHardwareBuffer` reference as a sampled Vulkan
    /// texture without a CPU copy.
    ///
    /// # Safety
    ///
    /// `buffer` must have been produced by an adapter compatible with this
    /// runtime. The caller must complete the associated sync-fence wait before
    /// submitting commands that read the returned texture.
    ///
    /// # Panics
    ///
    /// Panics when the runtime is not using Vulkan, the required Android
    /// external-memory extension is unavailable, or the buffer metadata does
    /// not match the typed image description.
    #[cfg(target_os = "android")]
    pub unsafe fn import_android_hardware_buffer(
        &self,
        buffer: &ndk::hardware_buffer::HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
    ) -> PageTexture {
        unsafe { android_hardware_buffer::import(&self.device, buffer, width, height, format) }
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

    use crate::{
        renderer::{PageTexture, RenderSize},
        scene::NativeImageFormat,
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
    }

    pub(super) unsafe fn import(
        device: &wgpu::Device,
        buffer: &HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
    ) -> PageTexture {
        unsafe {
            import_with_usage(
                device,
                buffer,
                width,
                height,
                format,
                ImportUsage {
                    native: HardwareBufferUsage::GPU_SAMPLED_IMAGE,
                    api: wgpu::TextureUsages::TEXTURE_BINDING,
                    hal: wgpu::TextureUses::RESOURCE,
                },
            )
        }
    }

    pub(super) unsafe fn import_render_target(
        device: &wgpu::Device,
        buffer: &HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
    ) -> PageTexture {
        unsafe {
            import_with_usage(
                device,
                buffer,
                width,
                height,
                format,
                ImportUsage {
                    native: HardwareBufferUsage::GPU_SAMPLED_IMAGE
                        | HardwareBufferUsage::GPU_FRAMEBUFFER,
                    api: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    hal: wgpu::TextureUses::STORAGE_WRITE_ONLY
                        | wgpu::TextureUses::RESOURCE
                        | wgpu::TextureUses::COPY_SRC,
                },
            )
        }
    }

    unsafe fn import_with_usage(
        device: &wgpu::Device,
        buffer: &HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
        usage: ImportUsage,
    ) -> PageTexture {
        validate_description(buffer, width, height, format, usage.native);
        let descriptor = texture_descriptor(width, height, usage.api);
        let hal_texture = {
            let hal_device = unsafe { device.as_hal::<Vulkan>() }
                .expect("Monel AHardwareBuffer import requires the wgpu Vulkan backend");
            validate_extension(&hal_device);
            let properties = unsafe { query_properties(&hal_device, buffer) };
            let image =
                unsafe { create_external_image(&hal_device, &descriptor, properties.format) };
            let memory = unsafe { import_memory(&hal_device, buffer, image, &properties) };
            unsafe { wrap_texture(&hal_device, image, memory, &descriptor, usage.hal) }
        };
        let texture = unsafe { device.create_texture_from_hal::<Vulkan>(hal_texture, &descriptor) };
        PageTexture::from_imported(texture, RenderSize { width, height })
    }

    fn validate_description(
        buffer: &HardwareBuffer,
        width: NonZeroU32,
        height: NonZeroU32,
        format: NativeImageFormat,
        required_usage: HardwareBufferUsage,
    ) {
        match format {
            NativeImageFormat::Rgba8 => {}
            NativeImageFormat::Bgrx8 | NativeImageFormat::Bgra8 => {
                panic!("Monel Android external images require RGBA8 AHardwareBuffer storage")
            }
        }
        let description = buffer.describe();
        assert_eq!(
            description.width,
            width.get(),
            "Monel received an AHardwareBuffer with the wrong width"
        );
        assert_eq!(
            description.height,
            height.get(),
            "Monel received an AHardwareBuffer with the wrong height"
        );
        assert_eq!(
            description.layers, 1,
            "Monel external AHardwareBuffer images must have one layer"
        );
        assert_eq!(
            description.format,
            HardwareBufferFormat::R8G8B8A8_UNORM,
            "Monel received an AHardwareBuffer with the wrong pixel format"
        );
        assert!(
            description.usage.contains(required_usage),
            "Monel external AHardwareBuffer lacks its required GPU usage"
        );
    }

    fn texture_descriptor(
        width: NonZeroU32,
        height: NonZeroU32,
        usage: wgpu::TextureUsages,
    ) -> wgpu::TextureDescriptor<'static> {
        wgpu::TextureDescriptor {
            label: Some("Monel Vello Android hardware buffer"),
            size: wgpu::Extent3d {
                width: width.get(),
                height: height.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage,
            view_formats: &[],
        }
    }

    fn validate_extension(device: &wgpu_hal::vulkan::Device) {
        assert!(
            device
                .enabled_device_extensions()
                .contains(&ash::android::external_memory_android_hardware_buffer::NAME),
            "Monel Vulkan device lacks VK_ANDROID_external_memory_android_hardware_buffer"
        );
    }

    unsafe fn query_properties(
        device: &wgpu_hal::vulkan::Device,
        buffer: &HardwareBuffer,
    ) -> BufferProperties {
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
                    .expect("Vulkan rejected the Monel AHardwareBuffer properties query");
            }
            (
                properties.allocation_size,
                properties.memory_type_bits,
                format_properties.format,
            )
        };
        assert_eq!(
            format,
            vk::Format::R8G8B8A8_UNORM,
            "Vulkan reported an unexpected Monel AHardwareBuffer format"
        );
        BufferProperties {
            allocation_size,
            memory_type_bits,
            format,
        }
    }

    unsafe fn create_external_image(
        device: &wgpu_hal::vulkan::Device,
        descriptor: &wgpu::TextureDescriptor<'_>,
        format: vk::Format,
    ) -> vk::Image {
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
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external);
        unsafe {
            device
                .raw_device()
                .create_image(&info, None)
                .expect("Vulkan failed to create the Monel AHardwareBuffer image")
        }
    }

    unsafe fn import_memory(
        device: &wgpu_hal::vulkan::Device,
        buffer: &HardwareBuffer,
        image: vk::Image,
        properties: &BufferProperties,
    ) -> vk::DeviceMemory {
        let requirements = unsafe { device.raw_device().get_image_memory_requirements(image) };
        let compatible_types = requirements.memory_type_bits & properties.memory_type_bits;
        let memory_type_index = unsafe { memory_type_index(device, compatible_types) };
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut import =
            vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(buffer.as_ptr().cast());
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(properties.allocation_size)
            .memory_type_index(memory_type_index)
            .push_next(&mut import)
            .push_next(&mut dedicated);
        let memory = unsafe {
            device
                .raw_device()
                .allocate_memory(&info, None)
                .expect("Vulkan failed to import the Monel AHardwareBuffer memory")
        };
        unsafe {
            device
                .raw_device()
                .bind_image_memory(image, memory, 0)
                .expect("Vulkan failed to bind the Monel AHardwareBuffer image");
        }
        memory
    }

    unsafe fn memory_type_index(device: &wgpu_hal::vulkan::Device, compatible_types: u32) -> u32 {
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
            .expect("Monel AHardwareBuffer has no device-local Vulkan memory type")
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
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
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
        source_rect: vello::kurbo::Rect,
        destination_rect: vello::kurbo::Rect,
    ) -> wgpu::Texture {
        let rect = |rect: vello::kurbo::Rect, label: &str| {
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
    bounds: vello::kurbo::Rect,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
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
            "Vello Gaussian blur requires at least one finite positive sigma"
        );
        assert!(
            edge_mode <= 2,
            "Vello Gaussian blur received an unknown edge mode"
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
                        .expect("Vello horizontal Gaussian radius exceeds wgpu limits"),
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
                    .expect("Vello vertical Gaussian radius exceeds wgpu limits"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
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

fn texture_binding(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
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

fn storage_texture_binding(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn buffer_binding(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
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

impl SvgFilterKernel {
    const WORKGROUP_SIZE: u32 = 8;

    fn new(device: &wgpu::Device) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Monel SVG filter"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: parameter_type,
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
    })
}

/// Writes a rendered scene into a surface that cannot be a storage texture.
///
/// WebGPU defines storage textures for a fixed set of formats, and
/// `rgb10a2unorm` is not one of them, so a wide gamut surface cannot be written
/// by the compute presenters. Draw it as a render attachment instead. The
/// fragment stage premultiplies exactly as those presenters do.
struct AttachmentPresenter {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl AttachmentPresenter {
    fn new(device: &wgpu::Device, label: &str, destination_format: wgpu::TextureFormat) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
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
            label: Some(label),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/present_attachment.wgsl").into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: destination_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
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
        _size: RenderSize,
    ) {
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Monel attachment presentation bind group"),
            layout: &self.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&source_view),
            }],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Monel attachment presentation encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Monel attachment presentation pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &destination_view,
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
    }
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
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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

    #[cfg(target_os = "macos")]
    use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFType};
    #[cfg(target_os = "macos")]
    use objc2_io_surface::{
        IOSurfaceLockOptions, IOSurfaceRef, kIOSurfaceBytesPerElement, kIOSurfaceHeight,
        kIOSurfacePixelFormat, kIOSurfaceWidth,
    };
    #[cfg(target_os = "macos")]
    use objc2_metal::{MTLOrigin, MTLPixelFormat, MTLRegion, MTLSize, MTLTexture};
    use vello::kurbo::{Point, Rect};
    use vello::peniko::Color;

    use super::RenderRuntime;
    #[cfg(target_os = "macos")]
    use crate::scene::{ExternalImageDraw, NativeImageDescriptor, Transform2d};
    use crate::{
        renderer::{PageTexture, RenderSize, readback_rgba8},
        scene::{NativeImageFormat, PageExtent, Rgba8, SceneSubmission, VelloScene},
    };

    #[test]
    fn a_trivial_frame_costs_less_than_the_frame_budget() {
        for preserve in [false, true] {
            trivial_frame_cost(preserve);
        }
    }

    fn trivial_frame_cost(preserve: bool) {
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(3024).expect("nonzero width"),
            height: NonZeroU32::new(1748).expect("nonzero height"),
        };
        let target = PageTexture::new(&runtime.device, size, Some("Monel frame cost target"));
        let mut timings = Vec::new();
        for _ in 0..30 {
            let mut scene = vello::Scene::new();
            scene.fill(
                vello::peniko::Fill::NonZero,
                vello::kurbo::Affine::IDENTITY,
                Color::from_rgb8(255, 138, 91),
                None,
                &Rect::new(10.0, 10.0, 40.0, 40.0),
            );
            let submission = SceneSubmission {
                scene,
                external_images: Vec::new(),
                filtered_images: Vec::new(),
                pattern_images: Vec::new(),
            };
            let started = std::time::Instant::now();
            runtime
                .render(&submission, &target, NativeImageFormat::Rgba8, preserve)
                .expect("frame render");
            timings.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        timings.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
        let median = timings[timings.len() / 2];
        println!(
            "trivial frame median {median:.2} ms over {} frames (preserve = {preserve})",
            timings.len()
        );
        println!(
            "  fastest {:.2} ms  slowest {:.2} ms",
            timings[0],
            timings[timings.len() - 1]
        );
        assert!(
            median < 16.67,
            "a frame drawing one small rectangle cost {median:.2} ms, which does not fit a 60 Hz budget"
        );
    }

    #[test]
    fn morphology_dilation_preserves_premultiplied_source_color() {
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let source = PageTexture::new(&runtime.device, size, Some("Monel morphology source"));
        let mut source_scene = vello::Scene::new();
        source_scene.fill(
            vello::peniko::Fill::NonZero,
            vello::kurbo::Affine::IDENTITY,
            Color::from_rgb8(255, 138, 91),
            None,
            &Rect::new(20.0, 20.0, 44.0, 44.0),
        );
        runtime
            .renderer
            .render(
                &runtime.device,
                &runtime.queue,
                &source_scene,
                &source,
                Color::from_rgba8(0, 0, 0, 0),
            )
            .expect("morphology source render");
        let filtered = runtime.svg_filter.apply(
            &runtime.device,
            &runtime.queue,
            source.texture(),
            source.texture(),
            size,
            super::SvgFilterSpec {
                kind: 5,
                mode: 2,
                vector: [7.0, 4.0, 0.0, 0.0],
            },
        );
        let filtered = PageTexture::from_imported(filtered, size);
        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &filtered);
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
        let source = PageTexture::new(&runtime.device, size, Some("Monel tile source"));
        let mut source_scene = vello::Scene::new();
        source_scene.fill(
            vello::peniko::Fill::NonZero,
            vello::kurbo::Affine::IDENTITY,
            Color::from_rgb8(118, 83, 230),
            None,
            &Rect::new(0.0, 0.0, 4.0, 4.0),
        );
        runtime
            .renderer
            .render(
                &runtime.device,
                &runtime.queue,
                &source_scene,
                &source,
                Color::from_rgba8(0, 0, 0, 0),
            )
            .expect("tile source render");
        let filtered = runtime.svg_filter.apply(
            &runtime.device,
            &runtime.queue,
            source.texture(),
            source.texture(),
            size,
            super::SvgFilterSpec {
                kind: 7,
                mode: 0,
                vector: [0.0, 0.0, 8.0, 8.0],
            },
        );
        let filtered = PageTexture::from_imported(filtered, size);
        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &filtered);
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
        let source = PageTexture::new(&runtime.device, source_size, Some("Monel FEImage source"));
        let mut source_scene = vello::Scene::new();
        source_scene.fill(
            vello::peniko::Fill::NonZero,
            vello::kurbo::Affine::IDENTITY,
            Color::from_rgb8(215, 55, 84),
            None,
            &Rect::new(0.0, 0.0, 8.0, 8.0),
        );
        runtime
            .renderer
            .render(
                &runtime.device,
                &runtime.queue,
                &source_scene,
                &source,
                Color::from_rgba8(0, 0, 0, 0),
            )
            .expect("FEImage source render");
        let result_size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let filtered = runtime.image_filter.apply(
            &runtime.device,
            &runtime.queue,
            source.texture(),
            result_size,
            Rect::new(0.0, 0.0, 8.0, 8.0),
            Rect::new(8.0, 8.0, 24.0, 24.0),
        );
        let filtered = PageTexture::from_imported(filtered, result_size);
        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &filtered);
        assert_eq!(&pixels[(16 * 32 + 16) * 4..][..4], &[215, 55, 84, 255]);
        assert_eq!(&pixels[(4 * 32 + 4) * 4..][..4], &[0, 0, 0, 0]);
    }

    #[test]
    fn turbulence_uses_the_webcore_random_sequence() {
        let mut seed = 1;
        let mut value = 0;
        for _ in 0..10_000 {
            value = super::TurbulenceKernel::random(&mut seed);
        }
        assert_eq!(value, 1_043_618_065);
    }

    #[test]
    fn zero_octave_fractal_noise_is_uniform_half_gray() {
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(4).expect("nonzero width"),
            height: NonZeroU32::new(4).expect("nonzero height"),
        };
        let filtered = runtime.turbulence.apply(
            &runtime.device,
            &runtime.queue,
            size,
            &super::TurbulenceSpec {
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
        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &filtered);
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
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(33).expect("nonzero width"),
            height: NonZeroU32::new(33).expect("nonzero height"),
        };
        let filtered = runtime.turbulence.apply(
            &runtime.device,
            &runtime.queue,
            size,
            &super::TurbulenceSpec {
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
        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &filtered);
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
        let source = PageTexture::new(&runtime.device, size, Some("Monel lighting source"));
        let mut source_scene = vello::Scene::new();
        source_scene.fill(
            vello::peniko::Fill::NonZero,
            vello::kurbo::Affine::IDENTITY,
            Color::WHITE,
            None,
            &Rect::new(0.0, 0.0, 16.0, 16.0),
        );
        runtime
            .renderer
            .render(
                &runtime.device,
                &runtime.queue,
                &source_scene,
                &source,
                Color::from_rgba8(0, 0, 0, 0),
            )
            .expect("lighting source render");
        for (light_type, light_position) in [(0, [0.0, 90.0, 0.0]), (1, [8.0, 8.0, 100.0])] {
            let filtered = runtime.lighting.apply(
                &runtime.device,
                &runtime.queue,
                source.texture(),
                size,
                &super::LightingSpec {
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
            let pixels = readback_rgba8(&runtime.device, &runtime.queue, &filtered);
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
        let target = PageTexture::new_bgra(&runtime.device, size, Some("Monel preservation test"));
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");

        let mut first = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("initial Vello render");

        let mut second = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                true,
            )
            .expect("incremental Vello render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
            size,
            Some("Monel premultiplied alpha preservation test"),
        );
        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let mut first = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("initial translucent render");

        let expected = [25, 50, 100, 128];
        let first_pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
        assert_eq!(&first_pixels[(8 * 16 + 8) * 4..][..4], &expected);

        let second = VelloScene::new(extent);
        runtime
            .render(
                &second.finish_submission(),
                &target,
                NativeImageFormat::Bgra8,
                true,
            )
            .expect("incremental translucent preservation");
        let second_pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
        assert_eq!(&second_pixels[(8 * 16 + 8) * 4..][..4], &expected);
    }

    #[test]
    fn renders_path_shadows_through_gpu_gaussian_filtering() {
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new_bgra(&runtime.device, size, Some("Monel shadow test"));
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("path shadow render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
            size,
            Some("Monel transform-independent shadow test"),
        );
        let extent = PageExtent::new(96.0, 64.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("transform-independent path shadow render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
            size,
            Some("Monel zero-blur rectangle shadow test"),
        );
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("zero-blur rectangle shadow render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
            size,
            Some("Monel zero-blur stroke shadow test"),
        );
        let mut scene = VelloScene::new(PageExtent::new(96.0, 64.0).expect("page extent"));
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("stroke shadow render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
        let target = PageTexture::new_bgra(&runtime.device, size, Some("Monel inset shadow test"));
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("inset shadow render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
            size,
            Some("Monel transparency composite test"),
        );
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("transparency composite render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
            size,
            Some("Monel transparency state restoration test"),
        );
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("transparency state restoration render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
            size,
            Some("Monel transformed copy composite test"),
        );
        let extent = PageExtent::new(128.0, 128.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgrx8,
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
                NativeImageFormat::Bgrx8,
                true,
            )
            .expect("transformed copy composite render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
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
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgrx8,
                false,
            )
            .expect("translated page tile render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
            size,
            Some("Monel bounded copy composite test"),
        );
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut first = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("initial copy target render");

        let mut second = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                true,
            )
            .expect("bounded copy render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            &runtime.device,
            size,
            Some("Monel retina tiled copy composite test"),
        );
        let extent = PageExtent::new(3024.0, 1024.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgrx8,
                false,
            )
            .expect("retina tiled copy composite render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
        let target = PageTexture::new_bgra(&runtime.device, size, Some("Monel plus-darker test"));
        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("plus-darker Vello render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
        assert_eq!(
            &pixels[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4],
            &[26, 77, 128, 255]
        );
    }

    #[cfg(target_os = "macos")]
    fn test_surface_with_pixels(
        width: NonZeroU32,
        height: NonZeroU32,
        pixel: impl Fn(u32, u32) -> [u8; 4],
    ) -> CFRetained<IOSurfaceRef> {
        let width_property = CFNumber::new_i64(i64::from(width.get()));
        let height_property = CFNumber::new_i64(i64::from(height.get()));
        let bytes_per_element_property = CFNumber::new_i64(4);
        let bgra_pixel_format_property = CFNumber::new_i32(i32::from_be_bytes(*b"BGRA"));
        let properties = CFDictionary::<CFType, CFType>::from_slices(
            &[
                unsafe { kIOSurfaceWidth }.as_ref(),
                unsafe { kIOSurfaceHeight }.as_ref(),
                unsafe { kIOSurfaceBytesPerElement }.as_ref(),
                unsafe { kIOSurfacePixelFormat }.as_ref(),
            ],
            &[
                width_property.as_ref(),
                height_property.as_ref(),
                bytes_per_element_property.as_ref(),
                bgra_pixel_format_property.as_ref(),
            ],
        );
        let surface = unsafe { IOSurfaceRef::new(properties.as_opaque()) }.expect("test IOSurface");
        assert_eq!(surface.bytes_per_element(), 4);
        assert_eq!(surface.pixel_format(), u32::from_be_bytes(*b"BGRA"));
        assert!(surface.alloc_size() >= surface.bytes_per_row() * height.get() as usize);
        assert_eq!(
            unsafe { surface.lock(IOSurfaceLockOptions(0), std::ptr::null_mut()) },
            0
        );
        let byte_length = surface.bytes_per_row() * height.get() as usize;
        let pixels = unsafe {
            std::slice::from_raw_parts_mut(
                surface.base_address().as_ptr().cast::<u8>(),
                byte_length,
            )
        };
        let first_pixel = pixel(0, 0);
        let bytes_per_row = surface.bytes_per_row();
        for y in 0..height.get() {
            for x in 0..width.get() {
                let offset = y as usize * bytes_per_row + x as usize * 4;
                pixels[offset..offset + 4].copy_from_slice(&pixel(x, y));
            }
        }
        assert_eq!(
            unsafe { surface.unlock(IOSurfaceLockOptions(0), std::ptr::null_mut()) },
            0
        );
        assert_eq!(
            unsafe { surface.lock(IOSurfaceLockOptions(0), std::ptr::null_mut()) },
            0
        );
        let retained_bytes = unsafe {
            std::slice::from_raw_parts(surface.base_address().as_ptr().cast::<u8>(), byte_length)
        };
        assert_eq!(&retained_bytes[..4], &first_pixel);
        assert_eq!(
            unsafe { surface.unlock(IOSurfaceLockOptions(0), std::ptr::null_mut()) },
            0
        );
        surface
    }

    #[cfg(target_os = "macos")]
    fn premultiplied_test_surface(
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> CFRetained<IOSurfaceRef> {
        test_surface_with_pixels(width, height, |x, y| {
            if x == 0 && y == 0 {
                [32, 64, 96, 128]
            } else {
                [0, 0, 0, 0]
            }
        })
    }

    #[cfg(target_os = "macos")]
    fn assert_imported_metal_pixel(imported: &PageTexture, width: NonZeroU32, height: NonZeroU32) {
        use wgpu_hal::api::Metal;

        let hal_texture =
            unsafe { imported.texture().as_hal::<Metal>() }.expect("imported Metal texture");
        let raw = hal_texture.raw_handle();
        assert_eq!(raw.pixelFormat(), MTLPixelFormat::BGRA8Unorm);
        assert_eq!(raw.width(), width.get() as usize);
        assert_eq!(raw.height(), height.get() as usize);
        let mut pixels = vec![0_u8; width.get() as usize * height.get() as usize * 4];
        let pointer =
            std::ptr::NonNull::new(pixels.as_mut_ptr().cast()).expect("test pixel buffer");
        unsafe {
            raw.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                pointer,
                width.get() as usize * 4,
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: width.get() as usize,
                        height: height.get() as usize,
                        depth: 1,
                    },
                },
                0,
            );
        }
        assert_eq!(&pixels[..4], &[32, 64, 96, 128]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn imported_iosurface_preserves_premultiplied_alpha() {
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let width = NonZeroU32::new(16).expect("nonzero width");
        let height = NonZeroU32::new(16).expect("nonzero height");
        let surface = premultiplied_test_surface(width, height);

        let imported = unsafe {
            runtime.import_iosurface(
                CFRetained::as_ptr(&surface).as_ptr(),
                width,
                height,
                NativeImageFormat::Bgra8,
            )
        };
        assert_imported_metal_pixel(&imported, width, height);
        let imported_pixels = readback_rgba8(&runtime.device, &runtime.queue, &imported);
        assert_eq!(&imported_pixels[..4], &[32, 64, 96, 128]);
        let rgba =
            runtime.create_rgba_texture(RenderSize { width, height }, "Monel IOSurface alpha test");
        runtime.bgra_to_rgba.convert(
            &runtime.device,
            &runtime.queue,
            imported.texture(),
            &rgba,
            imported.size(),
        );
        runtime
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("IOSurface conversion completion");
        let rgba = PageTexture::from_imported(rgba, RenderSize { width, height });
        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &rgba);
        assert_eq!(&pixels[..4], &[96, 64, 32, 128]);

        let mut scene =
            VelloScene::new(PageExtent::new(16.0, 16.0).expect("external image extent"));
        scene.set_fill_color(Rgba8 {
            red: 36,
            green: 27,
            blue: 60,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(0.0, 0.0, 16.0, 16.0));
        scene.draw_external_image(
            NativeImageDescriptor::from_bridge(
                CFRetained::as_ptr(&surface).as_ptr() as usize,
                width.get(),
                height.get(),
                2,
                0,
                0,
                0,
            ),
            ExternalImageDraw {
                destination: Rect::new(0.0, 0.0, 16.0, 16.0),
                image_transform: Transform2d::IDENTITY,
                interpolation_quality: 2,
                composite_operator: 2,
                blend_mode: 1,
            },
        );
        let target = PageTexture::new_bgra(
            &runtime.device,
            RenderSize { width, height },
            Some("Monel IOSurface Vello sampling test"),
        );
        runtime
            .render(
                &scene.finish_submission(),
                &target,
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("external image Vello render");
        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
        assert_eq!(&pixels[..4], &[62, 77, 114, 255]);
        assert_eq!(&pixels[8 * 4..8 * 4 + 4], &[60, 27, 36, 255]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn imported_iosurface_preserves_complete_previous_submission() {
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let width = NonZeroU32::new(16).expect("nonzero width");
        let height = NonZeroU32::new(16).expect("nonzero height");
        let surface = premultiplied_test_surface(width, height);
        let target = unsafe {
            runtime.import_iosurface(
                CFRetained::as_ptr(&surface).as_ptr(),
                width,
                height,
                NativeImageFormat::Bgra8,
            )
        };
        let extent = PageExtent::new(16.0, 16.0).expect("IOSurface page extent");

        let mut first = VelloScene::new(extent);
        first.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("initial imported IOSurface render");

        let mut second = VelloScene::new(extent);
        second.fill_rect_with_color(
            Rect::new(8.0, 8.0, 16.0, 16.0),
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
                NativeImageFormat::Bgra8,
                true,
            )
            .expect("incremental imported IOSurface render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
        assert_eq!(&pixels[(2 * 16 + 2) * 4..][..4], &[30, 20, 180, 255]);
        assert_eq!(&pixels[(12 * 16 + 12) * 4..][..4], &[210, 80, 10, 255]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn bgra_copy_replaces_transparent_pixels_without_touching_pixels_outside_destination() {
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let width = NonZeroU32::new(16).expect("nonzero width");
        let height = NonZeroU32::new(16).expect("nonzero height");
        let source_surface = test_surface_with_pixels(width, height, |x, _| {
            if x < 8 {
                [0, 0, 0, 0]
            } else {
                [20, 40, 200, 255]
            }
        });
        let target_surface = premultiplied_test_surface(width, height);
        let target = unsafe {
            runtime.import_iosurface(
                CFRetained::as_ptr(&target_surface).as_ptr(),
                width,
                height,
                NativeImageFormat::Bgra8,
            )
        };
        let extent = PageExtent::new(16.0, 16.0).expect("IOSurface page extent");

        let mut stale_target = VelloScene::new(extent);
        stale_target.fill_rect_with_color(
            Rect::new(0.0, 0.0, 16.0, 16.0),
            Rgba8 {
                red: 90,
                green: 60,
                blue: 30,
                alpha: 255,
            },
        );
        runtime
            .render(
                &stale_target.finish_submission(),
                &target,
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("stale target IOSurface render");

        let mut update = VelloScene::new(extent);
        update.draw_external_image(
            NativeImageDescriptor::from_bridge(
                CFRetained::as_ptr(&source_surface).as_ptr() as usize,
                width.get(),
                height.get(),
                2,
                0,
                0,
                0,
            ),
            ExternalImageDraw {
                destination: Rect::new(4.0, 4.0, 12.0, 12.0),
                image_transform: Transform2d {
                    a: 0.5,
                    b: 0.0,
                    c: 0.0,
                    d: 0.5,
                    e: 4.0,
                    f: 4.0,
                },
                interpolation_quality: 0,
                composite_operator: 1,
                blend_mode: 1,
            },
        );
        runtime
            .render(
                &update.finish_submission(),
                &target,
                NativeImageFormat::Bgra8,
                true,
            )
            .expect("BGRA copy render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
        assert_eq!(&pixels[(2 * 16 + 2) * 4..][..4], &[30, 60, 90, 255]);
        assert_eq!(&pixels[(8 * 16 + 5) * 4..][..4], &[0, 0, 0, 0]);
        assert_eq!(&pixels[(8 * 16 + 10) * 4..][..4], &[20, 40, 200, 255]);
        assert_eq!(&pixels[(14 * 16 + 14) * 4..][..4], &[30, 60, 90, 255]);
    }

    #[cfg(target_os = "macos")]
    fn render_retina_copy_forward_source(
        runtime: &mut RenderRuntime,
        target: &PageTexture,
        extent: PageExtent,
    ) {
        let mut scene = VelloScene::new(extent);
        for (rect, color) in [
            (
                Rect::new(0.0, 0.0, 3024.0, 1536.0),
                Rgba8 {
                    red: 248,
                    green: 249,
                    blue: 250,
                    alpha: 255,
                },
            ),
            (
                Rect::new(2000.0, 0.0, 3024.0, 1536.0),
                Rgba8 {
                    red: 52,
                    green: 168,
                    blue: 83,
                    alpha: 255,
                },
            ),
            (
                Rect::new(0.0, 1100.0, 3024.0, 1536.0),
                Rgba8 {
                    red: 251,
                    green: 188,
                    blue: 4,
                    alpha: 255,
                },
            ),
        ] {
            scene.fill_rect_with_color(rect, color);
        }
        runtime
            .render(
                &scene.finish_submission(),
                target,
                NativeImageFormat::Bgrx8,
                false,
            )
            .expect("source IOSurface render");
    }

    #[cfg(target_os = "macos")]
    fn render_retina_copy_forward_update(
        runtime: &mut RenderRuntime,
        target: &PageTexture,
        source_handle: usize,
        size: RenderSize,
        extent: PageExtent,
        preserve_contents: bool,
    ) {
        let mut scene = VelloScene::new(extent);
        scene.scale(2.0, 2.0);
        scene.draw_external_image(
            NativeImageDescriptor::from_bridge(
                source_handle,
                size.width.get(),
                size.height.get(),
                1,
                0,
                0,
                0,
            ),
            ExternalImageDraw {
                destination: Rect::new(0.0, 0.0, 1512.0, 768.0),
                image_transform: Transform2d {
                    a: 0.5,
                    b: 0.0,
                    c: 0.0,
                    d: 0.5,
                    e: 0.0,
                    f: 0.0,
                },
                interpolation_quality: 2,
                composite_operator: 1,
                blend_mode: 1,
            },
        );
        scene.clip_rect(Rect::new(164.0, 0.0, 816.0, 768.0));
        scene.fill_rect_with_color(
            Rect::new(164.0, 149.0, 816.0, 363.0),
            Rgba8 {
                red: 66,
                green: 133,
                blue: 244,
                alpha: 255,
            },
        );
        runtime
            .render(
                &scene.take_submission_scene().finish_submission(),
                target,
                NativeImageFormat::Bgrx8,
                preserve_contents,
            )
            .expect("copy-forward IOSurface render");
    }

    #[cfg(target_os = "macos")]
    fn assert_retina_copy_forward_pixels(runtime: &RenderRuntime, target: &PageTexture) {
        let pixels = readback_rgba8(&runtime.device, &runtime.queue, target);
        assert_eq!(
            &pixels[(100 * 3024 + 100) * 4..][..4],
            &[250, 249, 248, 255]
        );
        assert_eq!(&pixels[(500 * 3024 + 2500) * 4..][..4], &[83, 168, 52, 255]);
        assert_eq!(&pixels[(1300 * 3024 + 100) * 4..][..4], &[4, 188, 251, 255]);
        assert_eq!(
            &pixels[(500 * 3024 + 1000) * 4..][..4],
            &[244, 133, 66, 255]
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn retina_imported_iosurface_copy_forward_covers_the_complete_backing_store() {
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let width = NonZeroU32::new(3024).expect("nonzero width");
        let height = NonZeroU32::new(1536).expect("nonzero height");
        let source_surface = premultiplied_test_surface(width, height);
        let target_surface = premultiplied_test_surface(width, height);
        let source = unsafe {
            runtime.import_iosurface(
                CFRetained::as_ptr(&source_surface).as_ptr(),
                width,
                height,
                NativeImageFormat::Bgrx8,
            )
        };
        let target = unsafe {
            runtime.import_iosurface(
                CFRetained::as_ptr(&target_surface).as_ptr(),
                width,
                height,
                NativeImageFormat::Bgrx8,
            )
        };
        let size = RenderSize { width, height };
        let physical_extent = PageExtent::new(3024.0, 1536.0).expect("physical page extent");
        render_retina_copy_forward_source(&mut runtime, &source, physical_extent);

        let mut stale_target_scene = VelloScene::new(physical_extent);
        stale_target_scene.fill_rect_with_color(
            Rect::new(0.0, 0.0, 3024.0, 1536.0),
            Rgba8 {
                red: 255,
                green: 47,
                blue: 146,
                alpha: 255,
            },
        );
        runtime
            .render(
                &stale_target_scene.finish_submission(),
                &target,
                NativeImageFormat::Bgrx8,
                false,
            )
            .expect("stale target IOSurface render");

        render_retina_copy_forward_update(
            &mut runtime,
            &target,
            CFRetained::as_ptr(&source_surface).as_ptr() as usize,
            size,
            physical_extent,
            true,
        );
        assert_retina_copy_forward_pixels(&runtime, &target);

        let cold_target_surface = premultiplied_test_surface(width, height);
        let cold_target = unsafe {
            runtime.import_iosurface(
                CFRetained::as_ptr(&cold_target_surface).as_ptr(),
                width,
                height,
                NativeImageFormat::Bgrx8,
            )
        };
        render_retina_copy_forward_update(
            &mut runtime,
            &cold_target,
            CFRetained::as_ptr(&source_surface).as_ptr() as usize,
            size,
            physical_extent,
            false,
        );
        assert_retina_copy_forward_pixels(&runtime, &cold_target);
    }

    #[test]
    fn graphics_color_matrix_filters_a_complete_transparency_group() {
        let mut runtime = RenderRuntime::new().expect("real Monel render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(32).expect("nonzero width"),
            height: NonZeroU32::new(32).expect("nonzero height"),
        };
        let target =
            PageTexture::new_bgra(&runtime.device, size, Some("Monel color matrix style test"));
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("color matrix style render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
            PageTexture::new_bgra(&runtime.device, size, Some("Monel luminance mask test"));
        let extent = PageExtent::new(16.0, 16.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("luminance mask source render");
        runtime
            .convert_to_luminance_mask(&target, NativeImageFormat::Bgra8)
            .expect("GPU luminance mask conversion");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
        let target =
            PageTexture::new_bgra(&runtime.device, size, Some("Monel component transfer test"));
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("component transfer render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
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
        let target =
            PageTexture::new_bgra(&runtime.device, size, Some("Monel drop shadow filter test"));
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
                NativeImageFormat::Bgra8,
                false,
            )
            .expect("drop shadow filter render");

        let pixels = readback_rgba8(&runtime.device, &runtime.queue, &target);
        assert_eq!(
            &pixels[(20 * 64 + 20) * 4..(20 * 64 + 20) * 4 + 4],
            &[240, 160, 20, 255]
        );
        let shadow = &pixels[(26 * 64 + 36) * 4..(26 * 64 + 36) * 4 + 4];
        assert!(shadow[2] > 0);
        assert!(shadow[3] > 0);
    }
}
