//! GPU-only Vello page rasterization.

use std::{
    num::{NonZeroU32, NonZeroUsize},
    sync::Arc,
};

use vello::{
    AaConfig, AaSupport, RenderParams, Renderer, RendererOptions, Scene,
    kurbo::Affine,
    peniko::{Blob, Color, ImageAlphaType, ImageData, ImageFormat, color::palette},
};

/// Nonempty physical texture dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderSize {
    /// Width in physical pixels.
    pub width: NonZeroU32,
    /// Height in physical pixels.
    pub height: NonZeroU32,
}

/// A texture created with the exact usage and format Vello requires.
pub struct PageTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: RenderSize,
}

impl PageTexture {
    /// Allocates an RGBA8 GPU render target. No CPU image transport is
    /// involved.
    pub fn new(device: &wgpu::Device, size: RenderSize, label: Option<&str>) -> Self {
        Self::new_with_format(device, size, label, wgpu::TextureFormat::Rgba8Unorm)
    }

    #[cfg(test)]
    pub(crate) fn new_bgra(device: &wgpu::Device, size: RenderSize, label: Option<&str>) -> Self {
        Self::new_with_format(device, size, label, wgpu::TextureFormat::Bgra8Unorm)
    }

    fn new_with_format(
        device: &wgpu::Device,
        size: RenderSize,
        label: Option<&str>,
        format: wgpu::TextureFormat,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label,
            size: wgpu::Extent3d {
                width: size.width.get(),
                height: size.height.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            size,
        }
    }

    /// Wraps a platform texture imported into the same wgpu device.
    pub fn from_imported(texture: wgpu::Texture, size: RenderSize) -> Self {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            size,
        }
    }

    /// Returns the GPU texture for native external-frame export.
    pub const fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Transfers the owned GPU texture into a retained Vello image override.
    pub(crate) fn into_texture(self) -> wgpu::Texture {
        self.texture
    }

    /// Returns the physical dimensions.
    pub const fn size(&self) -> RenderSize {
        self.size
    }
}

/// Production page rasterizer. Construction always selects Vello's GPU
/// pipeline; a CPU renderer is not present.
pub struct PageRenderer {
    renderer: Renderer,
}

impl PageRenderer {
    /// Compiles the Vello 16-sample antialiasing pipeline for an existing shared
    /// Monel device.
    ///
    /// # Errors
    ///
    /// Returns Vello's exact shader or device initialization error.
    pub fn new(device: &wgpu::Device) -> Result<Self, vello::Error> {
        let renderer = Renderer::new(
            device,
            RendererOptions {
                use_cpu: false,
                antialiasing_support: AaSupport {
                    area: false,
                    msaa8: false,
                    msaa16: true,
                },
                num_init_threads: NonZeroUsize::new(1),
                pipeline_cache: None,
            },
        )?;
        Ok(Self { renderer })
    }

    /// Encodes and submits one Vello page scene to a GPU texture.
    ///
    /// # Errors
    ///
    /// Returns Vello's exact GPU recording or submission error.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        target: &PageTexture,
        base_color: Color,
    ) -> Result<(), vello::Error> {
        let size = target.size();
        self.renderer.render_to_texture(
            device,
            queue,
            scene,
            &target.view,
            &RenderParams {
                base_color,
                width: size.width.get(),
                height: size.height.get(),
                antialiasing_method: AaConfig::Msaa16,
            },
        )
    }

    /// Renders a scene over pixels captured from the current render target.
    ///
    /// The previous texture is registered only for this submission, so the
    /// renderer never retains frame-sized history between submissions.
    ///
    /// # Errors
    ///
    /// Returns Vello's exact GPU recording or submission error.
    ///
    /// # Panics
    ///
    /// Panics if Vello already associates the unique previous-frame image
    /// identity with a texture, or if it loses that association during the
    /// render submission.
    pub fn render_over_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        target: &PageTexture,
        previous_texture: wgpu::Texture,
        base_color: Color,
    ) -> Result<wgpu::Texture, vello::Error> {
        let previous_image = ImageData {
            data: Blob::new(Arc::new(Vec::<u8>::new())),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::AlphaPremultiplied,
            width: previous_texture.width(),
            height: previous_texture.height(),
        };
        let replaced_texture = self.renderer.override_image(
            &previous_image,
            Some(wgpu::TexelCopyTextureInfoBase {
                texture: previous_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            }),
        );
        assert!(
            replaced_texture.is_none(),
            "Vello previous-frame image identity was already registered"
        );
        let mut composed = Scene::new();
        composed.draw_image(&previous_image, Affine::IDENTITY);
        composed.append(scene, None);
        let result = self.render(device, queue, &composed, target, base_color);
        // Vello hands the texture back when the override is cleared. Return it
        // so a caller can keep it instead of allocating another one next frame.
        let released = self
            .renderer
            .override_image(&previous_image, None)
            .expect("Vello previous-frame image identity was not registered");
        result.map(|()| released.texture)
    }

    /// Binds a GPU texture to the image resource identity encoded in a scene.
    ///
    /// # Panics
    ///
    /// Panics when the resource identity already has an active override.
    pub fn override_image(&mut self, image: &ImageData, texture: wgpu::Texture) {
        assert!(
            self.renderer
                .override_image(
                    image,
                    Some(wgpu::TexelCopyTextureInfoBase {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    }),
                )
                .is_none(),
            "Vello external image resource was already overridden"
        );
    }

    /// Removes a GPU texture override after its scene submission.
    ///
    /// # Panics
    ///
    /// Panics when the resource identity has no active override.
    pub fn clear_image_override(&mut self, image: &ImageData) {
        assert!(
            self.renderer.override_image(image, None).is_some(),
            "Vello external image resource had no active override"
        );
    }

    /// Opaque white page background matching ordinary `WebCore` documents.
    pub const fn default_page_color() -> Color {
        palette::css::WHITE
    }
}

#[cfg(test)]
pub(crate) fn readback_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &PageTexture,
) -> Vec<u8> {
    const BYTES_PER_PIXEL: u32 = 4;
    let size = target.size();
    let width = size.width.get();
    let height = size.height.get();
    let unpadded_bytes_per_row = width * BYTES_PER_PIXEL;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Monel Vello test readback"),
        size: u64::from(padded_bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Monel Vello test readback encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: target.texture(),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        sender
            .send(result)
            .expect("Monel Vello readback receiver dropped");
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("Monel Vello GPU completion");
    receiver
        .recv()
        .expect("Monel Vello readback callback dropped")
        .expect("Monel Vello readback mapping");
    let mapped = slice.get_mapped_range();
    let mut pixels = vec![0_u8; (width * height * BYTES_PER_PIXEL) as usize];
    for row in 0..height as usize {
        let source_start = row * padded_bytes_per_row as usize;
        let source_end = source_start + unpadded_bytes_per_row as usize;
        let destination_start = row * unpadded_bytes_per_row as usize;
        let destination_end = destination_start + unpadded_bytes_per_row as usize;
        pixels[destination_start..destination_end]
            .copy_from_slice(&mapped[source_start..source_end]);
    }
    drop(mapped);
    buffer.unmap();
    pixels
}

#[cfg(test)]
mod tests {
    use std::{num::NonZeroU32, sync::Arc};

    use super::{PageRenderer, PageTexture, RenderSize, readback_rgba8};
    use crate::scene::{PageExtent, Rgba8, Transform2d, VelloScene};
    use vello::{
        Scene,
        kurbo::{Affine, Point, Rect},
        peniko::{
            BlendMode, Blob, Color, Compose, Fill, ImageAlphaType, ImageBrush, ImageData,
            ImageFormat, Mix,
        },
    };

    #[test]
    fn renders_a_scene_through_the_real_gpu_pipeline() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .expect("Monel Vello test requires a GPU adapter");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("Monel Vello test requires a GPU device");
        let size = RenderSize {
            width: NonZeroU32::new(1024).expect("nonzero width"),
            height: NonZeroU32::new(1024).expect("nonzero height"),
        };
        let extent = PageExtent::new(1024.0, 1024.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
        scene.scale(2.0, 2.0);
        scene.clip_rect(Rect::new(0.0, 0.0, 512.0, 512.0));
        scene.clip_rect(Rect::new(0.0, 0.0, 512.0, 512.0));
        scene.clip_rect(Rect::new(8.0, 8.0, 608.0, 408.0));
        scene.concatenate_transform(Transform2d {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 8.0,
            f: 8.0,
        });
        scene.set_fill_color(Rgba8 {
            red: 255,
            green: 255,
            blue: 255,
            alpha: 255,
        });
        scene.begin_path();
        scene.path_move_to(Point::new(20.0, 360.0));
        scene.path_line_to(Point::new(300.0, 20.0));
        scene.path_line_to(Point::new(580.0, 360.0));
        scene.path_close();
        scene.fill_path(false);
        scene.reset_clip();
        scene.set_transform(Transform2d::IDENTITY);
        scene.set_fill_color(Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(700.0, 700.0, 900.0, 900.0));
        scene.set_fill_color(Rgba8 {
            red: 0,
            green: 0,
            blue: 255,
            alpha: 255,
        });
        scene.set_composite_mode(2, 2);
        scene.fill_rect(Rect::new(750.0, 750.0, 850.0, 850.0));
        scene.set_composite_mode(8, 1);
        scene.fill_rect(Rect::new(775.0, 775.0, 825.0, 825.0));
        let scene = scene.take_submission_scene().finish();
        let target = PageTexture::new(&device, size, Some("Monel Vello test target"));
        let mut renderer = PageRenderer::new(&device).expect("Vello renderer");
        let previous = PageTexture::new(&device, size, Some("Monel Vello previous target"));
        renderer
            .render(
                &device,
                &queue,
                &vello::Scene::new(),
                &previous,
                vello::peniko::color::palette::css::BLACK,
            )
            .expect("initial Vello GPU render");
        renderer
            .render_over_texture(
                &device,
                &queue,
                &scene,
                &target,
                previous.texture,
                vello::peniko::color::palette::css::BLACK,
            )
            .expect("Vello GPU render");
        let pixels = readback_rgba8(&device, &queue, &target);
        let center = (400 * 1024 + 600) * 4;
        assert_eq!(&pixels[center..center + 4], &[255, 255, 255, 255]);
        let outside = (400 * 1024 + 100) * 4;
        assert_eq!(&pixels[outside..outside + 4], &[0, 0, 0, 255]);
        assert!(
            (328..=338).any(|x| {
                let red = pixels[(400 * 1024 + x) * 4];
                red > 0 && red < 255
            }),
            "Vello path edge was not 16-sample antialiased"
        );
        let red = (725 * 1024 + 725) * 4;
        assert_eq!(&pixels[red..red + 4], &[255, 0, 0, 255]);
        let multiplied = (760 * 1024 + 760) * 4;
        assert_eq!(&pixels[multiplied..multiplied + 4], &[0, 0, 0, 255]);
        let removed = (800 * 1024 + 800) * 4;
        assert_eq!(&pixels[removed..removed + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn image_mask_composition_uses_source_alpha() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .expect("Monel Vello test requires a GPU adapter");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("Monel Vello test requires a GPU device");
        let size = RenderSize {
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let target = PageTexture::new(&device, size, Some("Monel image-mask test target"));
        let bounds = Rect::new(0.0, 0.0, 64.0, 64.0);
        let mask = ImageData {
            data: Blob::new(Arc::new(vec![255, 255, 255, 255, 0, 0, 0, 0])),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::AlphaPremultiplied,
            width: 2,
            height: 1,
        };
        let mut scene = Scene::new();
        scene.push_layer(
            Fill::NonZero,
            BlendMode::default(),
            1.0,
            Affine::IDENTITY,
            &bounds,
        );
        scene.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::from_rgba8(255, 0, 0, 255),
            None,
            &bounds,
        );
        scene.push_layer(
            Fill::NonZero,
            BlendMode::new(Mix::Normal, Compose::DestIn),
            1.0,
            Affine::IDENTITY,
            &bounds,
        );
        scene.draw_image(
            &ImageBrush::new(mask),
            Affine::scale_non_uniform(32.0, 64.0),
        );
        scene.pop_layer();
        scene.pop_layer();

        let mut renderer = PageRenderer::new(&device).expect("Vello renderer");
        renderer
            .render(
                &device,
                &queue,
                &scene,
                &target,
                Color::from_rgba8(0, 0, 0, 0),
            )
            .expect("masked Vello render");
        let pixels = readback_rgba8(&device, &queue, &target);
        let opaque = &pixels[(32 * 64 + 16) * 4..][..4];
        assert_eq!(&opaque[..3], &[255, 0, 0]);
        assert!(opaque[3] >= 240);
        let transparent = &pixels[(32 * 64 + 48) * 4..][..4];
        assert!(transparent.iter().all(|component| *component <= 8));
    }
}
