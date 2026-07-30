//! GPU-only Vello page rasterization.

use std::num::{NonZeroU32, NonZeroUsize};

use vello::{
    AaConfig, AaSupport, RenderParams, Renderer, RendererOptions, Scene,
    peniko::{Color, color::palette},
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
            format: wgpu::TextureFormat::Rgba8Unorm,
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

    /// Returns the GPU texture for native external-frame export.
    pub const fn texture(&self) -> &wgpu::Texture {
        &self.texture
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
    /// Compiles the Vello area-antialiasing pipeline for an existing shared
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
                    area: true,
                    msaa8: false,
                    msaa16: false,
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
                antialiasing_method: AaConfig::Area,
            },
        )
    }

    /// Opaque white page background matching ordinary `WebCore` documents.
    pub const fn default_page_color() -> Color {
        palette::css::WHITE
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::{PageRenderer, PageTexture, RenderSize};
    use crate::scene::{PageExtent, Rgba8, VelloScene};
    use vello::kurbo::Rect;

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
            width: NonZeroU32::new(64).expect("nonzero width"),
            height: NonZeroU32::new(64).expect("nonzero height"),
        };
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
        scene.set_fill_color(Rgba8 {
            red: 12,
            green: 34,
            blue: 56,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(4.0, 4.0, 60.0, 60.0));
        let scene = scene.finish();
        let target = PageTexture::new(&device, size, Some("Monel Vello test target"));
        let mut renderer = PageRenderer::new(&device).expect("Vello renderer");
        renderer
            .render(
                &device,
                &queue,
                &scene,
                &target,
                PageRenderer::default_page_color(),
            )
            .expect("Vello GPU render");
        let pixels = readback_rgba8(&device, &queue, &target);
        let center = (32 * 64 + 32) * 4;
        assert_eq!(&pixels[center..center + 4], &[12, 34, 56, 255]);
    }

    fn readback_rgba8(device: &wgpu::Device, queue: &wgpu::Queue, target: &PageTexture) -> Vec<u8> {
        const BYTES_PER_PIXEL: u32 = 4;
        let size = target.size();
        let width = size.width.get();
        let height = size.height.get();
        let unpadded_bytes_per_row = width * BYTES_PER_PIXEL;
        let padded_bytes_per_row = unpadded_bytes_per_row
            .div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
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
}
