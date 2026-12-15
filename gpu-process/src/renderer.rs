//! GPU-only Cherenkov page texture and readback abstractions.

use std::num::NonZeroU32;

pub use kurbo::{Affine, BezPath, Point, Rect, RoundedRect, RoundedRectRadii, Vec2};

/// Nonempty physical texture dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RenderSize {
    /// Width in physical pixels.
    pub width: NonZeroU32,
    /// Height in physical pixels.
    pub height: NonZeroU32,
}

/// A GPU texture rendered or imported by the Monel Cherenkov backend.
#[derive(Clone)]
pub struct PageTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: RenderSize,
}

impl PageTexture {
    /// Allocates an RGBA8 GPU render target. No CPU image transport is
    /// involved.
    #[must_use]
    pub fn new(device: &wgpu::Device, size: RenderSize, label: Option<&str>) -> Self {
        Self::new_with_format(device, size, label, wgpu::TextureFormat::Rgba8Unorm)
    }

    /// Allocates a BGRA8 GPU render target for native surface tests.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_bgra(device: &wgpu::Device, size: RenderSize, label: Option<&str>) -> Self {
        Self::new_with_format(device, size, label, wgpu::TextureFormat::Bgra8Unorm)
    }

    /// Allocates a GPU render target with an explicit `wgpu::TextureFormat`.
    #[must_use]
    pub fn new_with_format(
        device: &wgpu::Device,
        size: RenderSize,
        label: Option<&str>,
        format: wgpu::TextureFormat,
    ) -> Self {
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        if matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba16Float
        ) || (format == wgpu::TextureFormat::Bgra8Unorm
            && device
                .features()
                .contains(wgpu::Features::BGRA8UNORM_STORAGE))
        {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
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
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            size,
        }
    }

    /// Wraps a platform texture imported into the same wgpu device.
    #[must_use]
    pub fn from_imported(texture: wgpu::Texture, size: RenderSize) -> Self {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            size,
        }
    }

    /// Returns the GPU texture for native external-frame export.
    #[must_use]
    pub const fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Returns the default 2D texture view.
    #[must_use]
    pub const fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Returns the underlying `wgpu::TextureFormat`.
    #[must_use]
    pub fn format(&self) -> wgpu::TextureFormat {
        self.texture.format()
    }

    /// Returns the physical dimensions.
    #[must_use]
    pub const fn size(&self) -> RenderSize {
        self.size
    }
}

fn readback_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &PageTexture,
    bytes_per_pixel: u32,
) -> Vec<u8> {
    let size = target.size();
    let width = size.width.get();
    let height = size.height.get();
    let unpadded_bytes_per_row = width * bytes_per_pixel;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Monel Cherenkov readback"),
        size: u64::from(padded_bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Monel Cherenkov readback encoder"),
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
            .expect("Monel Cherenkov readback receiver dropped");
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("Monel Cherenkov GPU completion");
    receiver
        .recv()
        .expect("Monel Cherenkov readback callback dropped")
        .expect("Monel Cherenkov readback mapping");
    let mapped = slice
        .get_mapped_range()
        .expect("Monel Cherenkov readback mapped range");
    let mut pixels = vec![0_u8; (width * height * bytes_per_pixel) as usize];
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

/// Reads back an 8-bit 4-channel texture (`Rgba8Unorm` or `Bgra8Unorm`) into
/// tightly packed bytes.
///
/// # Panics
///
/// Panics if GPU readback fails.
#[must_use]
pub fn readback_rgba8(device: &wgpu::Device, queue: &wgpu::Queue, target: &PageTexture) -> Vec<u8> {
    readback_bytes(device, queue, target, 4)
}

/// Reads back an `Rgba16Float` texture into unpacked `[f32; 4]` pixels.
///
/// # Panics
///
/// Panics if `target` is not `Rgba16Float` or GPU readback fails.
#[must_use]
pub fn readback_rgba16f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &PageTexture,
) -> Vec<[f32; 4]> {
    assert_eq!(
        target.format(),
        wgpu::TextureFormat::Rgba16Float,
        "readback_rgba16f requires an Rgba16Float texture"
    );
    let raw = readback_bytes(device, queue, target, 8);
    raw.as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| {
            [
                f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
                f16_bits_to_f32(u16::from_le_bytes([chunk[2], chunk[3]])),
                f16_bits_to_f32(u16::from_le_bytes([chunk[4], chunk[5]])),
                f16_bits_to_f32(u16::from_le_bytes([chunk[6], chunk[7]])),
            ]
        })
        .collect()
}

/// Reads back an `Rgb10a2Unorm` texture into unpacked `[r10, g10, b10, a2]`
/// integer channels (`0..=1023` for RGB, `0..=3` for alpha).
///
/// # Panics
///
/// Panics if `target` is not `Rgb10a2Unorm` or GPU readback fails.
#[must_use]
pub fn readback_rgb10a2(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &PageTexture,
) -> Vec<[u16; 4]> {
    assert_eq!(
        target.format(),
        wgpu::TextureFormat::Rgb10a2Unorm,
        "readback_rgb10a2 requires an Rgb10a2Unorm texture"
    );
    let raw = readback_bytes(device, queue, target, 4);
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| {
            let packed = u32::from_le_bytes(*chunk);
            let r = (packed & 0x3FF) as u16;
            let g = ((packed >> 10) & 0x3FF) as u16;
            let b = ((packed >> 20) & 0x3FF) as u16;
            let a = ((packed >> 30) & 0x3) as u16;
            [r, g, b, a]
        })
        .collect()
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127_u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        let e = exp + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use kurbo::{Point, Rect};

    use super::{PageTexture, RenderSize, readback_rgba8};
    use crate::{
        runtime::RenderRuntime,
        scene::{CherenkovScene, PageExtent, PixelFormat, Rgba8, Transform2d},
    };

    #[test]
    fn renders_a_scene_through_the_real_gpu_pipeline() {
        let runtime = RenderRuntime::new().expect("Monel Cherenkov render runtime");
        let size = RenderSize {
            width: NonZeroU32::new(1024).expect("nonzero width"),
            height: NonZeroU32::new(1024).expect("nonzero height"),
        };
        let extent = PageExtent::new(1024.0, 1024.0).expect("page extent");
        let target = PageTexture::new(runtime.device(), size, Some("Monel Cherenkov test target"));

        let mut base = CherenkovScene::new(extent);
        base.fill_rect_with_color(
            Rect::new(0.0, 0.0, 1024.0, 1024.0),
            Rgba8 {
                red: 0,
                green: 0,
                blue: 0,
                alpha: 255,
            },
        );
        runtime
            .render(
                &base.finish_submission(),
                &target,
                PixelFormat::Rgba8,
                false,
            )
            .expect("initial Cherenkov GPU render");

        let mut scene = CherenkovScene::new(extent);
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
        let submission = scene.take_submission_scene().finish_submission();
        runtime
            .render(&submission, &target, PixelFormat::Rgba8, true)
            .expect("Cherenkov GPU render");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let center = (400 * 1024 + 600) * 4;
        assert_eq!(&pixels[center..center + 4], &[255, 255, 255, 255]);
        let outside = (400 * 1024 + 100) * 4;
        assert_eq!(&pixels[outside..outside + 4], &[0, 0, 0, 255]);
        assert!(
            (328..=338).any(|x| {
                let red = pixels[(400 * 1024 + x) * 4];
                red > 0 && red < 255
            }),
            "Cherenkov path edge was not antialiased"
        );
        let red = (725 * 1024 + 725) * 4;
        assert_eq!(&pixels[red..red + 4], &[255, 0, 0, 255]);
        let multiplied = (760 * 1024 + 760) * 4;
        assert_eq!(&pixels[multiplied..multiplied + 4], &[0, 0, 0, 255]);
        let removed = (800 * 1024 + 800) * 4;
        assert_eq!(&pixels[removed..removed + 4], &[0, 0, 0, 0]);
    }
}
