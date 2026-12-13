//! End-to-end Phase B Cherenkov GPU integration tests:
//! - Retained `PageCompositor` layer tree (transforms, scroll, z-order, clips,
//!   opacity, atomic transaction validation)
//! - `filtrate::filters::GaussianBlur` layer filter and backdrop blur
//! - Zero-copy `ExternalFrame::rgb` and biplanar NV12 `ExternalFrame::yuv`
//!   hardware video composition
//! - `WebContentProcessId` crash recovery (`revoke_process`)
//! - HDR linear-light `Rgba16Float` extended-range preservation and
//!   `Rgb10a2Unorm` 10-bit BT.2100 PQ presentation
//! - Phase B semantic primitives (`RoundedRect` fill/stroke/clip, analytic
//!   `Shadow`, direct `GlyphRun` with TrueType font registration)

#![cfg(feature = "rendering")]

use std::num::{NonZeroU32, NonZeroU64};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use cherenkov::kurbo::{Affine, Rect, RoundedRect, RoundedRectRadii, Stroke, Vec2};
use cherenkov::{
    Color, Draw, FontSource, FrameRate, Glyph, GlyphRun, GlyphStyle, Picture, Readback, Shadow,
    Srgb, WorkingColor,
};
use cherenkov_gpu::interop::{FrameColor, OutputAlpha, OutputColor, RgbAlpha, SharedDevice};
use monel_gpu_process::compositor::{
    CompositorConfig, CompositorError, CompositorLayerId, CompositorTransaction, PageCompositor,
    WebContentProcessId,
};
use monel_gpu_process::renderer::{
    PageTexture, RenderSize, readback_rgb10a2, readback_rgba8, readback_rgba16f,
};
use monel_gpu_process::runtime::RenderRuntime;
use monel_gpu_process::scene::{
    CherenkovScene, ColorF32, ColorSpace, PageExtent, PixelFormat, PositionedGlyph, Rgba8,
};

const SYSTEM_TTF_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Geneva.ttf",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
];

/// Serializes Cherenkov `Engine<Gpu>` instances sharing one `SharedDevice`
/// across test threads so concurrent raw Vulkan queue submissions never violate
/// `VUID-vkQueueSubmit-queue-00064`.
fn gpu_session() -> MutexGuard<'static, ()> {
    static GPU_QUEUE_LOCK: Mutex<()> = Mutex::new(());
    GPU_QUEUE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn shared_device() -> SharedDevice {
    static DEVICE: OnceLock<SharedDevice> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            PageCompositor::create_shared_device().expect("open shared Vulkan device on Tesla T4")
        })
        .clone()
}

fn new_compositor(config: CompositorConfig) -> PageCompositor {
    PageCompositor::new(config, shared_device()).expect("create PageCompositor on SharedDevice")
}

fn new_runtime() -> RenderRuntime {
    RenderRuntime::with_shared_device(shared_device())
        .expect("create RenderRuntime on SharedDevice")
}

fn layer_id(raw: u64) -> CompositorLayerId {
    CompositorLayerId::new(NonZeroU64::new(raw).expect("non-zero test layer id"))
}

fn process_id(raw: u64) -> WebContentProcessId {
    WebContentProcessId::new(NonZeroU64::new(raw).expect("non-zero test process id"))
}

fn render_size(width: u32, height: u32) -> RenderSize {
    RenderSize {
        width: NonZeroU32::new(width).expect("non-zero test width"),
        height: NonZeroU32::new(height).expect("non-zero test height"),
    }
}

fn solid_rect_picture(rect: Rect, color: WorkingColor) -> Picture {
    Picture::record(|r| {
        r.fill(rect, color);
    })
}

fn pixel_at(readback: &Readback, x: u32, y: u32) -> [f32; 4] {
    let index = usize::try_from(y * readback.width + x).expect("pixel index fits usize");
    readback.pixels[index]
}

fn rgba8_pixel(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let offset = usize::try_from((y * width + x) * 4).expect("rgba8 offset fits usize");
    [
        pixels[offset],
        pixels[offset + 1],
        pixels[offset + 2],
        pixels[offset + 3],
    ]
}

fn upload_texture_2d(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    bytes_per_texel: u32,
    data: &[u8],
) -> wgpu::Texture {
    let (width, height) = size;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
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
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * bytes_per_texel),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    texture
}

fn create_present_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn readback_raw_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    bytes_per_pixel: u32,
) -> Vec<u8> {
    let size = texture.size();
    let unpadded_bytes_per_row = size.width * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
    let buffer_size = u64::from(padded_bytes_per_row) * u64::from(size.height);

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("phase-b-test-readback"),
        size: buffer_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("phase-b-test-readback-copy"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(size.height),
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .expect("map_async callback fired")
        .expect("staging buffer mapped");

    let mapped = slice
        .get_mapped_range()
        .expect("mapped staging buffer view");
    let row_bytes = usize::try_from(unpadded_bytes_per_row).expect("row bytes fit usize");
    let stride = usize::try_from(padded_bytes_per_row).expect("stride fits usize");
    let height = usize::try_from(size.height).expect("height fits usize");
    let mut output = Vec::with_capacity(row_bytes * height);
    for row in 0..height {
        let start = row * stride;
        output.extend_from_slice(&mapped[start..start + row_bytes]);
    }
    drop(mapped);
    staging.unmap();
    output
}

fn decode_f16(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let magnitude =
            f32::from(u16::try_from(frac).expect("10-bit mantissa fits u16")) * 2.0_f32.powi(-24);
        return if sign == 1 { -magnitude } else { magnitude };
    }
    if exp == 31 {
        let inf_or_nan = (sign << 31) | (0xff << 23) | (frac << 13);
        return f32::from_bits(inf_or_nan);
    }
    let f32_bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13);
    f32::from_bits(f32_bits)
}

fn readback_texture_rgba16f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Vec<[f32; 4]> {
    let bytes = readback_raw_texture(device, queue, texture, 8);
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| {
            let r = u16::from_le_bytes([chunk[0], chunk[1]]);
            let g = u16::from_le_bytes([chunk[2], chunk[3]]);
            let b = u16::from_le_bytes([chunk[4], chunk[5]]);
            let a = u16::from_le_bytes([chunk[6], chunk[7]]);
            [decode_f16(r), decode_f16(g), decode_f16(b), decode_f16(a)]
        })
        .collect()
}

fn readback_texture_rgb10a2(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Vec<[u16; 4]> {
    let bytes = readback_raw_texture(device, queue, texture, 4);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| {
            let packed = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let r = u16::try_from(packed & 0x3ff).expect("10-bit channel fits u16");
            let g = u16::try_from((packed >> 10) & 0x3ff).expect("10-bit channel fits u16");
            let b = u16::try_from((packed >> 20) & 0x3ff).expect("10-bit channel fits u16");
            let a = u16::try_from((packed >> 30) & 0x3).expect("2-bit alpha fits u16");
            [r, g, b, a]
        })
        .collect()
}

fn read_be_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_be_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Minimal TrueType `cmap` format-4 BMP lookup so glyph tests never rely on
/// hardcoded glyph indices.
fn lookup_ttf_glyph_id(font_bytes: &[u8], ch: char) -> u32 {
    let codepoint = u16::try_from(u32::from(ch)).expect("test character fits BMP");
    let num_tables = usize::from(read_be_u16(font_bytes, 4));
    let mut cmap_offset = None;
    for index in 0..num_tables {
        let record = 12 + index * 16;
        if &font_bytes[record..record + 4] == b"cmap" {
            cmap_offset = Some(usize::try_from(read_be_u32(font_bytes, record + 8)).expect("u32"));
            break;
        }
    }
    let cmap = cmap_offset.expect("TrueType font has cmap table");
    let subtable_count = usize::from(read_be_u16(font_bytes, cmap + 2));

    let mut format4 = None;
    for index in 0..subtable_count {
        let record = cmap + 4 + index * 8;
        let platform_id = read_be_u16(font_bytes, record);
        let encoding_id = read_be_u16(font_bytes, record + 2);
        let sub_offset = cmap + usize::try_from(read_be_u32(font_bytes, record + 4)).expect("u32");
        let format = read_be_u16(font_bytes, sub_offset);
        if format == 4 && ((platform_id == 3 && encoding_id == 1) || platform_id == 0) {
            format4 = Some(sub_offset);
            break;
        }
    }
    let sub = format4.expect("TrueType font has format-4 Unicode cmap subtable");
    let seg_count_x2 = usize::from(read_be_u16(font_bytes, sub + 6));
    let seg_count = seg_count_x2 / 2;
    let end_codes = sub + 14;
    let start_codes = end_codes + seg_count_x2 + 2;
    let id_deltas = start_codes + seg_count_x2;
    let id_range_offsets = id_deltas + seg_count_x2;

    for seg in 0..seg_count {
        let end_code = read_be_u16(font_bytes, end_codes + seg * 2);
        let start_code = read_be_u16(font_bytes, start_codes + seg * 2);
        if codepoint >= start_code && codepoint <= end_code {
            let delta = read_be_u16(font_bytes, id_deltas + seg * 2);
            let range_offset_pos = id_range_offsets + seg * 2;
            let range_offset = usize::from(read_be_u16(font_bytes, range_offset_pos));
            if range_offset == 0 {
                return u32::from(codepoint.wrapping_add(delta));
            }
            let glyph_index_pos =
                range_offset_pos + range_offset + 2 * usize::from(codepoint - start_code);
            let raw_glyph = read_be_u16(font_bytes, glyph_index_pos);
            if raw_glyph == 0 {
                return 0;
            }
            return u32::from(raw_glyph.wrapping_add(delta));
        }
    }
    0
}

#[test]
fn retained_layer_tree_updates_transform_scroll_order_clip_and_opacity_without_rebuilding_siblings()
{
    let _gpu = gpu_session();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(128, 128, 1.0).with_clear_color(WorkingColor::TRANSPARENT),
    );

    let proc_a = process_id(1);
    let bg_layer = layer_id(10);
    let scroll_container = layer_id(20);
    let fg_layer = layer_id(30);

    let blue = WorkingColor::new([0.0, 0.0, 1.0, 1.0]);
    let red = WorkingColor::new([1.0, 0.0, 0.0, 1.0]);

    let mut tx = CompositorTransaction::new();
    tx.create_layer(bg_layer, proc_a, None)
        .set_picture(
            bg_layer,
            solid_rect_picture(Rect::new(8.0, 8.0, 56.0, 56.0), blue),
        )
        .create_layer(scroll_container, proc_a, None)
        .set_clip_rect(scroll_container, Some(Rect::new(0.0, 0.0, 128.0, 128.0)))
        .create_layer(fg_layer, proc_a, Some(scroll_container))
        .set_transform(fg_layer, Affine::translate((16.0, 16.0)))
        .set_picture(
            fg_layer,
            solid_rect_picture(Rect::new(0.0, 0.0, 32.0, 32.0), red),
        );
    compositor.commit(tx).expect("commit initial retained tree");

    let frame1 = compositor
        .readback_working_pixels()
        .expect("render and readback frame 1");
    let overlap_f1 = pixel_at(&frame1, 24, 24);
    assert!(
        overlap_f1[0] > 0.95 && overlap_f1[2] < 0.05 && overlap_f1[3] > 0.95,
        "foreground red layer should cover (24,24) in frame 1, got {overlap_f1:?}"
    );
    let bg_only_f1 = pixel_at(&frame1, 10, 10);
    assert!(
        bg_only_f1[2] > 0.95 && bg_only_f1[0] < 0.05 && bg_only_f1[3] > 0.95,
        "background blue layer should be visible at (10,10) in frame 1, got {bg_only_f1:?}"
    );

    // Move foreground layer via transform + scroll_offset WITHOUT rebuilding
    // either bg_layer's or fg_layer's Picture, and verify partial scroll damage.
    // Effective position of fg_layer = translate(80, 72) - scroll_offset(16, 8) = (64, 64).
    let mut tx2 = CompositorTransaction::new();
    tx2.set_transform(fg_layer, Affine::translate((80.0, 72.0)))
        .set_scroll_offset(scroll_container, Vec2::new(16.0, 8.0));
    compositor
        .commit(tx2)
        .expect("commit transform and scroll update");

    let rendered_f2 = compositor.render_frame().expect("render frame 2");
    assert!(
        rendered_f2.stats.frame.is_some()
            && rendered_f2.stats.damaged_surface_pixels > 0
            && rendered_f2.stats.damaged_surface_pixels < 128 * 128,
        "partial transform/scroll update should damage a strict subset of the 128x128 surface, got {:?}",
        rendered_f2.stats
    );
    let frame2 = compositor
        .readback_working_pixels()
        .expect("readback frame 2");
    let uncovered_bg = pixel_at(&frame2, 24, 24);
    assert!(
        uncovered_bg[2] > 0.95 && uncovered_bg[0] < 0.05,
        "sibling blue layer should remain intact and uncovered at (24,24), got {uncovered_bg:?}"
    );
    let moved_fg = pixel_at(&frame2, 72, 72);
    assert!(
        moved_fg[0] > 0.95 && moved_fg[2] < 0.05,
        "foreground red layer should move to (72,72), got {moved_fg:?}"
    );

    // Reverse sibling order so bg_layer paints ABOVE scroll_container and test
    // opacity + rounded-rect clip on fg_layer.
    let mut tx3 = CompositorTransaction::new();
    tx3.set_scroll_offset(scroll_container, Vec2::ZERO)
        .set_transform(fg_layer, Affine::translate((16.0, 16.0)))
        .set_opacity(bg_layer, 0.5)
        .set_clip_rounded_rect(
            fg_layer,
            Some(RoundedRect::from_rect(
                Rect::new(0.0, 0.0, 32.0, 32.0),
                RoundedRectRadii::from_single_radius(12.0),
            )),
        )
        .set_children_order(None, vec![scroll_container, bg_layer]);
    compositor
        .commit(tx3)
        .expect("commit z-order, opacity, and rounded clip");

    let frame3 = compositor
        .readback_working_pixels()
        .expect("render and readback frame 3");
    // At (32, 32), semi-transparent blue (alpha 0.5) composites over opaque red ->
    // premultiplied linear blend: r ~ 0.5, b ~ 0.5, a ~ 1.0.
    let blended = pixel_at(&frame3, 32, 32);
    assert!(
        (blended[0] - 0.5).abs() < 0.05
            && (blended[2] - 0.5).abs() < 0.05
            && (blended[3] - 1.0).abs() < 0.05,
        "half-opacity blue over red at (32,32) should blend to (~0.5, 0, ~0.5, 1), got {blended:?}"
    );
    // At (17, 17) (1px inside fg_layer's top-left corner, outside the 12px corner radius),
    // fg_layer is clipped out so only 0.5-alpha blue contributes (red ~ 0.0, blue ~ 0.5).
    let clipped_corner = pixel_at(&frame3, 17, 17);
    assert!(
        clipped_corner[0] < 0.05 && (clipped_corner[2] - 0.5).abs() < 0.05,
        "rounded-rect clip should exclude fg_layer corner (17,17), got {clipped_corner:?}"
    );

    compositor.shutdown().expect("clean compositor shutdown");
}

#[test]
fn atomic_transaction_rejects_invalid_mutations_without_partial_state() {
    let _gpu = gpu_session();
    let compositor = new_compositor(CompositorConfig::sdr(64, 64));
    let proc_a = process_id(1);
    let root_child = layer_id(1);
    let nested_child = layer_id(2);
    let temp_layer = layer_id(3);

    let mut setup = CompositorTransaction::new();
    setup.create_layer(root_child, proc_a, None).create_layer(
        nested_child,
        proc_a,
        Some(root_child),
    );
    compositor.commit(setup).expect("create initial layers");
    assert_eq!(compositor.live_layer_count().expect("count"), 2);

    // First op creates temp_layer, second op introduces an invalid opacity ->
    // the entire transaction must fail atomically with zero partial mutation.
    let mut bad_tx = CompositorTransaction::new();
    bad_tx
        .create_layer(temp_layer, proc_a, None)
        .set_opacity(temp_layer, 1.5);
    assert!(matches!(
        compositor.commit(bad_tx),
        Err(CompositorError::InvalidParameter(_))
    ));
    assert_eq!(compositor.live_layer_count().expect("count unchanged"), 2);

    // Cycle detection: attaching root_child under its descendant nested_child must fail.
    let mut cycle_tx = CompositorTransaction::new();
    cycle_tx.set_children_order(Some(nested_child), vec![root_child]);
    assert!(matches!(
        compositor.commit(cycle_tx),
        Err(CompositorError::CycleDetected { .. })
    ));

    // Duplicate child in set_children_order must fail cleanly.
    let mut dup_tx = CompositorTransaction::new();
    dup_tx.set_children_order(None, vec![root_child, root_child]);
    assert!(matches!(
        compositor.commit(dup_tx),
        Err(CompositorError::DuplicateChildInOrder { .. })
    ));
}

#[test]
fn filtrate_gaussian_blur_and_backdrop_blur_on_tesla_t4() {
    let _gpu = gpu_session();
    // 1. Layer filter: filtrate::filters::GaussianBlur via engine.filter(...)
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(64, 64, 16.0).with_clear_color(WorkingColor::BLACK),
    );

    let proc_a = process_id(1);
    let box_layer = layer_id(1);

    let mut tx = CompositorTransaction::new();
    tx.create_layer(box_layer, proc_a, None)
        .set_picture(
            box_layer,
            solid_rect_picture(Rect::new(20.0, 20.0, 44.0, 44.0), WorkingColor::WHITE),
        )
        .set_blur_filter(box_layer, Some(4.0));
    compositor.commit(tx).expect("commit blurred layer");

    let blurred = compositor
        .readback_working_pixels()
        .expect("render blurred layer");
    let center = pixel_at(&blurred, 32, 32);
    let halo = pixel_at(&blurred, 16, 32);
    let far = pixel_at(&blurred, 1, 1);
    assert!(
        center[0] > 0.8 && center[1] > 0.8 && center[2] > 0.8,
        "blurred square center should stay bright, got {center:?}"
    );
    assert!(
        halo[0] > 0.05 && halo[0] < 0.7,
        "GaussianBlur(sigma=4.0) should spread light outside rect edge at (16,32), got {halo:?}"
    );
    assert!(
        far[0] < 0.02 && far[1] < 0.02 && far[2] < 0.02,
        "far corner should remain black, got {far:?}"
    );

    // Clearing the blur restores sharp edges cleanly.
    let mut clear_blur = CompositorTransaction::new();
    clear_blur.set_blur_filter(box_layer, None);
    compositor.commit(clear_blur).expect("clear blur filter");
    let sharp = compositor
        .readback_working_pixels()
        .expect("render sharp layer");
    let sharp_outside = pixel_at(&sharp, 16, 32);
    assert!(
        sharp_outside[0] < 0.01 && sharp_outside[1] < 0.01 && sharp_outside[2] < 0.01,
        "clearing blur should restore sharp edge outside rect, got {sharp_outside:?}"
    );

    // 2. Backdrop blur: Surface::backdrop_group + LayerEdit::backdrop preserving HDR range
    let bg_layer = layer_id(2);
    let glass_layer = layer_id(3);
    let split_bg = Picture::record(|r| {
        r.fill(
            Rect::new(0.0, 0.0, 32.0, 64.0),
            WorkingColor::new([8.0, 8.0, 8.0, 1.0]),
        );
        r.fill(
            Rect::new(32.0, 0.0, 64.0, 64.0),
            WorkingColor::new([0.25, 0.25, 0.25, 1.0]),
        );
    });

    let mut backdrop_tx = CompositorTransaction::new();
    backdrop_tx
        .remove_layer(box_layer)
        .create_layer(bg_layer, proc_a, None)
        .set_picture(bg_layer, split_bg)
        .create_layer(glass_layer, proc_a, None)
        .set_clip_rounded_rect(
            glass_layer,
            Some(RoundedRect::from_rect(
                Rect::new(8.0, 8.0, 56.0, 56.0),
                RoundedRectRadii::from_single_radius(6.0),
            )),
        )
        .set_backdrop_blur(glass_layer, Some(4.0));
    compositor
        .commit(backdrop_tx)
        .expect("commit backdrop blur layers");

    let backdrop = compositor
        .readback_working_pixels()
        .expect("render backdrop blur");
    let left_hdr = pixel_at(&backdrop, 16, 32);
    let right_dim = pixel_at(&backdrop, 48, 32);
    let seam = pixel_at(&backdrop, 32, 32);
    assert!(
        left_hdr[0] > 7.0 && left_hdr[1] > 7.0 && left_hdr[2] > 7.0,
        "backdrop blur should preserve extended HDR values on left side, got {left_hdr:?}"
    );
    assert!(
        (right_dim[0] - 0.25).abs() < 0.08,
        "right half of backdrop should remain near 0.25, got {right_dim:?}"
    );
    let expected_seam = f32::midpoint(8.0, 0.25);
    assert!(
        (seam[0] - expected_seam).abs() < 1.0 && (seam[1] - expected_seam).abs() < 1.0,
        "backdrop blur seam at (32,32) should blend toward ~{expected_seam}, got {seam:?}"
    );
}

#[test]
fn zero_copy_external_rgb_frame_composition() {
    let _gpu = gpu_session();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(64, 64, 1.0).with_clear_color(WorkingColor::TRANSPARENT),
    );

    let proc_video = process_id(2);
    let rgb_layer = layer_id(100);

    // 1. ExternalFrame::rgb (sRGB opaque green -> replaced with sRGB opaque red)
    let green_rgba: Vec<u8> = [0_u8, 255, 0, 255].repeat(64 * 64);
    let green_tex = upload_texture_2d(
        compositor.device(),
        compositor.queue(),
        "external-rgb-green",
        (64, 64),
        wgpu::TextureFormat::Rgba8Unorm,
        4,
        &green_rgba,
    );

    let mut tx_rgb = CompositorTransaction::new();
    tx_rgb
        .create_layer(rgb_layer, proc_video, None)
        .attach_external_rgb_frame(rgb_layer, green_tex, RgbAlpha::Opaque, FrameColor::SRGB);
    compositor
        .commit(tx_rgb)
        .expect("attach external RGB frame");

    let rb_green = compositor
        .readback_working_pixels()
        .expect("render external RGB green");
    let px_green = pixel_at(&rb_green, 32, 32);
    assert!(
        px_green[1] > 0.85 && px_green[0] < 0.25 && px_green[2] < 0.15 && px_green[3] > 0.99,
        "sRGB green external frame should decode to linear Display P3 green, got {px_green:?}"
    );

    // Replace RGB frame on the same layer to verify producer reuse.
    let red_rgba: Vec<u8> = [255_u8, 0, 0, 255].repeat(64 * 64);
    let red_tex = upload_texture_2d(
        compositor.device(),
        compositor.queue(),
        "external-rgb-red",
        (64, 64),
        wgpu::TextureFormat::Rgba8Unorm,
        4,
        &red_rgba,
    );
    let mut tx_rgb_swap = CompositorTransaction::new();
    tx_rgb_swap.attach_external_rgb_frame(rgb_layer, red_tex, RgbAlpha::Opaque, FrameColor::SRGB);
    compositor
        .commit(tx_rgb_swap)
        .expect("swap external RGB frame");

    let rb_red = compositor
        .readback_working_pixels()
        .expect("render external RGB red");
    let px_red = pixel_at(&rb_red, 32, 32);
    assert!(
        px_red[0] > 0.75 && px_red[1] < 0.1 && px_red[2] < 0.1 && px_red[3] > 0.99,
        "sRGB red external frame should decode to linear Display P3 red, got {px_red:?}"
    );
}

#[test]
fn zero_copy_nv12_yuv_video_frame_composition() {
    let _gpu = gpu_session();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(64, 64, 1.0).with_clear_color(WorkingColor::TRANSPARENT),
    );

    let proc_video = process_id(2);
    let yuv_layer = layer_id(200);

    // ExternalFrame::yuv (NV12: R8Uint Y + Rg8Uint UV, BT.709 studio range)
    // Left half: BT.709 reference white (Y=235, Cb=128, Cr=128).
    // Right half: BT.709 pure red (Y=63, Cb=102, Cr=240).
    let mut y_bytes = vec![0_u8; 64 * 64];
    for row in 0..64 {
        for col in 0..64 {
            y_bytes[row * 64 + col] = if col < 32 { 235 } else { 63 };
        }
    }
    let mut uv_bytes = vec![0_u8; 32 * 32 * 2];
    for row in 0..32 {
        for col in 0..32 {
            let base = (row * 32 + col) * 2;
            if col < 16 {
                uv_bytes[base] = 128;
                uv_bytes[base + 1] = 128;
            } else {
                uv_bytes[base] = 102;
                uv_bytes[base + 1] = 240;
            }
        }
    }

    let y_tex = upload_texture_2d(
        compositor.device(),
        compositor.queue(),
        "external-nv12-y",
        (64, 64),
        wgpu::TextureFormat::R8Uint,
        1,
        &y_bytes,
    );
    let uv_tex = upload_texture_2d(
        compositor.device(),
        compositor.queue(),
        "external-nv12-uv",
        (32, 32),
        wgpu::TextureFormat::Rg8Uint,
        2,
        &uv_bytes,
    );

    let mut tx_yuv = CompositorTransaction::new();
    tx_yuv
        .create_layer(yuv_layer, proc_video, None)
        .attach_external_yuv_frame(
            yuv_layer,
            y_tex,
            uv_tex,
            FrameColor::BT709_VIDEO,
            Some(FrameRate::FAST),
        );
    compositor
        .commit(tx_yuv)
        .expect("attach external NV12 YUV video frame");

    let rb_yuv = compositor
        .readback_working_pixels()
        .expect("render external NV12 YUV frame");
    let left_white = pixel_at(&rb_yuv, 12, 32);
    let right_red = pixel_at(&rb_yuv, 52, 32);
    assert!(
        (left_white[0] - 1.0).abs() < 0.05
            && (left_white[1] - 1.0).abs() < 0.05
            && (left_white[2] - 1.0).abs() < 0.05
            && (left_white[3] - 1.0).abs() < 0.02,
        "NV12 BT.709 white half should decode near [1,1,1,1], got {left_white:?}"
    );
    assert!(
        right_red[0] > 0.72
            && right_red[1] < 0.1
            && right_red[2] < 0.1
            && (right_red[3] - 1.0).abs() < 0.02,
        "NV12 BT.709 red half should decode to saturated red, got {right_red:?}"
    );
}

fn setup_multi_process_scene(
    compositor: &PageCompositor,
    crashed_proc: WebContentProcessId,
    surviving_proc: WebContentProcessId,
    survivor_layer: CompositorLayerId,
) {
    let green_rgba: Vec<u8> = [0_u8, 255, 0, 255].repeat(32 * 32);
    let green_tex = upload_texture_2d(
        compositor.device(),
        compositor.queue(),
        "crashed-proc-video",
        (32, 32),
        wgpu::TextureFormat::Rgba8Unorm,
        4,
        &green_rgba,
    );

    let mut tx = CompositorTransaction::new();
    tx.create_layer(layer_id(1), crashed_proc, None)
        .set_picture(
            layer_id(1),
            solid_rect_picture(
                Rect::new(0.0, 0.0, 32.0, 64.0),
                WorkingColor::new([1.0, 0.0, 0.0, 1.0]),
            ),
        )
        .create_layer(layer_id(2), crashed_proc, None)
        .set_transform(layer_id(2), Affine::translate((32.0, 0.0)))
        .attach_external_rgb_frame(layer_id(2), green_tex, RgbAlpha::Opaque, FrameColor::SRGB)
        .create_layer(survivor_layer, surviving_proc, None)
        .set_picture(
            survivor_layer,
            solid_rect_picture(
                Rect::new(32.0, 32.0, 64.0, 64.0),
                WorkingColor::new([0.0, 0.0, 1.0, 1.0]),
            ),
        );
    compositor
        .commit(tx)
        .expect("commit multi-process retained tree");
}

#[test]
fn process_crash_recovery_revokes_crashed_layers_and_producers_while_survivor_renders() {
    let _gpu = gpu_session();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(64, 64, 1.0).with_clear_color(WorkingColor::TRANSPARENT),
    );

    let crashed_proc = process_id(101);
    let surviving_proc = process_id(202);
    let survivor_layer = layer_id(3);
    setup_multi_process_scene(&compositor, crashed_proc, surviving_proc, survivor_layer);

    assert_eq!(compositor.live_layer_count().expect("live count"), 3);
    assert_eq!(
        compositor.process_layer_count(crashed_proc).expect("count"),
        2
    );
    assert_eq!(
        compositor
            .process_layer_count(surviving_proc)
            .expect("count"),
        1
    );

    let before_crash = compositor
        .readback_working_pixels()
        .expect("render before crash");
    assert!(pixel_at(&before_crash, 16, 32)[0] > 0.95);
    assert!(pixel_at(&before_crash, 48, 16)[1] > 0.85);
    assert!(pixel_at(&before_crash, 48, 48)[2] > 0.95);

    // Crash recovery: atomically revoke crashed_proc without tearing down GPU device.
    let report = compositor
        .revoke_process(crashed_proc)
        .expect("revoke crashed process");
    assert_eq!(report.process, crashed_proc);
    assert_eq!(report.removed_layers, 2);
    assert_eq!(report.retired_frame_producers, 1);
    assert_eq!(compositor.live_layer_count().expect("live count"), 1);
    assert_eq!(
        compositor.process_layer_count(crashed_proc).expect("count"),
        0
    );

    let after_crash = compositor
        .readback_working_pixels()
        .expect("render after crash recovery");
    let revoked_left = pixel_at(&after_crash, 16, 32);
    let revoked_video = pixel_at(&after_crash, 48, 16);
    let survivor_pixel = pixel_at(&after_crash, 48, 48);
    assert!(
        revoked_left[3] < 0.01 && revoked_video[3] < 0.01,
        "revoked process layers must disappear cleanly, got left={revoked_left:?} video={revoked_video:?}"
    );
    assert!(
        survivor_pixel[2] > 0.95 && survivor_pixel[3] > 0.95,
        "surviving process layer must keep rendering cleanly, got {survivor_pixel:?}"
    );

    // Surviving process continues mutating and rendering on the same GPU device.
    let mut survivor_update = CompositorTransaction::new();
    survivor_update.set_transform(survivor_layer, Affine::translate((-32.0, -32.0)));
    compositor
        .commit(survivor_update)
        .expect("survivor commit after peer crash");
    let after_move = compositor
        .readback_working_pixels()
        .expect("render survivor move");
    assert!(
        pixel_at(&after_move, 16, 16)[2] > 0.95,
        "surviving process layer should move to (16,16)"
    );
}

#[test]
fn hdr_linear_rgba16float_and_rgb10a2unorm_compositor_presentation() {
    let _gpu = gpu_session();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(64, 64, 16.0).with_clear_color(WorkingColor::BLACK),
    );

    let proc_hdr = process_id(7);
    let hdr_layer = layer_id(70);
    let hdr_picture = Picture::record(|r| {
        // Left half: SDR reference white (1.0 in linear Display P3).
        r.fill(
            Rect::new(0.0, 0.0, 32.0, 64.0),
            WorkingColor::new([1.0, 1.0, 1.0, 1.0]),
        );
        // Right half: Extended-range HDR highlight (3.5x SDR white).
        r.fill(
            Rect::new(32.0, 0.0, 64.0, 64.0),
            WorkingColor::new([3.5, 0.5, 0.25, 1.0]),
        );
    });

    let mut tx = CompositorTransaction::new();
    tx.create_layer(hdr_layer, proc_hdr, None)
        .set_picture(hdr_layer, hdr_picture);
    compositor.commit(tx).expect("commit HDR layer");

    // 1. Present into Rgba16Float with HDR headroom 16.0 -> values > 1.0 must survive unclamped.
    let f16_target = create_present_target(
        compositor.device(),
        "phase-b-hdr-rgba16f",
        64,
        64,
        wgpu::TextureFormat::Rgba16Float,
    );
    let stats = compositor
        .present_to_texture(
            &f16_target,
            Some(OutputColor::LinearDisplayP3),
            Some(OutputAlpha::Premultiplied),
            Some(16.0),
        )
        .expect("present to Rgba16Float");
    assert!(stats.frame.is_some());

    let f16_pixels = readback_texture_rgba16f(compositor.device(), compositor.queue(), &f16_target);
    let sdr_px = f16_pixels[32 * 64 + 16];
    let hdr_px = f16_pixels[32 * 64 + 48];
    assert!(
        (sdr_px[0] - 1.0).abs() < 0.02
            && (sdr_px[1] - 1.0).abs() < 0.02
            && (sdr_px[2] - 1.0).abs() < 0.02,
        "SDR white half should stay at ~1.0, got {sdr_px:?}"
    );
    // At headroom=16.0, extended-Reinhard shoulder maps 3.5 -> 1 + 15 * (2.5 / 17.5) ~= 3.143
    // while preserving the exact hue ratio (r:g:b = 3.5:0.5:0.25).
    assert!(
        hdr_px[0] > 3.0
            && hdr_px[0] < 3.6
            && (hdr_px[1] / hdr_px[0] - (0.5 / 3.5)).abs() < 0.02
            && (hdr_px[2] / hdr_px[0] - (0.25 / 3.5)).abs() < 0.02,
        "HDR Rgba16Float presentation must preserve extended range > 1.0 and hue ratio, got {hdr_px:?}"
    );

    // 2. Present the exact same HDR surface into 10-bit Rgb10a2Unorm (BT.2100 PQ)
    let pq_target = create_present_target(
        compositor.device(),
        "phase-b-hdr-rgb10a2-pq",
        64,
        64,
        wgpu::TextureFormat::Rgb10a2Unorm,
    );
    let _ = compositor
        .present_to_texture(
            &pq_target,
            Some(OutputColor::Bt2100Pq),
            Some(OutputAlpha::Opaque),
            Some(1000.0 / 203.0),
        )
        .expect("present to Rgb10a2Unorm BT.2100 PQ");

    let pq_pixels = readback_texture_rgb10a2(compositor.device(), compositor.queue(), &pq_target);
    let pq_white = pq_pixels[32 * 64 + 16];
    let pq_highlight = pq_pixels[32 * 64 + 48];
    assert_eq!(pq_white[3], 3, "opaque Rgb10a2Unorm alpha must be 3");
    assert_eq!(pq_highlight[3], 3, "opaque Rgb10a2Unorm alpha must be 3");
    // 203 nits in 10-bit PQ is ~594/1023; 3.5x (~710 nits) encodes strictly higher.
    assert!(
        pq_white[0] > 500 && pq_white[0] < 680,
        "SDR white (203 nits) in 10-bit PQ should be near ~594/1023, got {pq_white:?}"
    );
    assert!(
        pq_highlight[0] > pq_white[0] + 50,
        "HDR 3.5x red must encode strictly brighter than SDR white in 10-bit PQ: highlight={pq_highlight:?} vs white={pq_white:?}"
    );
}

#[test]
fn hdr_linear_rgba16float_and_rgb10a2unorm_render_runtime_shared_device() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let extent = PageExtent::new(32.0, 32.0).expect("valid extent");
    let mut scene = CherenkovScene::new(extent);
    scene.fill_rect_with_color_f32(
        Rect::new(0.0, 0.0, 32.0, 32.0),
        ColorF32 {
            r: 3.0,
            g: 0.4,
            b: 0.2,
            a: 1.0,
            space: ColorSpace::LinearDisplayP3,
        },
    );
    let submission = scene.finish_submission();

    let rt_f16 = PageTexture::new_with_format(
        runtime.device(),
        render_size(32, 32),
        Some("runtime-hdr-f16"),
        wgpu::TextureFormat::Rgba16Float,
    );
    runtime
        .render_with_color_space(
            &submission,
            &rt_f16,
            PixelFormat::Rgba16F,
            ColorSpace::LinearDisplayP3,
            16.0,
            false,
        )
        .expect("render HDR Rgba16F via RenderRuntime");
    let rt_f16_pixels = readback_rgba16f(runtime.device(), runtime.queue(), &rt_f16);
    let rt_center = rt_f16_pixels[16 * 32 + 16];
    assert!(
        rt_center[0] > 2.5
            && rt_center[0] < 3.1
            && (rt_center[1] / rt_center[0] - (0.4 / 3.0)).abs() < 0.02,
        "RenderRuntime Rgba16F must preserve >1.0 linear Display P3 values, got {rt_center:?}"
    );

    let rt_rgb10 = PageTexture::new_with_format(
        runtime.device(),
        render_size(32, 32),
        Some("runtime-hdr-rgb10"),
        wgpu::TextureFormat::Rgb10a2Unorm,
    );
    runtime
        .render_with_color_space(
            &submission,
            &rt_rgb10,
            PixelFormat::Rgb10,
            ColorSpace::DisplayP3,
            1.0,
            false,
        )
        .expect("render 10-bit Rgb10 via RenderRuntime");
    let rt_rgb10_pixels = readback_rgb10a2(runtime.device(), runtime.queue(), &rt_rgb10);
    let rt_10_center = rt_rgb10_pixels[16 * 32 + 16];
    assert!(
        rt_10_center[0] > 900 && rt_10_center[3] == 3,
        "RenderRuntime Rgb10a2Unorm should render saturated 10-bit red, got {rt_10_center:?}"
    );
}

#[test]
fn phase_b_rounded_rect_fill_stroke_clip_and_drop_shadow() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let extent = PageExtent::new(128.0, 128.0).expect("valid extent");
    let mut scene = CherenkovScene::new(extent);
    scene.fill_rect_with_color(
        Rect::new(0.0, 0.0, 128.0, 128.0),
        Rgba8 {
            red: 255,
            green: 255,
            blue: 255,
            alpha: 255,
        },
    );

    let card_rect = Rect::new(24.0, 24.0, 104.0, 104.0);
    let card_radii = RoundedRectRadii::from_single_radius(20.0);

    scene.draw_box_shadow(
        card_rect,
        card_radii,
        6.0,
        6.0,
        8.0,
        0.0,
        ColorF32::srgb(0.0, 0.0, 0.0, 0.8),
        false,
    );
    scene.set_fill_color_f32(ColorF32::srgb(0.1, 0.4, 0.9, 1.0));
    scene.fill_rounded_rect(card_rect, card_radii);
    scene.set_stroke_color_f32(ColorF32::srgb(0.95, 0.2, 0.1, 1.0));
    scene.stroke_rounded_rect(card_rect, card_radii, 4.0);

    scene.save();
    scene.clip_rounded_rect(
        Rect::new(40.0, 40.0, 88.0, 88.0),
        RoundedRectRadii::from_single_radius(16.0),
    );
    scene.fill_rect_with_color_f32(
        Rect::new(36.0, 36.0, 92.0, 92.0),
        ColorF32::srgb(0.1, 0.85, 0.2, 1.0),
    );
    scene.restore();

    let card_target = PageTexture::new(
        runtime.device(),
        render_size(128, 128),
        Some("phase-b-card"),
    );
    runtime
        .render(
            &scene.finish_submission(),
            &card_target,
            PixelFormat::Rgba8,
            false,
        )
        .expect("render rounded rect + shadow scene");
    let card_pixels = readback_rgba8(runtime.device(), runtime.queue(), &card_target);

    let inner_center = rgba8_pixel(&card_pixels, 128, 64, 64);
    assert!(
        inner_center[1] > 180 && inner_center[0] < 60 && inner_center[2] < 80,
        "center of rounded-rect clipped fill should be green, got {inner_center:?}"
    );
    let inner_clipped_corner = rgba8_pixel(&card_pixels, 128, 41, 41);
    assert!(
        inner_clipped_corner[2] > 180 && inner_clipped_corner[1] < 140,
        "pixel outside inner rounded-rect clip corner (41,41) should remain blue, got {inner_clipped_corner:?}"
    );
    let stroke_edge = rgba8_pixel(&card_pixels, 128, 64, 24);
    assert!(
        stroke_edge[0] > 180 && stroke_edge[2] < 80,
        "rounded-rect stroke at (64,24) should be red, got {stroke_edge:?}"
    );
    let shadow_sample = rgba8_pixel(&card_pixels, 128, 108, 64);
    assert_eq!(rgba8_pixel(&card_pixels, 128, 4, 4), [255, 255, 255, 255]);
    assert!(
        shadow_sample[0] < 240 && shadow_sample[1] < 240 && shadow_sample[2] < 240,
        "analytic drop shadow should darken offset pixel (108,64), got {shadow_sample:?}"
    );
}

#[test]
fn phase_b_analytic_inset_box_shadow() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let mut inset_scene = CherenkovScene::new(PageExtent::new(96.0, 96.0).expect("valid extent"));
    inset_scene.fill_rect_with_color(
        Rect::new(0.0, 0.0, 96.0, 96.0),
        Rgba8 {
            red: 255,
            green: 255,
            blue: 255,
            alpha: 255,
        },
    );
    inset_scene.draw_box_shadow(
        Rect::new(16.0, 16.0, 80.0, 80.0),
        RoundedRectRadii::from_single_radius(10.0),
        6.0,
        6.0,
        6.0,
        0.0,
        ColorF32::srgb(0.0, 0.0, 0.0, 0.85),
        true,
    );
    let inset_target = PageTexture::new(
        runtime.device(),
        render_size(96, 96),
        Some("phase-b-inset-shadow"),
    );
    runtime
        .render(
            &inset_scene.finish_submission(),
            &inset_target,
            PixelFormat::Rgba8,
            false,
        )
        .expect("render inset box shadow");
    let inset_pixels = readback_rgba8(runtime.device(), runtime.queue(), &inset_target);
    let inset_inside_edge = rgba8_pixel(&inset_pixels, 96, 20, 48);
    assert_eq!(
        rgba8_pixel(&inset_pixels, 96, 8, 48),
        [255, 255, 255, 255],
        "inset shadow must not bleed outside the rounded rect"
    );
    assert!(
        inset_inside_edge[0] < 220 && inset_inside_edge[1] < 220 && inset_inside_edge[2] < 220,
        "inset shadow must darken interior edge pixel (20,48), got {inset_inside_edge:?}"
    );
}

fn load_dejavu_sans_with_hi_glyphs() -> (Vec<u8>, u32, u32) {
    let font_path = SYSTEM_TTF_CANDIDATES
        .iter()
        .map(Path::new)
        .find(|path| path.exists())
        .unwrap_or_else(|| {
            panic!("expected a system TrueType test font in one of {SYSTEM_TTF_CANDIDATES:?}")
        });
    let font_bytes = std::fs::read(font_path)
        .unwrap_or_else(|error| panic!("read {}: {error}", font_path.display()));
    let glyph_h = lookup_ttf_glyph_id(&font_bytes, 'H');
    let glyph_i = lookup_ttf_glyph_id(&font_bytes, 'I');
    assert_ne!(
        glyph_h,
        0,
        "{} must map 'H' to a non-zero glyph id",
        font_path.display()
    );
    assert_ne!(
        glyph_i,
        0,
        "{} must map 'I' to a non-zero glyph id",
        font_path.display()
    );
    (font_bytes, glyph_h, glyph_i)
}

#[test]
fn phase_b_direct_glyph_run_on_render_runtime() {
    let _gpu = gpu_session();
    let (font_bytes, glyph_h, glyph_i) = load_dejavu_sans_with_hi_glyphs();
    let mut runtime = new_runtime();
    runtime
        .register_font(42, &font_bytes, 0)
        .expect("register DejaVuSans font on RenderRuntime");

    let mut text_scene = CherenkovScene::new(PageExtent::new(128.0, 64.0).expect("valid extent"));
    text_scene.fill_rect_with_color(
        Rect::new(0.0, 0.0, 128.0, 64.0),
        Rgba8 {
            red: 0,
            green: 0,
            blue: 0,
            alpha: 255,
        },
    );
    text_scene.set_fill_color_f32(ColorF32::srgb(1.0, 1.0, 1.0, 1.0));
    let glyphs = [
        PositionedGlyph {
            glyph_id: glyph_h,
            x: 16.0,
            y: 48.0,
        },
        PositionedGlyph {
            glyph_id: glyph_i,
            x: 60.0,
            y: 48.0,
        },
    ];
    text_scene.draw_glyph_run(42, 44.0, &glyphs, &[], 0.0, 0.0);

    let text_target = PageTexture::new(
        runtime.device(),
        render_size(128, 64),
        Some("phase-b-glyphs"),
    );
    runtime
        .render(
            &text_scene.finish_submission(),
            &text_target,
            PixelFormat::Rgba8,
            false,
        )
        .expect("render direct GlyphRun");
    let text_pixels = readback_rgba8(runtime.device(), runtime.queue(), &text_target);
    let lit_glyph_pixels = text_pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 180 && px[1] > 180 && px[2] > 180)
        .count();
    assert!(
        lit_glyph_pixels > 120,
        "direct GlyphRun should rasterize visible foreground glyph pixels, got {lit_glyph_pixels}"
    );
    assert_eq!(
        rgba8_pixel(&text_pixels, 128, 2, 2),
        [0, 0, 0, 255],
        "background corner must remain black"
    );
    runtime.unregister_font(42);
}

#[test]
fn phase_b_direct_glyph_run_and_shadow_on_retained_compositor() {
    let _gpu = gpu_session();
    let (font_bytes, glyph_h, glyph_i) = load_dejavu_sans_with_hi_glyphs();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(128, 64, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let cherenkov_font = compositor
        .register_font(1, FontSource::bytes(Arc::<[u8]>::from(font_bytes)))
        .expect("register font on PageCompositor");

    let text_layer = layer_id(900);
    let run = GlyphRun {
        font: cherenkov_font,
        size: 40.0,
        coords: Arc::from([]),
        glyphs: Arc::from([
            Glyph {
                id: glyph_h,
                x: 20.0,
                y: 46.0,
                transform: None,
            },
            Glyph {
                id: glyph_i,
                x: 64.0,
                y: 46.0,
                transform: None,
            },
        ]),
        style: GlyphStyle::Fill,
    };
    let semantic_picture = Picture::record(|r| {
        let pill = RoundedRect::from_rect(
            Rect::new(8.0, 8.0, 120.0, 56.0),
            RoundedRectRadii::from_single_radius(10.0),
        );
        r.shadow(
            pill,
            Shadow::new(4.0, WorkingColor::new([0.0, 0.2, 0.5, 0.8])).offset((2.0, 2.0)),
        );
        r.stroke(
            pill,
            Stroke::new(2.0),
            Color::<Srgb>::new([0.2, 0.6, 1.0, 1.0]).to_working(),
        );
        r.glyphs(run, WorkingColor::WHITE);
    });

    let mut tx = CompositorTransaction::new();
    tx.create_layer(text_layer, process_id(9), None)
        .set_picture(text_layer, semantic_picture);
    compositor
        .commit(tx)
        .expect("commit retained semantic Picture");

    let rb = compositor
        .readback_working_pixels()
        .expect("render retained semantic Picture");
    let bright_white_pixels = rb
        .pixels
        .iter()
        .filter(|px| px[0] > 0.8 && px[1] > 0.8 && px[2] > 0.8)
        .count();
    assert!(
        bright_white_pixels > 100,
        "retained PageCompositor GlyphRun should produce bright glyph pixels, got {bright_white_pixels}"
    );
    assert!(
        compositor.unregister_font(1).expect("unregister font"),
        "unregister_font should report font was present"
    );
}

/// Uploads a `width x height` NV12 (BT.709 studio-range) frame containing a
/// bright vertical bar at `bar_x..bar_x + bar_width` on a dark background.
fn upload_nv12_bar_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: (u32, u32),
    bar_x: u32,
    bar_width: u32,
    bar_ycbcr: (u8, u8, u8),
) -> (wgpu::Texture, wgpu::Texture) {
    let (width, height) = size;
    let bar_end = (bar_x + bar_width).min(width);
    let mut y_bytes = vec![16_u8; usize::try_from(width * height).expect("y size fits usize")];
    for row in 0..height {
        for col in bar_x..bar_end {
            let idx = usize::try_from(row * width + col).expect("y index fits usize");
            y_bytes[idx] = bar_ycbcr.0;
        }
    }
    let uv_w = width.div_ceil(2);
    let uv_h = height.div_ceil(2);
    let uv_bar_start = bar_x / 2;
    let uv_bar_end = bar_end.div_ceil(2).min(uv_w);
    let mut uv_bytes = vec![128_u8; usize::try_from(uv_w * uv_h * 2).expect("uv size fits usize")];
    for row in 0..uv_h {
        for col in uv_bar_start..uv_bar_end {
            let base = usize::try_from((row * uv_w + col) * 2).expect("uv index fits usize");
            uv_bytes[base] = bar_ycbcr.1;
            uv_bytes[base + 1] = bar_ycbcr.2;
        }
    }
    let y_tex = upload_texture_2d(
        device,
        queue,
        "nv12-moving-y",
        (width, height),
        wgpu::TextureFormat::R8Uint,
        1,
        &y_bytes,
    );
    let uv_tex = upload_texture_2d(
        device,
        queue,
        "nv12-moving-uv",
        (uv_w, uv_h),
        wgpu::TextureFormat::Rg8Uint,
        2,
        &uv_bytes,
    );
    (y_tex, uv_tex)
}

fn submit_nv12_bar(
    compositor: &PageCompositor,
    video_layer: CompositorLayerId,
    bar_x: u32,
    overlay_update: Option<(CompositorLayerId, Affine)>,
) {
    let (y_tex, uv_tex) = upload_nv12_bar_frame(
        compositor.device(),
        compositor.queue(),
        (96, 40),
        bar_x,
        10,
        (235, 128, 128),
    );
    let mut tx = CompositorTransaction::new();
    tx.attach_external_yuv_frame(
        video_layer,
        y_tex,
        uv_tex,
        FrameColor::BT709_VIDEO,
        Some(FrameRate::FAST),
    );
    if let Some((layer, transform)) = overlay_update {
        tx.set_transform(layer, transform);
    }
    compositor.commit(tx).expect("commit video frame");
}

#[test]
fn moving_nv12_video_playback_with_animated_overlay_and_pause_seek_resume() {
    let _gpu = gpu_session();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(96, 64, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let proc_page = process_id(30);
    let video_layer = layer_id(300);
    let overlay_scroll = layer_id(301);
    let overlay_badge = layer_id(302);

    let mut init_tx = CompositorTransaction::new();
    init_tx
        .create_layer(video_layer, proc_page, None)
        .create_layer(overlay_scroll, proc_page, None)
        .set_clip_rect(overlay_scroll, Some(Rect::new(0.0, 44.0, 96.0, 64.0)))
        .create_layer(overlay_badge, proc_page, Some(overlay_scroll))
        .set_picture(
            overlay_badge,
            solid_rect_picture(
                Rect::new(0.0, 46.0, 12.0, 60.0),
                WorkingColor::new([0.0, 0.2, 1.0, 1.0]),
            ),
        );
    compositor.commit(init_tx).expect("commit video + overlay");

    // 5 distinct moving NV12 frames + simultaneous animated overlay transform.
    let bar_positions: [u32; 5] = [6, 20, 34, 48, 62];
    let mut signatures: Vec<[u32; 5]> = Vec::with_capacity(5);
    for (step, &bar_x) in bar_positions.iter().enumerate() {
        let overlay_x = f64::from(u32::try_from(step).expect("step fits u32") * 14 + 4);
        submit_nv12_bar(
            &compositor,
            video_layer,
            bar_x,
            Some((overlay_badge, Affine::translate((overlay_x, 0.0)))),
        );
        let rb = compositor
            .readback_working_pixels()
            .expect("readback moving frame");
        let lit_bar = pixel_at(&rb, bar_x + 5, 20);
        assert!(
            lit_bar[0] > 0.9 && lit_bar[1] > 0.9 && lit_bar[2] > 0.9,
            "frame {step}: moving NV12 bar at x={} should be bright, got {lit_bar:?}",
            bar_x + 5
        );
        if step > 0 {
            let prev_bar = pixel_at(&rb, bar_positions[step - 1] + 5, 20);
            assert!(
                prev_bar[0] < 0.05 && prev_bar[1] < 0.05,
                "frame {step}: previous bar position should be dark, got {prev_bar:?}"
            );
        }
        let badge_col = u32::try_from(step).expect("step fits u32") * 14 + 10;
        let badge_color = pixel_at(&rb, badge_col, 52);
        assert!(
            badge_color[2] > 0.9 && badge_color[0] < 0.05,
            "frame {step}: animated overlay badge should be blue at x={badge_col}, got {badge_color:?}"
        );
        let sig = bar_positions.map(|x| u32::from(pixel_at(&rb, x + 5, 20)[0] > 0.5));
        assert!(
            !signatures.contains(&sig),
            "intermediate frame {step} signature {sig:?} must be unique"
        );
        signatures.push(sig);
    }

    // Pause: hold video on frame 4 (bar_x = 62) while scrolling overlay left by 12px.
    let mut pause_tx = CompositorTransaction::new();
    pause_tx.set_scroll_offset(overlay_scroll, Vec2::new(12.0, 0.0));
    compositor.commit(pause_tx).expect("commit paused scroll");
    let rb_paused = compositor
        .readback_working_pixels()
        .expect("readback paused frame");
    assert!(pixel_at(&rb_paused, 67, 20)[0] > 0.9);
    assert!(pixel_at(&rb_paused, 54, 52)[2] > 0.9);

    // Seek backwards to frame 1 (bar_x = 20), then resume forward to frame 2 (bar_x = 34).
    submit_nv12_bar(&compositor, video_layer, bar_positions[1], None);
    let rb_seek = compositor
        .readback_working_pixels()
        .expect("readback seek frame");
    assert!(pixel_at(&rb_seek, 25, 20)[0] > 0.9);
    assert!(pixel_at(&rb_seek, 67, 20)[0] < 0.05);

    submit_nv12_bar(&compositor, video_layer, bar_positions[2], None);
    let rb_resume = compositor
        .readback_working_pixels()
        .expect("readback resume frame");
    assert!(pixel_at(&rb_resume, 39, 20)[0] > 0.9);
    assert!(pixel_at(&rb_resume, 25, 20)[0] < 0.05);
}

#[test]
fn mid_flight_video_process_crash_recovery_and_recreation() {
    let _gpu = gpu_session();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(64, 64, 1.0).with_clear_color(WorkingColor::TRANSPARENT),
    );
    let proc_chrome = process_id(40);
    let proc_video_v1 = process_id(41);
    let proc_video_v2 = process_id(42);

    let chrome_layer = layer_id(400);
    let video_v1_layer = layer_id(401);
    let video_v2_layer = layer_id(402);

    let (y1, uv1) = upload_nv12_bar_frame(
        compositor.device(),
        compositor.queue(),
        (64, 40),
        0,
        64,
        (63, 102, 240),
    );
    let mut tx1 = CompositorTransaction::new();
    tx1.create_layer(chrome_layer, proc_chrome, None)
        .set_picture(
            chrome_layer,
            solid_rect_picture(
                Rect::new(0.0, 0.0, 64.0, 20.0),
                WorkingColor::new([0.0, 0.0, 1.0, 1.0]),
            ),
        )
        .create_layer(video_v1_layer, proc_video_v1, None)
        .set_transform(video_v1_layer, Affine::translate((0.0, 24.0)))
        .attach_external_yuv_frame(
            video_v1_layer,
            y1,
            uv1,
            FrameColor::BT709_VIDEO,
            Some(FrameRate::FAST),
        );
    compositor.commit(tx1).expect("commit initial playback");
    let rb1 = compositor
        .readback_working_pixels()
        .expect("readback before crash");
    assert!(pixel_at(&rb1, 32, 10)[2] > 0.95);
    assert!(pixel_at(&rb1, 32, 44)[0] > 0.72);

    // Mid-playback crash of proc_video_v1.
    let report = compositor
        .revoke_process(proc_video_v1)
        .expect("revoke crashed video process");
    assert_eq!(report.removed_layers, 1);
    assert_eq!(report.retired_frame_producers, 1);

    let rb_crashed = compositor
        .readback_working_pixels()
        .expect("readback after crash");
    assert!(pixel_at(&rb_crashed, 32, 10)[2] > 0.95);
    assert!(pixel_at(&rb_crashed, 32, 44)[3] < 0.01);

    // Process recreation: spawn proc_video_v2 on the same compositor and resume NV12 playback.
    let (y2, uv2) = upload_nv12_bar_frame(
        compositor.device(),
        compositor.queue(),
        (64, 40),
        0,
        64,
        (235, 128, 128),
    );
    let mut tx2 = CompositorTransaction::new();
    tx2.create_layer(video_v2_layer, proc_video_v2, None)
        .set_transform(video_v2_layer, Affine::translate((0.0, 24.0)))
        .attach_external_yuv_frame(
            video_v2_layer,
            y2,
            uv2,
            FrameColor::BT709_VIDEO,
            Some(FrameRate::FAST),
        );
    compositor.commit(tx2).expect("commit recovered process");

    let rb_recovered = compositor
        .readback_working_pixels()
        .expect("readback recovered playback");
    assert!(pixel_at(&rb_recovered, 32, 10)[2] > 0.95);
    let recovered_video = pixel_at(&rb_recovered, 32, 44);
    assert!(
        recovered_video[0] > 0.9 && recovered_video[1] > 0.9 && recovered_video[2] > 0.9,
        "recreated video process should render fresh NV12 white frame, got {recovered_video:?}"
    );
}

#[test]
fn rapid_surface_resize_preserves_retained_layers_and_rejects_zero_dimensions() {
    let _gpu = gpu_session();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(64, 64, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let layer = layer_id(500);
    let mut tx = CompositorTransaction::new();
    tx.create_layer(layer, process_id(50), None).set_picture(
        layer,
        solid_rect_picture(
            Rect::new(4.0, 4.0, 40.0, 40.0),
            WorkingColor::new([0.0, 1.0, 0.0, 1.0]),
        ),
    );
    compositor.commit(tx).expect("commit retained green layer");

    assert!(matches!(
        compositor.resize(0, 64),
        Err(CompositorError::InvalidDimensions {
            width: 0,
            height: 64
        })
    ));
    assert!(matches!(
        compositor.resize(64, 0),
        Err(CompositorError::InvalidDimensions {
            width: 64,
            height: 0
        })
    ));

    for (width, height) in [(128, 96), (48, 80), (160, 120), (64, 64)] {
        compositor.resize(width, height).expect("resize surface");
        let rendered = compositor.render_frame().expect("render resized frame");
        assert_eq!(rendered.size, (width, height));
        assert_eq!(rendered.texture.width(), width);
        assert_eq!(rendered.texture.height(), height);

        let rb = compositor
            .readback_working_pixels()
            .expect("readback resized surface");
        assert_eq!((rb.width, rb.height), (width, height));
        let green = pixel_at(&rb, 20, 20);
        let corner = pixel_at(&rb, width - 2, height - 2);
        assert!(
            green[1] > 0.95 && green[0] < 0.05,
            "retained layer should survive resize to {width}x{height}, got {green:?}"
        );
        assert!(
            corner[0] < 0.02 && corner[1] < 0.02 && corner[2] < 0.02,
            "background corner should stay black at {width}x{height}, got {corner:?}"
        );
    }
}

#[test]
fn rapid_compositor_create_render_teardown_stress_cycles() {
    let _gpu = gpu_session();
    for cycle in 1_u64..=6 {
        let compositor = new_compositor(
            CompositorConfig::hdr_linear_f16(48, 48, 1.0).with_clear_color(WorkingColor::BLACK),
        );
        let id = layer_id(600 + cycle);
        let color = if cycle % 2 == 0 {
            WorkingColor::new([1.0, 0.0, 0.0, 1.0])
        } else {
            WorkingColor::new([0.0, 1.0, 0.0, 1.0])
        };
        let mut tx = CompositorTransaction::new();
        tx.create_layer(id, process_id(60 + cycle), None)
            .set_picture(
                id,
                solid_rect_picture(Rect::new(8.0, 8.0, 40.0, 40.0), color),
            );
        compositor.commit(tx).expect("commit cycle layer");

        let rb = compositor
            .readback_working_pixels()
            .expect("render cycle frame");
        let px = pixel_at(&rb, 24, 24);
        if cycle % 2 == 0 {
            assert!(px[0] > 0.95 && px[1] < 0.05, "cycle {cycle}: got {px:?}");
        } else {
            assert!(px[1] > 0.95 && px[0] < 0.05, "cycle {cycle}: got {px:?}");
        }

        if cycle % 2 == 0 {
            compositor.shutdown().expect("explicit compositor shutdown");
        } else {
            drop(compositor);
        }
    }
}
