//! Real Tesla T4 Vulkan GPU integration tests for GPU-only oversized canvas
//! and image-buffer tiling (`monel_gpu_process::tiled`).
//!
//! Verifies:
//! - Real oversized canvas exceeding the hardware `max_texture_dimension_2d`
//!   with lazy tile allocation and cross-boundary rendering
//! - Zero-seam continuity across 2x2 / 3x2 tile grids for diagonal stroked
//!   paths, linear gradients, analytic rounded rects + outer box shadows, and
//!   incremental `preserve_contents` retention across multiple submissions
//! - Cross-tile `clear_rect` and full-tile memory reclamation
//! - SDR (`Rgba8` / `Bgra8`) and HDR (`Rgba16F` linear Display P3) formats
//! - Zero-copy `mount_viewport_layers` into `PageCompositor` with viewport
//!   culling and scrolling updates
//! - Negative tests (zero dimensions, budget exhaustion without OOM/panic,
//!   out-of-bounds readback rejection)

#![cfg(feature = "rendering")]

use std::num::{NonZeroU32, NonZeroU64};
use std::sync::{Mutex, MutexGuard, OnceLock};

use cherenkov::kurbo::{BezPath, Point, Rect, RoundedRectRadii};
use cherenkov_gpu::interop::SharedDevice;
use monel_gpu_process::compositor::{
    CompositorConfig, CompositorLayerId, PageCompositor, WebContentProcessId,
};
use monel_gpu_process::renderer::{PageTexture, RenderSize, readback_rgba8};
use monel_gpu_process::runtime::{RenderRuntime, RenderRuntimeError};
use monel_gpu_process::scene::{
    CherenkovScene, ColorF32, ColorSpace, GradientDefinition, GradientGeometry, GradientStop,
    PageExtent, PixelFormat, PositionedGlyph, Rgba8, StrokeCap, StrokeJoin, Transform2d,
};
use monel_gpu_process::tiled::{
    TileCoord, TileRect, TiledCanvas, TiledCanvasConfig, TiledCanvasError, TiledDrawBatch,
};

fn shared_device() -> SharedDevice {
    static DEVICE: OnceLock<SharedDevice> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            PageCompositor::create_shared_device().expect("open shared Vulkan GPU device")
        })
        .clone()
}

fn gpu_session() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn new_runtime() -> RenderRuntime {
    RenderRuntime::with_shared_device(shared_device())
        .expect("create RenderRuntime on SharedDevice")
}

fn new_compositor(config: CompositorConfig) -> PageCompositor {
    PageCompositor::new(config, shared_device()).expect("create PageCompositor on SharedDevice")
}

fn layer_id(raw: u64) -> CompositorLayerId {
    CompositorLayerId::new(NonZeroU64::new(raw).expect("non-zero test layer id"))
}

fn process_id(raw: u64) -> WebContentProcessId {
    WebContentProcessId::new(NonZeroU64::new(raw).expect("non-zero test process id"))
}

fn render_size(width: u32, height: u32) -> RenderSize {
    RenderSize {
        width: NonZeroU32::new(width).expect("non-zero width"),
        height: NonZeroU32::new(height).expect("non-zero height"),
    }
}

fn rgba8_at(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let offset = usize::try_from((y * width + x) * 4).expect("rgba8 offset fits usize");
    [
        pixels[offset],
        pixels[offset + 1],
        pixels[offset + 2],
        pixels[offset + 3],
    ]
}

fn max_channel_diff(lhs: &[u8], rhs: &[u8]) -> u8 {
    assert_eq!(lhs.len(), rhs.len(), "pixel buffers must match in length");
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0)
}

fn render_reference_rgba8(
    runtime: &mut RenderRuntime,
    width: u32,
    height: u32,
    build: impl FnOnce(&mut CherenkovScene),
) -> Vec<u8> {
    let extent = PageExtent::new(f64::from(width), f64::from(height)).expect("valid extent");
    let mut scene = CherenkovScene::new(extent);
    build(&mut scene);
    let submission = scene.finish_submission();
    let target = PageTexture::new(
        runtime.device(),
        render_size(width, height),
        Some("tiled reference target"),
    );
    runtime
        .render(&submission, &target, PixelFormat::Rgba8, false)
        .expect("render untiled reference");
    readback_rgba8(runtime.device(), runtime.queue(), &target)
}

#[test]
fn oversized_canvas_exceeding_hardware_max_texture_dimension_renders_lazily_on_vulkan() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let max_dim = runtime.max_texture_dimension_2d();
    assert!(
        max_dim >= 4096,
        "expected real Vulkan GPU max_texture_dimension_2d >= 4096, got {max_dim}"
    );

    let canvas_width = max_dim + 1024;
    let canvas_height = 256;
    let config =
        TiledCanvasConfig::for_runtime(&runtime, canvas_width, canvas_height, PixelFormat::Rgba8);
    let mut canvas = TiledCanvas::new(&runtime, config).expect("create oversized tiled canvas");

    assert!(canvas.grid().is_tiled());
    assert!(canvas.grid().cols() >= 2);
    assert_eq!(canvas.grid().rows(), 1);
    assert_eq!(canvas.allocated_tile_count(), 0);
    assert_eq!(canvas.allocated_bytes(), 0);

    // Draw a rectangle strictly straddling the `x = max_dim` tile seam, plus a
    // second mark near the far right edge (`max_dim + 900`).
    let seam_color = Rgba8 {
        red: 40,
        green: 180,
        blue: 230,
        alpha: 255,
    };
    let seam_x0 = f64::from(max_dim - 64);
    let seam_x1 = f64::from(max_dim + 64);
    let far_x0 = f64::from(max_dim + 900);
    let far_x1 = f64::from(max_dim + 1000);

    let mut batch = TiledDrawBatch::new();
    batch
        .fill_rect_with_color(Rect::new(seam_x0, 32.0, seam_x1, 224.0), seam_color)
        .fill_rect_with_color(
            Rect::new(far_x0, 64.0, far_x1, 192.0),
            Rgba8 {
                red: 250,
                green: 80,
                blue: 20,
                alpha: 255,
            },
        );

    let rendered = canvas
        .render_batch(&mut runtime, &batch, false)
        .expect("render across hardware max_texture_dimension_2d seam");
    assert_eq!(
        rendered.len(),
        2,
        "lazy allocation must touch only the 2 tiles straddling x = max_dim, rendered {rendered:?}"
    );
    assert_eq!(canvas.allocated_tile_count(), 2);
    assert!(
        !canvas.is_tile_allocated(TileCoord::new(0, 0)),
        "untouched leading tile (0, 0) must remain unallocated"
    );

    // Read back a 160x256 window centered on x = max_dim and verify seamless pixels.
    let seam_window = TileRect::new(max_dim - 80, 0, 160, 256);
    let seam_pixels = canvas
        .readback_subrect(&runtime, seam_window)
        .expect("readback straddling max_texture_dimension_2d");
    assert_eq!(rgba8_at(&seam_pixels, 160, 79, 128), [40, 180, 230, 255]);
    assert_eq!(rgba8_at(&seam_pixels, 160, 80, 128), [40, 180, 230, 255]);
    assert_eq!(rgba8_at(&seam_pixels, 160, 4, 128), [0, 0, 0, 0]);
    assert_eq!(rgba8_at(&seam_pixels, 160, 155, 128), [0, 0, 0, 0]);

    // Verify far-right mark beyond max_dim.
    let far_pixels = canvas
        .readback_subrect(&runtime, TileRect::new(max_dim + 896, 60, 112, 140))
        .expect("readback far-right oversized region");
    assert_eq!(rgba8_at(&far_pixels, 112, 40, 60), [250, 80, 20, 255]);

    // Reading back an untouched region near x = 0 must return transparent zeros
    // without allocating tile (0, 0).
    let untouched = canvas
        .readback_subrect(&runtime, TileRect::new(0, 0, 64, 64))
        .expect("readback unallocated region");
    assert!(untouched.iter().all(|&b| b == 0));
    assert!(!canvas.is_tile_allocated(TileCoord::new(0, 0)));
}

#[test]
fn zero_seam_diagonal_stroked_path_across_four_tiles_matches_single_texture_reference() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let width = 640_u32;
    let height = 400_u32;
    let bg = Rgba8 {
        red: 18,
        green: 24,
        blue: 36,
        alpha: 255,
    };
    let stroke_color = Rgba8 {
        red: 245,
        green: 195,
        blue: 45,
        alpha: 255,
    };

    let mut path = BezPath::new();
    path.move_to(Point::new(32.0, 48.0));
    path.line_to(Point::new(256.0, 256.0));
    path.curve_to(
        Point::new(380.0, 140.0),
        Point::new(470.0, 360.0),
        Point::new(592.0, 352.0),
    );

    let reference = render_reference_rgba8(&mut runtime, width, height, |scene| {
        scene.fill_rect_with_color(Rect::new(0.0, 0.0, f64::from(width), f64::from(height)), bg);
        scene.set_stroke_color(stroke_color);
        scene.set_stroke_width(14.0);
        scene.set_line_cap(StrokeCap::Round);
        scene.set_line_join(StrokeJoin::Round);
        scene.begin_path();
        scene.path_move_to(Point::new(32.0, 48.0));
        scene.path_line_to(Point::new(256.0, 256.0));
        scene.path_curve_to(
            Point::new(380.0, 140.0),
            Point::new(470.0, 360.0),
            Point::new(592.0, 352.0),
        );
        scene.stroke_path();
    });

    let config = TiledCanvasConfig::sdr(width, height, 256);
    let mut canvas = TiledCanvas::new(&runtime, config).expect("create 3x2 tiled canvas");
    assert_eq!(canvas.grid().cols(), 3);
    assert_eq!(canvas.grid().rows(), 2);

    let mut batch = TiledDrawBatch::new();
    batch
        .fill_rect_with_color(Rect::new(0.0, 0.0, f64::from(width), f64::from(height)), bg)
        .set_stroke_color(stroke_color)
        .set_stroke_width(14.0)
        .set_line_cap(StrokeCap::Round)
        .set_line_join(StrokeJoin::Round)
        .stroke_path(path);

    canvas
        .render_batch(&mut runtime, &batch, false)
        .expect("render diagonal stroked path across 3x2 grid");

    let tiled = canvas
        .readback_subrect(&runtime, TileRect::new(0, 0, width, height))
        .expect("stitch full 640x400 readback");

    let diff = max_channel_diff(&tiled, &reference);
    assert!(
        diff <= 1,
        "diagonal stroked path across 4-tile junction diverged from untiled reference by {diff}"
    );
    // Confirm the stroke actually crossed the 4-tile intersection at (256, 256).
    assert_eq!(rgba8_at(&tiled, width, 255, 255), [245, 195, 45, 255]);
    assert_eq!(rgba8_at(&tiled, width, 256, 256), [245, 195, 45, 255]);
}

#[test]
fn zero_seam_linear_gradient_spanning_three_tiles_matches_reference() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let width = 640_u32;
    let height = 400_u32;

    let gradient = GradientDefinition {
        geometry: GradientGeometry::Linear {
            start: Point::new(16.0, 20.0),
            end: Point::new(624.0, 380.0),
        },
        spread_method: 0,
        alpha_premultiplied: false,
        stops: vec![
            GradientStop {
                offset: 0.0,
                components: [1.0, 0.1, 0.15, 1.0],
            },
            GradientStop {
                offset: 0.5,
                components: [0.15, 0.85, 0.35, 1.0],
            },
            GradientStop {
                offset: 1.0,
                components: [0.1, 0.3, 1.0, 1.0],
            },
        ],
    };

    let extent = PageExtent::new(f64::from(width), f64::from(height)).expect("valid extent");
    let mut scene = CherenkovScene::new(extent);
    scene.fill_gradient(
        Rect::new(0.0, 0.0, f64::from(width), f64::from(height)),
        gradient.clone(),
        Transform2d::IDENTITY,
    );
    let submission = scene.finish_submission();

    let reference_target = PageTexture::new(
        runtime.device(),
        render_size(width, height),
        Some("gradient reference target"),
    );
    runtime
        .render(&submission, &reference_target, PixelFormat::Rgba8, false)
        .expect("render reference gradient");
    let reference = readback_rgba8(runtime.device(), runtime.queue(), &reference_target);

    let config = TiledCanvasConfig::sdr(width, height, 256);
    let mut canvas = TiledCanvas::new(&runtime, config).expect("create 3x2 gradient canvas");
    let rendered = canvas
        .render_submission(&mut runtime, &submission, None, false)
        .expect("render SceneSubmission linear gradient across 3x2 tiles");
    assert_eq!(rendered.len(), 6);

    let tiled = canvas
        .readback_subrect(&runtime, TileRect::new(0, 0, width, height))
        .expect("stitch full gradient readback");

    let diff = max_channel_diff(&tiled, &reference);
    assert!(
        diff <= 1,
        "linear gradient spanning 3 tile columns diverged from reference by {diff}"
    );
    // Explicitly check monotonic continuity across vertical seams x=255..256 and x=511..512.
    for seam_x in [255_u32, 511_u32] {
        let left = rgba8_at(&tiled, width, seam_x, 200);
        let right = rgba8_at(&tiled, width, seam_x + 1, 200);
        for c in 0..4 {
            assert!(
                left[c].abs_diff(right[c]) <= 2,
                "gradient discontinuity at seam x={seam_x} channel {c}: left={left:?}, right={right:?}"
            );
        }
    }
}

#[test]
fn zero_seam_analytic_rounded_rect_and_box_shadow_straddling_tile_seam() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let width = 640_u32;
    let height = 400_u32;

    let bg = Rgba8 {
        red: 240,
        green: 242,
        blue: 246,
        alpha: 255,
    };
    let card_rect = Rect::new(176.0, 184.0, 352.0, 328.0);
    let card_radii = RoundedRectRadii::new(22.0, 22.0, 22.0, 22.0);
    let card_fill = Rgba8 {
        red: 45,
        green: 110,
        blue: 225,
        alpha: 255,
    };
    let shadow_color = ColorF32::srgb(0.05, 0.08, 0.16, 0.65);

    let reference = render_reference_rgba8(&mut runtime, width, height, |scene| {
        scene.fill_rect_with_color(Rect::new(0.0, 0.0, f64::from(width), f64::from(height)), bg);
        scene.draw_box_shadow(
            card_rect,
            card_radii,
            10.0,
            12.0,
            18.0,
            2.0,
            shadow_color,
            false,
        );
        scene.set_fill_color(card_fill);
        scene.fill_rounded_rect(card_rect, card_radii);
    });

    let config = TiledCanvasConfig::sdr(width, height, 256);
    let mut canvas = TiledCanvas::new(&runtime, config).expect("create 3x2 box-shadow canvas");

    let mut batch = TiledDrawBatch::new();
    batch
        .fill_rect_with_color(Rect::new(0.0, 0.0, f64::from(width), f64::from(height)), bg)
        .draw_box_shadow(
            card_rect,
            card_radii,
            10.0,
            12.0,
            18.0,
            2.0,
            shadow_color,
            false,
        )
        .set_fill_color(card_fill)
        .fill_rounded_rect(card_rect, card_radii);

    canvas
        .render_batch(&mut runtime, &batch, false)
        .expect("render rounded rect + analytic box shadow across tile seam");

    let tiled = canvas
        .readback_subrect(&runtime, TileRect::new(0, 0, width, height))
        .expect("readback rounded rect + box shadow");

    let diff = max_channel_diff(&tiled, &reference);
    assert!(
        diff <= 1,
        "analytic rounded rect + box shadow straddling tile seam diverged by {diff}"
    );
    // Verify shadow darkened pixels below the card on both sides of x = 256.
    let shadow_left = rgba8_at(&tiled, width, 255, 342);
    let shadow_right = rgba8_at(&tiled, width, 256, 342);
    assert!(
        shadow_left[0] < bg.red - 20 && shadow_right[0] < bg.red - 20,
        "expected visible box shadow across vertical seam, got left={shadow_left:?} right={shadow_right:?}"
    );
    assert!(shadow_left[0].abs_diff(shadow_right[0]) <= 1);
}

#[test]
fn incremental_preserve_contents_across_three_submissions_and_cross_tile_clear_rect() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let width = 640_u32;
    let height = 400_u32;

    let config = TiledCanvasConfig::sdr(width, height, 256);
    let mut canvas = TiledCanvas::new(&runtime, config).expect("create incremental tiled canvas");

    // Submission 1: opaque red + semi-transparent green band straddling x = 256.
    let mut batch1 = TiledDrawBatch::new();
    batch1
        .fill_rect_with_color(
            Rect::new(100.0, 40.0, 380.0, 180.0),
            Rgba8 {
                red: 220,
                green: 30,
                blue: 30,
                alpha: 255,
            },
        )
        .fill_rect_with_color(
            Rect::new(140.0, 60.0, 340.0, 160.0),
            Rgba8 {
                red: 20,
                green: 200,
                blue: 40,
                alpha: 128,
            },
        );
    let tiles1 = canvas
        .render_batch(&mut runtime, &batch1, false)
        .expect("submission 1");
    assert_eq!(tiles1, vec![TileCoord::new(0, 0), TileCoord::new(1, 0)]);

    let snap1 = canvas
        .readback_subrect(&runtime, TileRect::new(150, 80, 16, 16))
        .expect("snapshot after submission 1");
    let expected_blended = rgba8_at(&snap1, 16, 8, 8);
    assert_eq!(expected_blended[3], 255);
    assert!(expected_blended[0] > 80 && expected_blended[1] > 80);

    // Submission 2 (preserve_contents = true): blue rect straddling 4 tiles.
    let mut batch2 = TiledDrawBatch::new();
    batch2.fill_rect_with_color(
        Rect::new(200.0, 200.0, 320.0, 320.0),
        Rgba8 {
            red: 25,
            green: 90,
            blue: 240,
            alpha: 255,
        },
    );
    canvas
        .render_batch(&mut runtime, &batch2, true)
        .expect("submission 2 with preserve_contents");

    // Submission 3 (preserve_contents = true): yellow rect straddling x = 512.
    let mut batch3 = TiledDrawBatch::new();
    batch3.fill_rect_with_color(
        Rect::new(460.0, 280.0, 580.0, 360.0),
        Rgba8 {
            red: 250,
            green: 225,
            blue: 30,
            alpha: 255,
        },
    );
    canvas
        .render_batch(&mut runtime, &batch3, true)
        .expect("submission 3 with preserve_contents");

    let full = canvas
        .readback_subrect(&runtime, TileRect::new(0, 0, width, height))
        .expect("readback after 3 preserved submissions");
    // Submission 1 pixels must remain bit-exact without alpha decay.
    assert_eq!(rgba8_at(&full, width, 158, 88), expected_blended);
    assert_eq!(rgba8_at(&full, width, 255, 100), expected_blended);
    assert_eq!(rgba8_at(&full, width, 256, 100), expected_blended);
    // Submission 2 pixels intact across all 4 tiles.
    assert_eq!(rgba8_at(&full, width, 255, 255), [25, 90, 240, 255]);
    assert_eq!(rgba8_at(&full, width, 256, 256), [25, 90, 240, 255]);
    // Submission 3 pixels intact across x = 512 seam.
    assert_eq!(rgba8_at(&full, width, 511, 320), [250, 225, 30, 255]);
    assert_eq!(rgba8_at(&full, width, 512, 320), [250, 225, 30, 255]);

    // Cross-tile partial clear_rect straddling all 4 tiles around (256, 256).
    canvas
        .clear_rect(&mut runtime, Rect::new(230.0, 220.0, 290.0, 290.0))
        .expect("cross-tile partial clear_rect");
    let after_clear = canvas
        .readback_subrect(&runtime, TileRect::new(200, 200, 120, 120))
        .expect("readback after cross-tile clear");
    assert_eq!(rgba8_at(&after_clear, 120, 55, 55), [0, 0, 0, 0]);
    assert_eq!(rgba8_at(&after_clear, 120, 56, 56), [0, 0, 0, 0]);
    // Uncleared border of submission 2 remains blue.
    assert_eq!(rgba8_at(&after_clear, 120, 10, 10), [25, 90, 240, 255]);
    assert_eq!(rgba8_at(&after_clear, 120, 105, 105), [25, 90, 240, 255]);

    // Full-tile clear_rect over column 2 (x = 512..640) must reclaim tile (2, 1).
    assert!(canvas.is_tile_allocated(TileCoord::new(2, 1)));
    let bytes_before = canvas.allocated_bytes();
    canvas
        .clear_rect(&mut runtime, Rect::new(512.0, 0.0, 640.0, 400.0))
        .expect("full-tile clear_rect");
    assert!(!canvas.is_tile_allocated(TileCoord::new(2, 1)));
    assert!(canvas.allocated_bytes() < bytes_before);
}

#[test]
fn hdr_rgba16f_and_sdr_bgra8_tiled_formats_preserve_extended_range_and_channel_order() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();

    // 1. HDR Rgba16F linear Display P3 with extended-range values > 1.0 across x = 256.
    let hdr_config = TiledCanvasConfig::hdr_rgba16f(640, 256, 256);
    let mut hdr_canvas = TiledCanvas::new(&runtime, hdr_config).expect("create HDR tiled canvas");
    let hdr_color = ColorF32 {
        r: 2.5,
        g: 1.25,
        b: 0.5,
        a: 1.0,
        space: ColorSpace::LinearDisplayP3,
    };
    let mut hdr_batch = TiledDrawBatch::new();
    hdr_batch.fill_rect_with_color_f32(Rect::new(192.0, 32.0, 320.0, 224.0), hdr_color);
    hdr_canvas
        .render_batch(&mut runtime, &hdr_batch, false)
        .expect("render HDR Rgba16F across seam");

    let hdr_pixels = hdr_canvas
        .readback_subrect_rgba16f(&runtime, TileRect::new(240, 64, 32, 32))
        .expect("readback HDR subrect");
    let left_hdr = hdr_pixels[16 * 32 + 15];
    let right_hdr = hdr_pixels[16 * 32 + 16];
    for px in [left_hdr, right_hdr] {
        assert!(
            (px[0] - 2.5).abs() < 0.02
                && (px[1] - 1.25).abs() < 0.02
                && (px[2] - 0.5).abs() < 0.02
                && (px[3] - 1.0).abs() < 0.01,
            "expected extended-range HDR [2.5, 1.25, 0.5, 1.0], got {px:?}"
        );
    }
    assert!((left_hdr[0] - right_hdr[0]).abs() < 1e-3);

    // 2. SDR Bgra8 verifies native BGRA channel ordering across tile seams.
    let bgra_config = TiledCanvasConfig::sdr_bgra(640, 256, 256);
    let mut bgra_canvas =
        TiledCanvas::new(&runtime, bgra_config).expect("create BGRA tiled canvas");
    let mut bgra_batch = TiledDrawBatch::new();
    bgra_batch.fill_rect_with_color(
        Rect::new(200.0, 40.0, 320.0, 200.0),
        Rgba8 {
            red: 255,
            green: 16,
            blue: 8,
            alpha: 255,
        },
    );
    bgra_canvas
        .render_batch(&mut runtime, &bgra_batch, false)
        .expect("render BGRA8 across seam");

    let bgra_bytes = bgra_canvas
        .readback_subrect(&runtime, TileRect::new(240, 80, 32, 32))
        .expect("readback BGRA8 subrect");
    // BGRA memory order: [B, G, R, A] = [8, 16, 255, 255].
    assert_eq!(rgba8_at(&bgra_bytes, 32, 15, 16), [8, 16, 255, 255]);
    assert_eq!(rgba8_at(&bgra_bytes, 32, 16, 16), [8, 16, 255, 255]);
}

fn build_six_tile_color_batch() -> TiledDrawBatch {
    let quadrants = [
        (Rect::new(0.0, 0.0, 256.0, 256.0), [220, 30, 30, 255]),
        (Rect::new(256.0, 0.0, 512.0, 256.0), [30, 200, 40, 255]),
        (Rect::new(512.0, 0.0, 640.0, 256.0), [230, 130, 20, 255]),
        (Rect::new(0.0, 256.0, 256.0, 400.0), [30, 80, 230, 255]),
        (Rect::new(256.0, 256.0, 512.0, 400.0), [200, 40, 210, 255]),
        (Rect::new(512.0, 256.0, 640.0, 400.0), [20, 210, 210, 255]),
        (Rect::new(224.0, 224.0, 288.0, 288.0), [255, 255, 255, 255]),
    ];
    let mut batch = TiledDrawBatch::new();
    for (rect, [red, green, blue, alpha]) in quadrants {
        batch.fill_rect_with_color(
            rect,
            Rgba8 {
                red,
                green,
                blue,
                alpha,
            },
        );
    }
    batch
}

#[test]
fn mount_viewport_layers_composites_only_visible_tiles_seamlessly_in_page_compositor() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let canvas_config = TiledCanvasConfig::sdr(640, 400, 256);
    let mut canvas = TiledCanvas::new(&runtime, canvas_config).expect("create 3x2 canvas");

    // Paint distinct colors per quadrant plus a continuous solid bar straddling
    // the (256, 256) tile junction.
    let batch = build_six_tile_color_batch();
    canvas
        .render_batch(&mut runtime, &batch, false)
        .expect("render 6-tile canvas");
    assert_eq!(canvas.allocated_tile_count(), 6);

    let compositor = new_compositor(CompositorConfig::sdr(320, 240));
    let owner = process_id(7);
    let base_id = layer_id(100);

    // Viewport (128, 128, 320, 240) overlaps ONLY the 4 left/middle tiles (col 0..=1, row 0..=1).
    let report1 = canvas
        .mount_viewport_layers(
            &compositor,
            TileRect::new(128, 128, 320, 240),
            None,
            owner,
            base_id,
        )
        .expect("mount initial 4 visible tiles");
    assert_eq!(
        report1.mounted_tiles,
        vec![
            TileCoord::new(0, 0),
            TileCoord::new(1, 0),
            TileCoord::new(0, 1),
            TileCoord::new(1, 1),
        ]
    );
    assert_eq!(report1.updated_count, 4);
    assert_eq!(report1.removed_count, 0);
    assert_eq!(compositor.live_layer_count().expect("live layers"), 4);

    let target = PageTexture::new(
        compositor.device(),
        render_size(320, 240),
        Some("compositor viewport target 1"),
    );
    compositor
        .present_to_texture(target.texture(), None, None, None)
        .expect("present mounted tiles");
    let frame1 = readback_rgba8(compositor.device(), compositor.queue(), &target);

    // Canvas (256, 256) maps to viewport (128, 128) inside the white cross-seam square.
    assert_eq!(rgba8_at(&frame1, 320, 127, 127), [255, 255, 255, 255]);
    assert_eq!(rgba8_at(&frame1, 320, 128, 127), [255, 255, 255, 255]);
    assert_eq!(rgba8_at(&frame1, 320, 127, 128), [255, 255, 255, 255]);
    assert_eq!(rgba8_at(&frame1, 320, 128, 128), [255, 255, 255, 255]);
    // Check each of the 4 quadrants outside the white center square.
    let q00 = rgba8_at(&frame1, 320, 32, 32); // canvas (160, 160) -> red
    let q10 = rgba8_at(&frame1, 320, 240, 32); // canvas (368, 160) -> green
    let q01 = rgba8_at(&frame1, 320, 32, 200); // canvas (160, 328) -> blue
    let q11 = rgba8_at(&frame1, 320, 240, 200); // canvas (368, 328) -> magenta
    assert!(q00[0] > 200 && q00[1] < 50 && q00[2] < 50, "q00={q00:?}");
    assert!(q10[1] > 180 && q10[0] < 50 && q10[2] < 60, "q10={q10:?}");
    assert!(q01[2] > 200 && q01[0] < 50 && q01[1] < 100, "q01={q01:?}");
    assert!(q11[0] > 180 && q11[2] > 190 && q11[1] < 60, "q11={q11:?}");

    // Scroll viewport to (320, 0, 320, 240): only tiles (1, 0) and (2, 0) are visible!
    let report2 = canvas
        .mount_viewport_layers(
            &compositor,
            TileRect::new(320, 0, 320, 240),
            None,
            owner,
            base_id,
        )
        .expect("mount scrolled viewport");
    assert_eq!(
        report2.mounted_tiles,
        vec![TileCoord::new(1, 0), TileCoord::new(2, 0)]
    );
    assert_eq!(report2.removed_count, 3);
    assert_eq!(compositor.live_layer_count().expect("live layers"), 2);

    compositor
        .present_to_texture(target.texture(), None, None, None)
        .expect("present scrolled viewport");
    let frame2 = readback_rgba8(compositor.device(), compositor.queue(), &target);
    // Viewport x = 64 -> canvas x = 384 (tile (1, 0), green).
    let left_tile = rgba8_at(&frame2, 320, 64, 100);
    // Viewport x = 240 -> canvas x = 560 (tile (2, 0), orange [230, 130, 20]).
    let right_tile = rgba8_at(&frame2, 320, 240, 100);
    assert!(
        left_tile[1] > 180 && left_tile[0] < 50,
        "left_tile={left_tile:?}"
    );
    assert!(
        right_tile[0] > 210 && right_tile[1] > 110 && right_tile[2] < 40,
        "right_tile={right_tile:?}"
    );

    let unmounted = canvas
        .unmount_layers(&compositor)
        .expect("unmount tile layers");
    assert_eq!(unmounted, 2);
    assert_eq!(compositor.live_layer_count().expect("live layers"), 0);
}

#[test]
fn negative_tests_reject_zero_dimensions_budget_overflow_and_out_of_bounds_readback() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();
    let max_dim = runtime.max_texture_dimension_2d();

    // 1. Zero dimensions rejected cleanly.
    assert!(matches!(
        TiledCanvas::new(&runtime, TiledCanvasConfig::sdr(0, 256, 256)),
        Err(TiledCanvasError::InvalidDimensions {
            width: 0,
            height: 256
        })
    ));
    assert!(matches!(
        TiledCanvas::new(&runtime, TiledCanvasConfig::sdr(256, 0, 256)),
        Err(TiledCanvasError::InvalidDimensions {
            width: 256,
            height: 0
        })
    ));

    // 2. Invalid tile limits rejected cleanly.
    assert!(matches!(
        TiledCanvas::new(&runtime, TiledCanvasConfig::sdr(256, 256, 0)),
        Err(TiledCanvasError::InvalidTileLimit { tile_limit: 0, .. })
    ));
    assert!(matches!(
        TiledCanvas::new(&runtime, TiledCanvasConfig::sdr(256, 256, max_dim + 1)),
        Err(TiledCanvasError::InvalidTileLimit { .. })
    ));

    // 3. Unsupported pixel format rejected cleanly.
    assert!(matches!(
        TiledCanvas::new(
            &runtime,
            TiledCanvasConfig::sdr(256, 256, 256).with_format(PixelFormat::Rgb10)
        ),
        Err(TiledCanvasError::UnsupportedFormat(PixelFormat::Rgb10))
    ));

    // 4. Memory budget exceeded fails fast and atomically without OOM or panic.
    // Each 256x256 Rgba8 tile costs 262,144 bytes; cap at 300,000 bytes (1 tile max).
    let tight_config = TiledCanvasConfig::sdr(640, 400, 256).with_max_total_bytes(300_000);
    let mut tight_canvas =
        TiledCanvas::new(&runtime, tight_config).expect("create budgeted canvas");

    let mut single_tile_batch = TiledDrawBatch::new();
    single_tile_batch.fill_rect_with_color(
        Rect::new(10.0, 10.0, 100.0, 100.0),
        Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        },
    );
    tight_canvas
        .render_batch(&mut runtime, &single_tile_batch, true)
        .expect("single tile fits within 300 KiB budget");
    assert_eq!(tight_canvas.allocated_tile_count(), 1);
    assert_eq!(tight_canvas.allocated_bytes(), 256 * 256 * 4);

    let mut multi_tile_batch = TiledDrawBatch::new();
    multi_tile_batch.fill_rect_with_color(
        Rect::new(200.0, 200.0, 320.0, 320.0),
        Rgba8 {
            red: 0,
            green: 255,
            blue: 0,
            alpha: 255,
        },
    );
    let budget_err = tight_canvas
        .render_batch(&mut runtime, &multi_tile_batch, true)
        .expect_err("multi-tile allocation must fail fast on memory budget");
    assert!(
        matches!(budget_err, TiledCanvasError::MemoryBudgetExceeded { .. }),
        "unexpected error: {budget_err:?}"
    );
    // Atomic failure: no extra tiles were allocated.
    assert_eq!(tight_canvas.allocated_tile_count(), 1);
    assert_eq!(tight_canvas.allocated_bytes(), 256 * 256 * 4);

    // 5. Enormous logical canvas attempting full-surface draw fails fast in O(1)
    // on tile budget without OOM or panic.
    let huge_config =
        TiledCanvasConfig::for_runtime(&runtime, 1_000_000, 1_000_000, PixelFormat::Rgba8)
            .with_max_resident_tiles(16);
    let mut huge_canvas =
        TiledCanvas::new(&runtime, huge_config).expect("create huge logical canvas");
    let huge_err = huge_canvas
        .render_tiles(&mut runtime, None, false, |_scene, _vp| {})
        .expect_err("full draw over 1Mx1M canvas must fail fast on tile budget");
    assert!(
        matches!(huge_err, TiledCanvasError::TileBudgetExceeded { .. }),
        "unexpected huge canvas error: {huge_err:?}"
    );
    assert_eq!(huge_canvas.allocated_tile_count(), 0);

    // 6. Empty and out-of-bounds readbacks rejected cleanly.
    assert!(matches!(
        tight_canvas.readback_subrect(&runtime, TileRect::new(0, 0, 0, 32)),
        Err(TiledCanvasError::EmptyReadbackRect { .. })
    ));
    assert!(matches!(
        tight_canvas.readback_subrect(&runtime, TileRect::new(0, 0, 32, 0)),
        Err(TiledCanvasError::EmptyReadbackRect { .. })
    ));
    assert!(matches!(
        tight_canvas.readback_subrect(&runtime, TileRect::new(600, 0, 64, 32)),
        Err(TiledCanvasError::ReadbackOutOfBounds { .. })
    ));
    assert!(matches!(
        tight_canvas.readback_subrect(&runtime, TileRect::new(0, 380, 32, 32)),
        Err(TiledCanvasError::ReadbackOutOfBounds { .. })
    ));
}

#[test]
fn hdr_headroom_validation_matches_compositor_range() {
    let _gpu = gpu_session();
    let runtime = new_runtime();

    assert!(
        TiledCanvas::new(
            &runtime,
            TiledCanvasConfig::hdr_rgba16f(256, 256, 256).with_headroom(10_000.0)
        )
        .is_ok()
    );
    for invalid in [10_000.5_f32, 0.5, 0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            TiledCanvas::new(
                &runtime,
                TiledCanvasConfig::hdr_rgba16f(256, 256, 256).with_headroom(invalid)
            ),
            Err(TiledCanvasError::InvalidHeadroom(_))
        ));
    }
}

#[test]
fn failed_initial_tile_render_does_not_leak_uninitialized_tile_or_corrupt_subsequent_preserve() {
    let _gpu = gpu_session();
    let mut runtime = new_runtime();

    let config = TiledCanvasConfig::sdr(512, 256, 256);
    let mut canvas = TiledCanvas::new(&runtime, config).expect("create 2x1 canvas");

    // Reference an unregistered font_id to trigger a deterministic GPU render
    // error during initial tile allocation.
    let mut failing_batch = TiledDrawBatch::new();
    failing_batch.draw_glyph_run(
        999_999,
        24.0,
        vec![PositionedGlyph {
            glyph_id: 1,
            x: 32.0,
            y: 64.0,
        }],
        Vec::new(),
        0.0,
        0.0,
    );
    let err = canvas
        .render_batch(&mut runtime, &failing_batch, true)
        .expect_err("unregistered font must fail render");
    assert!(
        matches!(
            err,
            TiledCanvasError::Render {
                tile: TileCoord { row: 0, col: 0 },
                source: RenderRuntimeError::InvalidFont(999_999),
            }
        ),
        "unexpected render error: {err:?}"
    );
    // Failed initial render must not leave an uninitialized tile resident.
    assert_eq!(canvas.allocated_tile_count(), 0);
    assert_eq!(canvas.allocated_bytes(), 0);
    assert!(!canvas.is_tile_allocated(TileCoord::new(0, 0)));

    // Subsequent render with preserve_contents = true must allocate cleanly
    // without snapshotting uninitialized garbage.
    let mut recovery_batch = TiledDrawBatch::new();
    recovery_batch.fill_rect_with_color(
        Rect::new(40.0, 40.0, 120.0, 120.0),
        Rgba8 {
            red: 50,
            green: 160,
            blue: 220,
            alpha: 255,
        },
    );
    let rendered = canvas
        .render_batch(&mut runtime, &recovery_batch, true)
        .expect("recovery render succeeds cleanly");
    assert_eq!(rendered, vec![TileCoord::new(0, 0)]);
    assert_eq!(canvas.allocated_tile_count(), 1);
    assert_eq!(canvas.allocated_bytes(), 256 * 256 * 4);

    let pixels = canvas
        .readback_subrect(&runtime, TileRect::new(0, 0, 256, 256))
        .expect("readback recovered tile");
    assert_eq!(rgba8_at(&pixels, 256, 80, 80), [50, 160, 220, 255]);
    assert_eq!(rgba8_at(&pixels, 256, 8, 8), [0, 0, 0, 0]);
}
