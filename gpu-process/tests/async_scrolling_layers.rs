//! Real Tesla T4 Vulkan GPU integration tests for asynchronous scrolling
//! (`ScrollingTree`) and hardware compositing layer trees (`CompositedLayerTree`)
//! built on Cherenkov's retained `PageCompositor`.

#![cfg(feature = "rendering")]

use std::num::NonZeroU64;
use std::ops::Deref;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use cherenkov::kurbo::{Affine, Point, Rect, RoundedRect, RoundedRectRadii, Size, Vec2};
use cherenkov::{Draw, FrameRate, Picture, Readback, WorkingColor};
use cherenkov_gpu::interop::{FrameColor, RgbAlpha, SharedDevice};
use monel_gpu_process::compositor::{
    CompositorConfig, CompositorError, CompositorLayerId, PageCompositor, WebContentProcessId,
};
use monel_gpu_process::scrolling::{
    CompositedLayerDescriptor, CompositedLayerTree, FixedNode, GraphicsLayerProperties,
    LayerBackingContent, OverflowScrollNode, OverscrollBehavior, RootViewportNode,
    ScrollNodeDescriptor, ScrollNodeId, ScrollNodeKind, ScrollingError, ScrollingTree,
    StickyInsets, StickyNode,
};

fn shared_device() -> SharedDevice {
    static DEVICE: OnceLock<SharedDevice> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            PageCompositor::create_shared_device().expect("open shared Vulkan device on Tesla T4")
        })
        .clone()
}

fn gpu_session() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Serializes `Engine<Gpu>` instances sharing `OnceLock<SharedDevice>` so parallel
/// test threads never race on raw `VkQueue` submissions (`VUID-vkQueueSubmit-queue-00064`).
struct TestCompositor {
    compositor: Option<PageCompositor>,
    _guard: MutexGuard<'static, ()>,
}

impl TestCompositor {
    fn new(config: CompositorConfig) -> Self {
        let guard = gpu_session();
        let compositor = PageCompositor::new(config, shared_device())
            .expect("create PageCompositor on SharedDevice");
        Self {
            compositor: Some(compositor),
            _guard: guard,
        }
    }

    fn shutdown(mut self) -> Result<(), CompositorError> {
        self.compositor
            .take()
            .expect("test compositor active")
            .shutdown()
    }
}

impl Deref for TestCompositor {
    type Target = PageCompositor;

    fn deref(&self) -> &Self::Target {
        self.compositor.as_ref().expect("test compositor live")
    }
}

fn new_compositor(config: CompositorConfig) -> TestCompositor {
    TestCompositor::new(config)
}

fn scroll_id(raw: u64) -> ScrollNodeId {
    ScrollNodeId::new(NonZeroU64::new(raw).expect("non-zero scroll id"))
}

fn layer_id(raw: u64) -> CompositorLayerId {
    CompositorLayerId::new(NonZeroU64::new(raw).expect("non-zero layer id"))
}

fn process_id(raw: u64) -> WebContentProcessId {
    WebContentProcessId::new(NonZeroU64::new(raw).expect("non-zero process id"))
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

fn assert_color_near(actual: [f32; 4], expected: [f32; 4], tolerance: f32, context: &str) {
    for channel in 0..4 {
        assert!(
            (actual[channel] - expected[channel]).abs() <= tolerance,
            "{context}: channel {channel} mismatch, expected {expected:?}, got {actual:?}"
        );
    }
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

fn vsync_timestamp(frame_index: u64) -> Duration {
    // 60Hz vsync cadence (16.666... ms per frame).
    Duration::from_micros(frame_index * 16_667)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end 60Hz multi-frame Tesla T4 scroll journey validates every intermediate frame"
)]
fn sixty_hz_async_scroll_journey_with_sticky_fixed_and_nested_overflow_on_tesla_t4() {
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(256, 256, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let mut tree = CompositedLayerTree::new();

    let proc_a = process_id(1);
    let root_scroll = scroll_id(1);
    let sticky_scroll = scroll_id(2);
    let fixed_scroll = scroll_id(3);
    let overflow_scroll = scroll_id(4);

    let root_layer = layer_id(10);
    let sticky_layer = layer_id(20);
    let fixed_layer = layer_id(30);
    let overflow_layer = layer_id(40);

    // Distinct colors for each 64px band of the tall 256x768 document.
    let band_colors = [
        [0.2, 0.2, 0.2, 1.0],  // y:   0..64  dark gray
        [0.0, 0.0, 1.0, 1.0],  // y:  64..128 blue
        [0.0, 1.0, 0.0, 1.0],  // y: 128..192 green
        [1.0, 1.0, 0.0, 1.0],  // y: 192..256 yellow
        [0.0, 1.0, 1.0, 1.0],  // y: 256..320 cyan
        [1.0, 0.0, 1.0, 1.0],  // y: 320..384 magenta
        [0.5, 0.25, 0.0, 1.0], // y: 384..448 brown
        [0.25, 0.5, 1.0, 1.0], // y: 448..512 sky
    ];
    let sticky_red = [1.0, 0.0, 0.0, 1.0];
    let fixed_white = [1.0, 1.0, 1.0, 1.0];
    let overflow_orange = [1.0, 0.5, 0.0, 1.0];
    let overflow_purple = [0.6, 0.0, 1.0, 1.0];
    let overflow_teal = [0.0, 0.8, 0.8, 1.0];

    let document_picture = Picture::record(|r| {
        for (idx, rgba) in band_colors.iter().enumerate() {
            let y0 = f64::from(u32::try_from(idx).expect("band index fits u32") * 64);
            r.fill(
                Rect::new(0.0, y0, 256.0, y0 + 64.0),
                WorkingColor::new(*rgba),
            );
        }
    });
    let sticky_picture = solid_rect_picture(
        Rect::new(0.0, 0.0, 160.0, 24.0),
        WorkingColor::new(sticky_red),
    );
    let fixed_picture = solid_rect_picture(
        Rect::new(0.0, 0.0, 48.0, 32.0),
        WorkingColor::new(fixed_white),
    );
    let overflow_picture = Picture::record(|r| {
        r.fill(
            Rect::new(0.0, 0.0, 64.0, 64.0),
            WorkingColor::new(overflow_orange),
        );
        r.fill(
            Rect::new(0.0, 64.0, 64.0, 128.0),
            WorkingColor::new(overflow_purple),
        );
        r.fill(
            Rect::new(0.0, 128.0, 64.0, 192.0),
            WorkingColor::new(overflow_teal),
        );
    });

    // Build ScrollingTree.
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: root_scroll,
        owner_process: proc_a,
        parent: None,
        kind: ScrollNodeKind::RootViewport(RootViewportNode::new(
            Size::new(256.0, 256.0),
            Size::new(256.0, 768.0),
        )),
    })
    .expect("add root viewport scroll node");
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: sticky_scroll,
        owner_process: proc_a,
        parent: Some(root_scroll),
        kind: ScrollNodeKind::Sticky(StickyNode::new(
            Rect::new(0.0, 48.0, 160.0, 72.0),
            Rect::new(0.0, 48.0, 160.0, 200.0),
            StickyInsets::top(8.0),
        )),
    })
    .expect("add sticky scroll node");
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: fixed_scroll,
        owner_process: proc_a,
        parent: Some(root_scroll),
        kind: ScrollNodeKind::Fixed(FixedNode::new(Rect::new(192.0, 16.0, 240.0, 48.0))),
    })
    .expect("add fixed scroll node");
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: overflow_scroll,
        owner_process: proc_a,
        parent: Some(root_scroll),
        kind: ScrollNodeKind::OverflowScroll(OverflowScrollNode::new(
            Rect::new(16.0, 280.0, 80.0, 344.0),
            Size::new(64.0, 192.0),
        )),
    })
    .expect("add nested overflow scroll node");

    // Build CompositedLayerTree (all Pictures recorded ONCE here).
    tree.add_layer(
        CompositedLayerDescriptor::new(root_layer, proc_a, None, Rect::new(0.0, 0.0, 256.0, 256.0))
            .with_masks_to_bounds(true)
            .with_scroll_node(Some(root_scroll))
            .with_picture(document_picture),
    )
    .expect("add root layer");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            overflow_layer,
            proc_a,
            Some(root_layer),
            Rect::new(16.0, 280.0, 80.0, 344.0),
        )
        .with_masks_to_bounds(true)
        .with_z_order(5)
        .with_scroll_node(Some(overflow_scroll))
        .with_picture(overflow_picture),
    )
    .expect("add nested overflow layer");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            sticky_layer,
            proc_a,
            Some(root_layer),
            Rect::new(0.0, 48.0, 160.0, 72.0),
        )
        .with_z_order(10)
        .with_scroll_node(Some(sticky_scroll))
        .with_picture(sticky_picture),
    )
    .expect("add sticky layer");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            fixed_layer,
            proc_a,
            Some(root_layer),
            Rect::new(192.0, 16.0, 240.0, 48.0),
        )
        .with_z_order(20)
        .with_scroll_node(Some(fixed_scroll))
        .with_picture(fixed_picture),
    )
    .expect("add fixed layer");

    let initial_commit = tree
        .commit_to_compositor(&compositor)
        .expect("commit initial scene");
    assert_eq!(initial_commit.layers_created, 4);
    assert_eq!(initial_commit.contents_updated, 4);

    // Frame 0 (t=0ms, root scroll_y = 0):
    // - Sticky header at normal flow y=48..72.
    // - Fixed badge at y=16..48, x=192..240.
    // - Document band 0 (gray) at y=20, band 1 (blue) at y=96.
    let frame0 = compositor
        .readback_working_pixels()
        .expect("readback frame 0");
    assert_color_near(
        pixel_at(&frame0, 80, 60),
        sticky_red,
        0.03,
        "f0 sticky normal flow",
    );
    assert_color_near(
        pixel_at(&frame0, 80, 20),
        band_colors[0],
        0.03,
        "f0 band 0 above sticky",
    );
    assert_color_near(
        pixel_at(&frame0, 80, 96),
        band_colors[1],
        0.03,
        "f0 band 1 blue",
    );
    assert_color_near(
        pixel_at(&frame0, 216, 32),
        fixed_white,
        0.03,
        "f0 fixed badge",
    );

    // 5+ intermediate 60Hz async root scroll frames with ZERO Picture re-recording.
    let scroll_deltas = [
        40.0, // f1: scroll_y = 40  -> sticky reaches top=8 (y=8..32)
        40.0, // f2: scroll_y = 80  -> sticky stays stuck at y=8..32; band 2 green at y=80
        60.0, // f3: scroll_y = 140 -> sticky stays stuck at y=8..32; band 3 yellow at y=80
        40.0, // f4: scroll_y = 180 -> sticky pushes out to y=-4..20 (clamped at cb.y1=200)
        40.0, // f5: scroll_y = 220 -> sticky fully off-screen; overflow box visible at y=60..156
    ];

    let mut frame_pixels = Vec::new();
    for (step_idx, delta_y) in scroll_deltas.iter().enumerate() {
        let frame_num = u64::try_from(step_idx + 1).expect("step fits u64");
        tree.apply_scroll_delta(
            root_scroll,
            Vec2::new(0.0, *delta_y),
            vsync_timestamp(frame_num),
        )
        .expect("apply async root scroll delta");
        let report = tree
            .commit_to_compositor(&compositor)
            .expect("commit async scroll frame");
        assert_eq!(
            report.contents_updated, 0,
            "frame {frame_num} must never re-record or resend any Picture"
        );
        assert_eq!(report.scroll_offsets_updated, 1);
        assert!(report.transforms_updated >= 1);

        let rb = compositor
            .readback_working_pixels()
            .expect("readback intermediate scroll frame");
        // Fixed floating badge must remain rock-solid at (216, 32) on EVERY frame.
        assert_color_near(
            pixel_at(&rb, 216, 32),
            fixed_white,
            0.03,
            &format!("frame {frame_num} fixed badge must stay pinned"),
        );
        frame_pixels.push(rb);
    }

    // Frame 1 (scroll_y = 40): sticky just reached y=8..32; document y=120 -> screen y=80 (blue).
    assert_color_near(
        pixel_at(&frame_pixels[0], 80, 20),
        sticky_red,
        0.03,
        "f1 sticky at top=8",
    );
    assert_color_near(
        pixel_at(&frame_pixels[0], 80, 80),
        band_colors[1],
        0.03,
        "f1 doc blue",
    );

    // Frame 2 (scroll_y = 80): sticky STUCK at y=8..32; document y=160 -> screen y=80 (green).
    assert_color_near(
        pixel_at(&frame_pixels[1], 80, 20),
        sticky_red,
        0.03,
        "f2 sticky stuck",
    );
    assert_color_near(
        pixel_at(&frame_pixels[1], 80, 80),
        band_colors[2],
        0.03,
        "f2 doc green",
    );

    // Frame 3 (scroll_y = 140): sticky STILL STUCK at y=8..32; document y=220 -> screen y=80 (yellow).
    assert_color_near(
        pixel_at(&frame_pixels[2], 80, 20),
        sticky_red,
        0.03,
        "f3 sticky stuck",
    );
    assert_color_near(
        pixel_at(&frame_pixels[2], 80, 80),
        band_colors[3],
        0.03,
        "f3 doc yellow",
    );

    // Frame 4 (scroll_y = 180): sticky pushed halfway out to y=-4..20.
    // y=10 is still red sticky header; y=28 is now uncovered document band 3 (doc y=208 -> yellow).
    assert_color_near(
        pixel_at(&frame_pixels[3], 80, 10),
        sticky_red,
        0.03,
        "f4 sticky lower half visible at y=10",
    );
    assert_color_near(
        pixel_at(&frame_pixels[3], 80, 28),
        band_colors[3],
        0.03,
        "f4 sticky pushed up revealing yellow document at y=28",
    );

    // Frame 5 (scroll_y = 220): sticky completely pushed out;
    // document y=230 (yellow) is visible at y=10;
    // nested overflow container (bounds x=16..80, y=280..344) is now at viewport (16..80, 60..124) showing orange!
    assert_color_near(
        pixel_at(&frame_pixels[4], 80, 10),
        band_colors[3],
        0.03,
        "f5 sticky completely pushed out, revealing yellow band",
    );
    assert_color_near(
        pixel_at(&frame_pixels[4], 48, 92),
        overflow_orange,
        0.03,
        "f5 nested overflow container shows orange stripe before nested scroll",
    );

    // Now scroll ONLY the nested overflow container across 3 more 60Hz frames and verify:
    // 1. ZERO sibling Picture re-recording (contents_updated == 0, scroll_offsets_updated == 1, transforms_updated == 0)
    // 2. Strictly bounded Cherenkov damage tracking (0 < damaged_surface_pixels < 256 * 256)
    // 3. Distinct moving pixels inside (16..80, 60..124) while surrounding document and fixed badge stay intact.
    let overflow_steps = [
        (32.0, overflow_orange, overflow_purple), // scroll_y=32: top half (y=76) orange, bottom half (y=108) purple
        (32.0, overflow_purple, overflow_purple), // scroll_y=64: entire 64px box is purple
        (64.0, overflow_teal, overflow_teal),     // scroll_y=128: entire 64px box is teal
    ];

    for (idx, (delta_y, top_expected, bottom_expected)) in overflow_steps.iter().enumerate() {
        let frame_num = u64::try_from(6 + idx).expect("frame num fits u64");
        tree.apply_scroll_delta(
            overflow_scroll,
            Vec2::new(0.0, *delta_y),
            vsync_timestamp(frame_num),
        )
        .expect("apply nested overflow scroll delta");
        let commit = tree
            .commit_to_compositor(&compositor)
            .expect("commit nested overflow scroll");
        assert_eq!(commit.contents_updated, 0);
        assert_eq!(commit.scroll_offsets_updated, 1);
        assert_eq!(commit.transforms_updated, 0);
        assert_eq!(commit.operations_committed, 1);

        let rendered = compositor
            .render_frame()
            .expect("render overflow scroll frame");
        assert_eq!(
            rendered.stats.commands_lowered, 0,
            "nested overflow scroll frame {frame_num} must not re-lower any Picture commands"
        );
        // Frame 6 transitions root_layer out of Cherenkov's 5-frame volatile root-scroll streak;
        // subsequent nested overflow scroll frames compose ONLY overflow_layer with strictly
        // bounded partial damage (~66x66 px out of 256x256 px).
        if idx > 0 {
            assert_eq!(
                rendered.stats.layers_composed, 1,
                "only the scrolling overflow container should be composed on frame {frame_num}, got {:?}",
                rendered.stats
            );
            assert!(
                rendered.stats.damaged_surface_pixels > 0
                    && rendered.stats.damaged_surface_pixels < (256 * 256) / 8,
                "nested overflow scroll frame {frame_num} must keep damage strictly bounded (< 8192 px), got {:?}",
                rendered.stats
            );
        }

        let rb = compositor
            .readback_working_pixels()
            .expect("readback overflow scroll frame");
        assert_color_near(
            pixel_at(&rb, 48, 76),
            *top_expected,
            0.03,
            &format!("overflow frame {frame_num} top half"),
        );
        assert_color_near(
            pixel_at(&rb, 48, 108),
            *bottom_expected,
            0.03,
            &format!("overflow frame {frame_num} bottom half"),
        );
        // Outside overflow container: fixed badge and right-side document cyan band remain intact.
        assert_color_near(
            pixel_at(&rb, 216, 32),
            fixed_white,
            0.03,
            &format!("overflow frame {frame_num} fixed badge intact"),
        );
        assert_color_near(
            pixel_at(&rb, 200, 80),
            band_colors[4],
            0.03,
            &format!("overflow frame {frame_num} sibling document cyan band intact"),
        );
    }

    compositor.shutdown().expect("clean compositor shutdown");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end fling deceleration and top/bottom overscroll spring-back verification on Tesla T4"
)]
fn fling_deceleration_and_overscroll_spring_back_settle_monotonically_on_tesla_t4() {
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(128, 128, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let mut tree = CompositedLayerTree::new();
    let proc_a = process_id(1);
    let root_scroll = scroll_id(1);
    let root_layer = layer_id(1);

    let max_overscroll = 60.0;
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: root_scroll,
        owner_process: proc_a,
        parent: None,
        kind: ScrollNodeKind::RootViewport(
            RootViewportNode::new(Size::new(128.0, 128.0), Size::new(128.0, 512.0))
                .with_overscroll_behavior(OverscrollBehavior::RubberBand {
                    max_overscroll,
                    resistance: 0.4,
                }),
        ),
    })
    .expect("add root rubber-band viewport");

    let doc_picture = Picture::record(|r| {
        r.fill(
            Rect::new(0.0, 0.0, 128.0, 128.0),
            WorkingColor::new([0.0, 0.0, 1.0, 1.0]),
        );
        r.fill(
            Rect::new(0.0, 128.0, 128.0, 256.0),
            WorkingColor::new([0.0, 1.0, 0.0, 1.0]),
        );
        r.fill(
            Rect::new(0.0, 256.0, 128.0, 512.0),
            WorkingColor::new([1.0, 0.0, 0.0, 1.0]),
        );
    });
    tree.add_layer(
        CompositedLayerDescriptor::new(root_layer, proc_a, None, Rect::new(0.0, 0.0, 128.0, 128.0))
            .with_masks_to_bounds(true)
            .with_scroll_node(Some(root_scroll))
            .with_picture(doc_picture),
    )
    .expect("add root layer");
    tree.commit_to_compositor(&compositor)
        .expect("commit initial fling scene");

    // 1. In-bounds fling deceleration: position rises monotonically, speed drops strictly monotonically.
    let mut frame = 1_u64;
    tree.start_fling(root_scroll, Vec2::new(0.0, 500.0), vsync_timestamp(frame))
        .expect("start in-bounds fling");
    let mut previous_offset_y = 0.0_f64;
    let mut previous_velocity_y = 500.0_f64;
    let mut fling_ticks = 0_u32;
    loop {
        frame += 1;
        let still_active = tree
            .advance_animations(vsync_timestamp(frame))
            .expect("advance fling");
        let offset = tree.scrolling().scroll_offset(root_scroll).expect("offset");
        let vel = tree
            .scrolling()
            .scroll_velocity(root_scroll)
            .expect("velocity");
        assert!(
            offset.y >= previous_offset_y,
            "in-bounds fling position must advance monotonically: prev={previous_offset_y}, cur={}",
            offset.y
        );
        assert!(
            vel.y <= previous_velocity_y,
            "in-bounds fling speed must decay monotonically: prev={previous_velocity_y}, cur={}",
            vel.y
        );
        let commit = tree
            .commit_to_compositor(&compositor)
            .expect("commit fling frame");
        assert_eq!(commit.contents_updated, 0);
        if fling_ticks < 3 {
            let _ = compositor
                .render_frame()
                .expect("render fling frame on GPU");
        }
        previous_offset_y = offset.y;
        previous_velocity_y = vel.y;
        fling_ticks += 1;
        if !still_active {
            break;
        }
        assert!(fling_ticks < 240, "fling must settle within 4 seconds");
    }
    assert!(fling_ticks >= 5, "fling should span multiple 60Hz frames");
    assert!(
        previous_offset_y > 100.0 && previous_offset_y <= 384.0,
        "fling should travel into document bounds, landed at {previous_offset_y}"
    );
    let settled_rb = compositor
        .readback_working_pixels()
        .expect("readback settled fling frame");
    // At scroll_y ~ 153, viewport center (64, 64) samples doc y ~ 217 (green band 128..256).
    assert_color_near(
        pixel_at(&settled_rb, 64, 64),
        [0.0, 1.0, 0.0, 1.0],
        0.03,
        "settled fling lands in green band",
    );

    // 2. Overscroll rubber-band past bottom bound (max_y = 384) and monotonic spring-back.
    let bounds = tree
        .scrolling()
        .scroll_bounds(root_scroll)
        .expect("scroll bounds");
    assert_eq!(bounds.max, Vec2::new(0.0, 384.0));

    frame += 1;
    let overscrolled = tree
        .apply_scroll_delta(root_scroll, Vec2::new(0.0, 350.0), vsync_timestamp(frame))
        .expect("drag into bottom overscroll");
    assert!(
        overscrolled.y > bounds.max.y && overscrolled.y <= bounds.max.y + max_overscroll,
        "rubber-band overscroll must stay within (max, max + max_overscroll], got {overscrolled:?}"
    );

    let mut prev_excursion = overscrolled.y - bounds.max.y;
    let mut spring_ticks = 0_u32;
    loop {
        frame += 1;
        let still_active = tree
            .advance_animations(vsync_timestamp(frame))
            .expect("advance overscroll spring-back");
        let cur = tree.scrolling().scroll_offset(root_scroll).expect("offset");
        let excursion = cur.y - bounds.max.y;
        assert!(
            excursion >= 0.0,
            "critically damped spring-back must not overshoot below max bound: cur={}",
            cur.y
        );
        assert!(
            excursion <= prev_excursion + 1e-9,
            "overscroll spring-back excursion must decrease monotonically: prev={prev_excursion}, cur={excursion}"
        );
        let commit = tree
            .commit_to_compositor(&compositor)
            .expect("commit spring-back frame");
        assert_eq!(commit.contents_updated, 0);
        if spring_ticks < 3 {
            let _ = compositor
                .render_frame()
                .expect("render spring-back frame on GPU");
        }
        prev_excursion = excursion;
        spring_ticks += 1;
        if !still_active {
            break;
        }
        assert!(spring_ticks < 180, "spring-back must settle cleanly");
    }
    assert!(spring_ticks >= 3, "spring-back should span multiple frames");
    assert_eq!(
        tree.scrolling()
            .scroll_offset(root_scroll)
            .expect("final offset"),
        bounds.max,
        "spring-back must settle to exact clamped max bound"
    );

    // 3. Negative overscroll past top bound (min_y = 0) springs back monotonically to 0.0.
    frame += 1;
    tree.apply_scroll_delta(root_scroll, Vec2::new(0.0, -450.0), vsync_timestamp(frame))
        .expect("drag past top bound");
    let top_overscroll = tree.scrolling().scroll_offset(root_scroll).expect("offset");
    assert!(
        top_overscroll.y < 0.0 && top_overscroll.y >= -max_overscroll,
        "top rubber-band overscroll must stay within [-max_overscroll, 0), got {top_overscroll:?}"
    );
    let mut prev_abs = top_overscroll.y.abs();
    let mut top_ticks = 0_u32;
    loop {
        frame += 1;
        let active = tree
            .advance_animations(vsync_timestamp(frame))
            .expect("advance top spring-back");
        let cur = tree.scrolling().scroll_offset(root_scroll).expect("offset");
        assert!(cur.y <= 0.0, "top spring-back must not overshoot positive");
        assert!(
            cur.y.abs() <= prev_abs + 1e-9,
            "top spring-back must decay monotonically"
        );
        prev_abs = cur.y.abs();
        top_ticks += 1;
        if !active {
            break;
        }
        assert!(top_ticks < 180, "top spring-back must settle");
    }
    assert_eq!(
        tree.scrolling()
            .scroll_offset(root_scroll)
            .expect("settled top"),
        Vec2::ZERO
    );

    compositor.shutdown().expect("clean compositor shutdown");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies scrolled-space hit-testing before, during, and after scrolling across sticky, fixed, transform, and clip layers"
)]
fn scrolled_space_hit_testing_across_scroll_sticky_fixed_transforms_and_clips() {
    let mut tree = CompositedLayerTree::new();
    let proc_a = process_id(1);

    let root_scroll = scroll_id(1);
    let sticky_scroll = scroll_id(2);
    let fixed_scroll = scroll_id(3);
    let overflow_scroll = scroll_id(4);

    let root_layer = layer_id(10);
    let sticky_layer = layer_id(20);
    let fixed_layer = layer_id(30);
    let overflow_layer = layer_id(40);
    let overflow_item = layer_id(41);
    let rounded_card = layer_id(50);
    let transformed_button = layer_id(60);

    tree.add_scroll_node(ScrollNodeDescriptor {
        id: root_scroll,
        owner_process: proc_a,
        parent: None,
        kind: ScrollNodeKind::RootViewport(RootViewportNode::new(
            Size::new(300.0, 300.0),
            Size::new(300.0, 900.0),
        )),
    })
    .expect("root scroll");
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: sticky_scroll,
        owner_process: proc_a,
        parent: Some(root_scroll),
        kind: ScrollNodeKind::Sticky(StickyNode::new(
            Rect::new(0.0, 50.0, 200.0, 80.0),
            Rect::new(0.0, 50.0, 200.0, 220.0),
            StickyInsets::top(10.0),
        )),
    })
    .expect("sticky scroll");
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: fixed_scroll,
        owner_process: proc_a,
        parent: Some(root_scroll),
        kind: ScrollNodeKind::Fixed(FixedNode::new(Rect::new(220.0, 20.0, 280.0, 60.0))),
    })
    .expect("fixed scroll");
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: overflow_scroll,
        owner_process: proc_a,
        parent: Some(root_scroll),
        kind: ScrollNodeKind::OverflowScroll(OverflowScrollNode::new(
            Rect::new(20.0, 120.0, 180.0, 220.0),
            Size::new(160.0, 400.0),
        )),
    })
    .expect("overflow scroll");

    tree.add_layer(
        CompositedLayerDescriptor::new(root_layer, proc_a, None, Rect::new(0.0, 0.0, 300.0, 300.0))
            .with_masks_to_bounds(true)
            .with_scroll_node(Some(root_scroll)),
    )
    .expect("root layer");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            sticky_layer,
            proc_a,
            Some(root_layer),
            Rect::new(0.0, 50.0, 200.0, 80.0),
        )
        .with_z_order(10)
        .with_scroll_node(Some(sticky_scroll)),
    )
    .expect("sticky layer");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            fixed_layer,
            proc_a,
            Some(root_layer),
            Rect::new(220.0, 20.0, 280.0, 60.0),
        )
        .with_z_order(20)
        .with_scroll_node(Some(fixed_scroll)),
    )
    .expect("fixed layer");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            overflow_layer,
            proc_a,
            Some(root_layer),
            Rect::new(20.0, 120.0, 180.0, 220.0),
        )
        .with_masks_to_bounds(true)
        .with_z_order(5)
        .with_scroll_node(Some(overflow_scroll)),
    )
    .expect("overflow layer");
    // Child item inside overflow container spanning y=80..180 in overflow content space.
    tree.add_layer(
        CompositedLayerDescriptor::new(
            overflow_item,
            proc_a,
            Some(overflow_layer),
            Rect::new(10.0, 80.0, 150.0, 180.0),
        )
        .with_z_order(1),
    )
    .expect("overflow item");
    // Rounded-rect clipped card at (200, 120)..(280, 200) with 24px corner radius.
    tree.add_layer(
        CompositedLayerDescriptor::new(
            rounded_card,
            proc_a,
            Some(root_layer),
            Rect::new(200.0, 120.0, 280.0, 200.0),
        )
        .with_rounded_clip(Some(RoundedRect::from_rect(
            Rect::new(0.0, 0.0, 80.0, 80.0),
            RoundedRectRadii::from_single_radius(24.0),
        )))
        .with_z_order(6),
    )
    .expect("rounded card");
    // 2x scaled button centered at anchor (0.5, 0.5) on bounds (200, 230)..(240, 250) ->
    // effective box spans (180..260, 220..260) in document space.
    tree.add_layer(
        CompositedLayerDescriptor::new(
            transformed_button,
            proc_a,
            Some(root_layer),
            Rect::new(200.0, 230.0, 240.0, 250.0),
        )
        .with_anchor_point(Point::new(0.5, 0.5))
        .with_transform(Affine::scale(2.0))
        .with_z_order(7),
    )
    .expect("transformed button");

    // --- Before scrolling (root_y = 0, overflow_y = 0) ---
    let hit_sticky_0 = tree
        .hit_test(Point::new(50.0, 65.0))
        .expect("hit sticky before scroll");
    assert_eq!(hit_sticky_0.layer_id, sticky_layer);
    assert_eq!(hit_sticky_0.scroll_node_id, Some(sticky_scroll));
    assert!((hit_sticky_0.local_point.x - 50.0).abs() < 1e-6);
    assert!((hit_sticky_0.local_point.y - 15.0).abs() < 1e-6);

    let hit_fixed_0 = tree
        .hit_test(Point::new(245.0, 35.0))
        .expect("hit fixed before scroll");
    assert_eq!(hit_fixed_0.layer_id, fixed_layer);
    assert_eq!(hit_fixed_0.scroll_node_id, Some(fixed_scroll));
    assert!((hit_fixed_0.local_point.x - 25.0).abs() < 1e-6);
    assert!((hit_fixed_0.local_point.y - 15.0).abs() < 1e-6);

    // Overflow item extends from y=80..180 inside overflow (clip height 100 -> viewport y=200..220 visible).
    // Point (60, 210) hits overflow_item at local (30, 10).
    let hit_item_0 = tree
        .hit_test(Point::new(60.0, 210.0))
        .expect("hit visible part of overflow item");
    assert_eq!(hit_item_0.layer_id, overflow_item);
    assert_eq!(hit_item_0.scroll_node_id, Some(overflow_scroll));
    assert!((hit_item_0.local_point.x - 30.0).abs() < 1e-6);
    assert!((hit_item_0.local_point.y - 10.0).abs() < 1e-6);

    // Point (60, 230) is inside overflow_item's unclipped extent (y=110) but OUTSIDE
    // overflow_layer's masks_to_bounds clip (viewport bottom y=220) -> must hit root_layer!
    let clipped_out = tree
        .hit_test(Point::new(60.0, 230.0))
        .expect("clipped overflow child falls through to root");
    assert_eq!(clipped_out.layer_id, root_layer);
    assert_eq!(clipped_out.scroll_node_id, Some(root_scroll));
    assert!((clipped_out.local_point.y - 230.0).abs() < 1e-6);

    // Rounded clip excludes top-left corner (202, 122), falls through to root_layer; center (240, 160) hits card.
    let corner_miss = tree
        .hit_test(Point::new(202.0, 122.0))
        .expect("rounded corner falls through");
    assert_eq!(corner_miss.layer_id, root_layer);
    let card_hit = tree
        .hit_test(Point::new(240.0, 160.0))
        .expect("rounded card center hits");
    assert_eq!(card_hit.layer_id, rounded_card);
    assert!((card_hit.local_point.x - 40.0).abs() < 1e-6);
    assert!((card_hit.local_point.y - 40.0).abs() < 1e-6);

    // 2x scaled button at anchor (0.5, 0.5) maps viewport (190, 230) -> local (5, 5).
    let scaled_hit = tree
        .hit_test(Point::new(190.0, 230.0))
        .expect("hit 2x scaled button");
    assert_eq!(scaled_hit.layer_id, transformed_button);
    assert!((scaled_hit.local_point.x - 5.0).abs() < 1e-6);
    assert!((scaled_hit.local_point.y - 5.0).abs() < 1e-6);

    // --- During scroll (root_y = 100, overflow_y = 60) ---
    tree.apply_scroll_delta(root_scroll, Vec2::new(0.0, 100.0), vsync_timestamp(1))
        .expect("scroll root to 100");
    tree.apply_scroll_delta(overflow_scroll, Vec2::new(0.0, 60.0), vsync_timestamp(1))
        .expect("scroll overflow to 60");

    // Sticky header is now stuck at viewport y=10..40!
    let hit_sticky_1 = tree
        .hit_test(Point::new(50.0, 25.0))
        .expect("hit stuck sticky header");
    assert_eq!(hit_sticky_1.layer_id, sticky_layer);
    assert_eq!(hit_sticky_1.scroll_node_id, Some(sticky_scroll));
    assert!((hit_sticky_1.local_point.y - 15.0).abs() < 1e-6);

    // Fixed badge is STILL at viewport (220..280, 20..60).
    let hit_fixed_1 = tree
        .hit_test(Point::new(245.0, 35.0))
        .expect("hit fixed during scroll");
    assert_eq!(hit_fixed_1.layer_id, fixed_layer);
    assert!((hit_fixed_1.local_point.x - 25.0).abs() < 1e-6);
    assert!((hit_fixed_1.local_point.y - 15.0).abs() < 1e-6);

    // Overflow container moved to viewport y=20..120; overflow scrolled by 60 ->
    // overflow_item (y=80..180) now starts at overflow-local y=20 -> viewport y=40..120 (clipped at 120).
    // Click at viewport (60, 70): overflow-local y=50, content y=110 -> item local y=30!
    let hit_item_1 = tree
        .hit_test(Point::new(60.0, 70.0))
        .expect("hit scrolled overflow item");
    assert_eq!(hit_item_1.layer_id, overflow_item);
    assert_eq!(hit_item_1.scroll_node_id, Some(overflow_scroll));
    assert!((hit_item_1.local_point.x - 30.0).abs() < 1e-6);
    assert!((hit_item_1.local_point.y - 30.0).abs() < 1e-6);

    // --- After sticky containing block pushes out (root_y = 250) ---
    tree.apply_scroll_delta(root_scroll, Vec2::new(0.0, 150.0), vsync_timestamp(2))
        .expect("scroll root to 250");
    // Sticky header is at doc y=190..220 -> viewport y=-60..-30 (off-screen).
    // Viewport (50, 25) now hits root_layer at scrolled doc y=275!
    let hit_doc_after = tree
        .hit_test(Point::new(50.0, 25.0))
        .expect("hit root doc after sticky pushed out");
    assert_eq!(hit_doc_after.layer_id, root_layer);
    assert_eq!(hit_doc_after.scroll_node_id, Some(root_scroll));
    assert!((hit_doc_after.local_point.y - 275.0).abs() < 1e-6);

    // Non-finite query points return None cleanly.
    assert!(tree.hit_test(Point::new(f64::NAN, 10.0)).is_none());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end GraphicsLayer blur, backdrop blur, opacity, and NV12 video verification on Tesla T4"
)]
fn graphics_layer_properties_blur_backdrop_opacity_and_external_frames_on_tesla_t4() {
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(128, 128, 16.0).with_clear_color(WorkingColor::BLACK),
    );
    let mut tree = CompositedLayerTree::new();
    let proc_a = process_id(1);
    let bg_layer = layer_id(1);
    let glass_layer = layer_id(2);
    let video_layer = layer_id(3);

    // Split HDR background for backdrop blur verification.
    let split_bg = Picture::record(|r| {
        r.fill(
            Rect::new(0.0, 0.0, 64.0, 128.0),
            WorkingColor::new([4.0, 4.0, 4.0, 1.0]),
        );
        r.fill(
            Rect::new(64.0, 0.0, 128.0, 128.0),
            WorkingColor::new([0.2, 0.2, 0.2, 1.0]),
        );
    });

    // External NV12 YUV video frame (32x32 pure BT.709 white: Y=235, Cb=128, Cr=128).
    let y_bytes = vec![235_u8; 32 * 32];
    let uv_bytes = vec![128_u8; 16 * 16 * 2];
    let y_tex = upload_texture_2d(
        compositor.device(),
        compositor.queue(),
        "scroll-test-nv12-y",
        (32, 32),
        wgpu::TextureFormat::R8Uint,
        1,
        &y_bytes,
    );
    let uv_tex = upload_texture_2d(
        compositor.device(),
        compositor.queue(),
        "scroll-test-nv12-uv",
        (16, 16),
        wgpu::TextureFormat::Rg8Uint,
        2,
        &uv_bytes,
    );

    tree.add_layer(
        CompositedLayerDescriptor::new(bg_layer, proc_a, None, Rect::new(0.0, 0.0, 128.0, 128.0))
            .with_z_order(0)
            .with_picture(split_bg),
    )
    .expect("add bg");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            glass_layer,
            proc_a,
            None,
            Rect::new(16.0, 16.0, 112.0, 64.0),
        )
        .with_rounded_clip(Some(RoundedRect::from_rect(
            Rect::new(0.0, 0.0, 96.0, 48.0),
            RoundedRectRadii::from_single_radius(8.0),
        )))
        .with_backdrop_blur(Some(4.0))
        .with_z_order(5),
    )
    .expect("add glass backdrop blur layer");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            video_layer,
            proc_a,
            None,
            Rect::new(80.0, 80.0, 112.0, 112.0),
        )
        .with_opacity(0.5)
        .with_z_order(10)
        .with_external_yuv(
            y_tex,
            uv_tex,
            FrameColor::BT709_VIDEO,
            Some(FrameRate::FAST),
        ),
    )
    .expect("add external yuv layer");

    tree.commit_to_compositor(&compositor)
        .expect("commit visual properties scene");
    let rb = compositor
        .readback_working_pixels()
        .expect("readback visual properties");

    // Backdrop blur softens the seam at (64, 40) toward midpoint(4.0, 0.2) = 2.1.
    let seam = pixel_at(&rb, 64, 40);
    assert!(
        seam[0] > 1.2 && seam[0] < 3.0,
        "backdrop blur seam at (64,40) should blend HDR left and dim right, got {seam:?}"
    );
    // 0.5-opacity white NV12 video over 0.2 gray background blends to ~0.6.
    let video_px = pixel_at(&rb, 96, 96);
    assert!(
        (video_px[0] - 0.6).abs() < 0.1 && (video_px[1] - 0.6).abs() < 0.1,
        "half-opacity white NV12 over 0.2 bg should blend near 0.6, got {video_px:?}"
    );

    // Update blur_radius dynamically without touching Picture content.
    let mut updated_bg = *tree.layer_properties(bg_layer).expect("bg props");
    updated_bg.blur_radius = Some(3.0);
    tree.update_layer_properties(bg_layer, updated_bg)
        .expect("update blur radius");
    let diff = tree
        .commit_to_compositor(&compositor)
        .expect("commit blur update");
    assert_eq!(diff.contents_updated, 0);
    assert_eq!(diff.operations_committed, 1);

    compositor.shutdown().expect("clean compositor shutdown");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive negative validation and multi-process crash revocation verification on Tesla T4"
)]
fn negative_validation_and_process_crash_revocation_on_tesla_t4() {
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(128, 128, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let mut tree = CompositedLayerTree::new();

    let proc_survivor = process_id(1);
    let proc_crashed = process_id(2);

    let root_scroll = scroll_id(1);
    let crashed_overflow = scroll_id(2);
    let crashed_child_scroll = scroll_id(3);

    let survivor_layer = layer_id(10);
    let crashed_box_layer = layer_id(20);
    let crashed_video_layer = layer_id(21);

    // Negative validation: NaN/inf inputs, cycles, non-scrollable nodes, non-monotonic timestamps.
    assert!(ScrollNodeId::from_u64(0).is_none());
    assert!(matches!(
        tree.add_scroll_node(ScrollNodeDescriptor {
            id: root_scroll,
            owner_process: proc_survivor,
            parent: None,
            kind: ScrollNodeKind::RootViewport(RootViewportNode::new(
                Size::new(f64::NAN, 128.0),
                Size::new(128.0, 256.0),
            )),
        }),
        Err(ScrollingError::InvalidParameter(_))
    ));

    tree.add_scroll_node(ScrollNodeDescriptor {
        id: root_scroll,
        owner_process: proc_survivor,
        parent: None,
        kind: ScrollNodeKind::RootViewport(RootViewportNode::new(
            Size::new(128.0, 128.0),
            Size::new(128.0, 384.0),
        )),
    })
    .expect("add survivor root scroll");
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: crashed_overflow,
        owner_process: proc_crashed,
        parent: Some(root_scroll),
        kind: ScrollNodeKind::OverflowScroll(OverflowScrollNode::new(
            Rect::new(64.0, 0.0, 128.0, 64.0),
            Size::new(64.0, 192.0),
        )),
    })
    .expect("add crashed overflow scroll");
    tree.add_scroll_node(ScrollNodeDescriptor {
        id: crashed_child_scroll,
        owner_process: proc_crashed,
        parent: Some(crashed_overflow),
        kind: ScrollNodeKind::Fixed(FixedNode::new(Rect::new(64.0, 0.0, 128.0, 64.0))),
    })
    .expect("add crashed fixed scroll");

    // Cycle rejection in scroll tree.
    assert!(matches!(
        tree.scrolling_mut()
            .reparent_node(crashed_overflow, Some(crashed_child_scroll)),
        Err(ScrollingError::ScrollCycleDetected { .. })
    ));
    // Non-scrollable node rejects deltas and flings cleanly.
    assert!(matches!(
        tree.apply_scroll_delta(
            crashed_child_scroll,
            Vec2::new(0.0, 10.0),
            vsync_timestamp(1)
        ),
        Err(ScrollingError::NodeNotScrollable(_))
    ));
    assert!(matches!(
        tree.start_fling(
            crashed_child_scroll,
            Vec2::new(0.0, 100.0),
            vsync_timestamp(1)
        ),
        Err(ScrollingError::NodeNotScrollable(_))
    ));
    // NaN / Infinity deltas and velocities rejected cleanly.
    assert!(matches!(
        tree.apply_scroll_delta(root_scroll, Vec2::new(f64::NAN, 0.0), vsync_timestamp(1)),
        Err(ScrollingError::InvalidParameter(_))
    ));
    assert!(matches!(
        tree.apply_scroll_delta(
            root_scroll,
            Vec2::new(0.0, f64::INFINITY),
            vsync_timestamp(1)
        ),
        Err(ScrollingError::InvalidParameter(_))
    ));
    assert!(matches!(
        tree.start_fling(
            root_scroll,
            Vec2::new(f64::NEG_INFINITY, 0.0),
            vsync_timestamp(1)
        ),
        Err(ScrollingError::InvalidParameter(_))
    ));
    // Invalid GraphicsLayer opacity rejected cleanly.
    let mut bad_props = GraphicsLayerProperties::with_bounds(Rect::new(0.0, 0.0, 64.0, 64.0));
    bad_props.opacity = 1.5;
    assert!(matches!(
        tree.add_layer(CompositedLayerDescriptor {
            id: layer_id(999),
            owner_process: proc_survivor,
            parent: None,
            properties: bad_props,
            content: LayerBackingContent::None,
        }),
        Err(ScrollingError::InvalidParameter(_))
    ));

    // Attach survivor layer (blue) and crashed process layers (red box + green RGB video).
    let green_rgba: Vec<u8> = [0_u8, 255, 0, 255].repeat(32 * 32);
    let green_tex = upload_texture_2d(
        compositor.device(),
        compositor.queue(),
        "crashed-proc-rgb",
        (32, 32),
        wgpu::TextureFormat::Rgba8Unorm,
        4,
        &green_rgba,
    );

    tree.add_layer(
        CompositedLayerDescriptor::new(
            survivor_layer,
            proc_survivor,
            None,
            Rect::new(0.0, 0.0, 128.0, 128.0),
        )
        .with_masks_to_bounds(true)
        .with_scroll_node(Some(root_scroll))
        .with_picture(solid_rect_picture(
            Rect::new(0.0, 0.0, 128.0, 384.0),
            WorkingColor::new([0.0, 0.0, 1.0, 1.0]),
        )),
    )
    .expect("add survivor layer");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            crashed_box_layer,
            proc_crashed,
            Some(survivor_layer),
            Rect::new(64.0, 0.0, 128.0, 64.0),
        )
        .with_masks_to_bounds(true)
        .with_z_order(10)
        .with_scroll_node(Some(crashed_overflow))
        .with_picture(solid_rect_picture(
            Rect::new(0.0, 0.0, 64.0, 192.0),
            WorkingColor::new([1.0, 0.0, 0.0, 1.0]),
        )),
    )
    .expect("add crashed box layer");
    tree.add_layer(
        CompositedLayerDescriptor::new(
            crashed_video_layer,
            proc_crashed,
            Some(survivor_layer),
            Rect::new(64.0, 64.0, 96.0, 96.0),
        )
        .with_z_order(11)
        .with_external_rgb(green_tex, RgbAlpha::Opaque, FrameColor::SRGB),
    )
    .expect("add crashed video layer");

    tree.commit_to_compositor(&compositor)
        .expect("commit multi-process scene");
    let before = compositor
        .readback_working_pixels()
        .expect("readback before crash");
    assert_color_near(
        pixel_at(&before, 32, 32),
        [0.0, 0.0, 1.0, 1.0],
        0.03,
        "survivor blue",
    );
    assert_color_near(
        pixel_at(&before, 96, 32),
        [1.0, 0.0, 0.0, 1.0],
        0.03,
        "crashed red",
    );
    assert!(
        pixel_at(&before, 80, 80)[1] > 0.85,
        "crashed green video visible before revocation"
    );
    assert_eq!(
        tree.hit_test(Point::new(96.0, 32.0)).map(|h| h.layer_id),
        Some(crashed_box_layer)
    );

    // Process B crashes -> atomic revocation removes all scroll nodes, composited layers,
    // and GPU frame producers owned by proc_crashed without touching proc_survivor.
    let revoked = tree
        .revoke_process(proc_crashed, &compositor)
        .expect("atomic crash revocation");
    assert_eq!(revoked.process, proc_crashed);
    assert_eq!(revoked.removed_scroll_nodes, 2);
    assert_eq!(revoked.removed_layers, 2);
    assert_eq!(revoked.compositor_report.removed_layers, 2);
    assert_eq!(revoked.compositor_report.retired_frame_producers, 1);

    assert!(!tree.scrolling().contains_node(crashed_overflow));
    assert!(!tree.scrolling().contains_node(crashed_child_scroll));
    assert!(tree.scrolling().contains_node(root_scroll));
    assert!(!tree.contains_layer(crashed_box_layer));
    assert!(!tree.contains_layer(crashed_video_layer));
    assert!(tree.contains_layer(survivor_layer));
    assert_eq!(
        compositor
            .process_layer_count(proc_crashed)
            .expect("crashed count"),
        0
    );
    assert_eq!(
        compositor
            .process_layer_count(proc_survivor)
            .expect("survivor count"),
        1
    );

    // Hit-test no longer hits crashed process layers and falls through to survivor.
    let post_hit = tree
        .hit_test(Point::new(96.0, 32.0))
        .expect("hit survivor after revocation");
    assert_eq!(post_hit.layer_id, survivor_layer);
    assert_eq!(post_hit.owner_process, proc_survivor);

    // GPU frame after crash revocation shows only survivor blue pixels and continues scrolling!
    let after = compositor
        .readback_working_pixels()
        .expect("readback after crash");
    assert_color_near(
        pixel_at(&after, 96, 32),
        [0.0, 0.0, 1.0, 1.0],
        0.03,
        "crashed red revoked, survivor blue uncovered",
    );
    assert_color_near(
        pixel_at(&after, 80, 80),
        [0.0, 0.0, 1.0, 1.0],
        0.03,
        "crashed video revoked, survivor blue uncovered",
    );

    // Surviving process keeps async scrolling smoothly after crash recovery.
    tree.apply_scroll_delta(root_scroll, Vec2::new(0.0, 64.0), vsync_timestamp(2))
        .expect("scroll survivor after peer crash");
    let commit_after = tree
        .commit_to_compositor(&compositor)
        .expect("commit survivor scroll");
    assert_eq!(commit_after.scroll_offsets_updated, 1);
    assert_eq!(commit_after.contents_updated, 0);

    // Standalone ScrollingTree::commit_to_compositor also commits without rebuilding Pictures.
    let mut standalone = ScrollingTree::new();
    standalone
        .add_node(ScrollNodeDescriptor {
            id: root_scroll,
            owner_process: proc_survivor,
            parent: None,
            kind: ScrollNodeKind::RootViewport(RootViewportNode::new(
                Size::new(128.0, 128.0),
                Size::new(128.0, 384.0),
            )),
        })
        .expect("standalone root");
    standalone
        .bind_layer(root_scroll, Some(survivor_layer))
        .expect("bind layer");
    standalone
        .apply_scroll_delta(root_scroll, Vec2::new(0.0, 32.0), vsync_timestamp(3))
        .expect("standalone scroll");
    let standalone_report = standalone
        .commit_to_compositor(&compositor)
        .expect("standalone commit");
    assert_eq!(standalone_report.scroll_offsets_updated, 1);
    assert_eq!(standalone_report.contents_updated, 0);

    compositor.shutdown().expect("clean compositor shutdown");
}

#[test]
fn failed_commit_retains_staged_content_for_retry_on_tesla_t4() {
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(64, 64, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let mut tree = CompositedLayerTree::new();
    let proc_a = process_id(1);
    let good_layer = layer_id(101);
    let bad_layer = layer_id(102);

    let red = [1.0, 0.0, 0.0, 1.0];
    tree.add_layer(
        CompositedLayerDescriptor::new(good_layer, proc_a, None, Rect::new(0.0, 0.0, 64.0, 64.0))
            .with_picture(solid_rect_picture(
                Rect::new(0.0, 0.0, 64.0, 64.0),
                WorkingColor::new(red),
            )),
    )
    .expect("add good layer");

    // Stage an invalid ExternalRgb texture format (`R8Uint` is rejected by ExternalFrame::rgb)
    // in the same commit batch to force an atomic PageCompositor commit failure.
    let invalid_rgb_tex = upload_texture_2d(
        compositor.device(),
        compositor.queue(),
        "invalid-rgb-format",
        (16, 16),
        wgpu::TextureFormat::R8Uint,
        1,
        &vec![128_u8; 16 * 16],
    );
    tree.add_layer(
        CompositedLayerDescriptor::new(bad_layer, proc_a, None, Rect::new(0.0, 0.0, 16.0, 16.0))
            .with_external_rgb(invalid_rgb_tex, RgbAlpha::Opaque, FrameColor::SRGB),
    )
    .expect("add bad layer");

    assert!(
        matches!(
            tree.commit_to_compositor(&compositor),
            Err(ScrollingError::Compositor(
                CompositorError::InvalidExternalFrame(_)
            ))
        ),
        "invalid external RGB texture must fail atomic commit"
    );
    assert_eq!(
        compositor.live_layer_count().expect("live count"),
        0,
        "failed commit must leave PageCompositor untouched"
    );

    // Remove only the offending layer without re-staging good_layer's Picture, then retry.
    tree.remove_layer(bad_layer).expect("remove bad layer");
    let retry_report = tree
        .commit_to_compositor(&compositor)
        .expect("retry commit succeeds with preserved staged content");
    assert_eq!(retry_report.layers_created, 1);
    assert_eq!(
        retry_report.contents_updated, 1,
        "good_layer's staged Picture must survive the earlier failed commit"
    );

    let rb = compositor
        .readback_working_pixels()
        .expect("readback retried commit");
    assert_color_near(
        pixel_at(&rb, 32, 32),
        red,
        0.03,
        "retried commit renders good_layer's preserved red Picture",
    );

    compositor.shutdown().expect("clean compositor shutdown");
}
