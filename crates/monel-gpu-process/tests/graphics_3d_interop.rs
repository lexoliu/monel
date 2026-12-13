//! Real Tesla T4 Vulkan GPU integration tests for zero-copy 3D graphics
//! (`SwapChain3D` + `WebGlExternalSurface`) composition into Cherenkov's
//! `PageCompositor` on Monel's single `SharedDevice`.

#![cfg(feature = "rendering")]

use std::num::NonZeroU64;
use std::sync::{Mutex, MutexGuard, OnceLock};

use bytemuck::{Pod, Zeroable};
use cherenkov::kurbo::{Affine, Rect, RoundedRect, RoundedRectRadii};
use cherenkov::{Draw, Picture, Readback, WorkingColor};
use cherenkov_gpu::interop::{FrameColor, OutputAlpha, OutputColor, RgbAlpha, SharedDevice};
use monel_gpu_process::compositor::{
    CompositorConfig, CompositorLayerId, CompositorTransaction, PageCompositor, WebContentProcessId,
};
use monel_gpu_process::graphics3d::{
    ColorFormat3D, DepthStencilFormat3D, FrameColor3D, Graphics3DError, Graphics3DSurfaceRegistry,
    SharedTextureSurfaceHandle, Surface3DConfig, Surface3DId, SwapChain3D, WebGlExternalSurface,
};
use wgpu::util::DeviceExt;

const SCENE_3D_WGSL: &str = include_str!("../src/shaders/scene_3d_test.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Vertex3D {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SceneUniforms {
    mvp: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    light_dir_ambient: [f32; 4],
    view_pos_shininess: [f32; 4],
    specular_alpha: [f32; 4],
}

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
            PageCompositor::create_shared_device()
                .expect("open shared Vulkan device for 3D interop tests")
        })
        .clone()
}

fn new_compositor(config: CompositorConfig) -> PageCompositor {
    PageCompositor::new(config, shared_device()).expect("create PageCompositor on SharedDevice")
}

fn layer_id(raw: u64) -> CompositorLayerId {
    CompositorLayerId::new(NonZeroU64::new(raw).expect("non-zero layer id"))
}

fn process_id(raw: u64) -> WebContentProcessId {
    WebContentProcessId::new(NonZeroU64::new(raw).expect("non-zero process id"))
}

fn surface_id(raw: u64) -> Surface3DId {
    Surface3DId::new(NonZeroU64::new(raw).expect("non-zero surface id"))
}

fn pixel_at(readback: &Readback, x: u32, y: u32) -> [f32; 4] {
    let idx = usize::try_from(y * readback.width + x).expect("pixel index fits usize");
    readback.pixels[idx]
}

fn solid_rect_picture(rect: Rect, color: WorkingColor) -> Picture {
    Picture::record(|r| {
        r.fill(rect, color);
    })
}

fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0_f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

fn mat4_translation(tx: f32, ty: f32, tz: f32) -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [tx, ty, tz, 1.0],
    ]
}

fn mat4_rotation_y(radians: f32) -> [[f32; 4]; 4] {
    let (s, c) = radians.sin_cos();
    [
        [c, 0.0, -s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_rotation_x(radians: f32) -> [[f32; 4]; 4] {
    let (s, c) = radians.sin_cos();
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c, s, 0.0],
        [0.0, -s, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Right-handed perspective projection mapping `z_view` in `[-near, -far]` to
/// wgpu NDC depth `[0.0, 1.0]`.
fn mat4_perspective_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far / (near - far), -1.0],
        [0.0, 0.0, (near * far) / (near - far), 0.0],
    ]
}

struct CubeFace {
    corners: [[f32; 3]; 4],
    normal: [f32; 3],
    color: [f32; 3],
}

/// Builds a unit cube (`[-0.85, 0.85]^3`) with 6 distinct face colors.
///
/// The front face (`+Z`, red) is emitted FIRST and the back face (`-Z`, cyan)
/// is emitted LAST with backface culling disabled on the pipeline, so only real
/// hardware depth testing (`CompareFunction::Less`) prevents the farther back
/// face from overwriting the closer front face.
fn cube_geometry() -> (Vec<Vertex3D>, Vec<u16>) {
    let s = 0.85_f32;
    let faces = [
        // 0: Front (+Z) - Vivid Red (drawn FIRST)
        CubeFace {
            corners: [[-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]],
            normal: [0.0, 0.0, 1.0],
            color: [1.0, 0.06, 0.06],
        },
        // 1: Right (+X) - Vivid Green
        CubeFace {
            corners: [[s, -s, s], [s, -s, -s], [s, s, -s], [s, s, s]],
            normal: [1.0, 0.0, 0.0],
            color: [0.06, 0.95, 0.08],
        },
        // 2: Left (-X) - Vivid Yellow
        CubeFace {
            corners: [[-s, -s, -s], [-s, -s, s], [-s, s, s], [-s, s, -s]],
            normal: [-1.0, 0.0, 0.0],
            color: [0.95, 0.90, 0.06],
        },
        // 3: Top (+Y) - Vivid Blue
        CubeFace {
            corners: [[-s, s, s], [s, s, s], [s, s, -s], [-s, s, -s]],
            normal: [0.0, 1.0, 0.0],
            color: [0.10, 0.30, 1.0],
        },
        // 4: Bottom (-Y) - Vivid Magenta
        CubeFace {
            corners: [[-s, -s, -s], [s, -s, -s], [s, -s, s], [-s, -s, s]],
            normal: [0.0, -1.0, 0.0],
            color: [0.95, 0.08, 0.92],
        },
        // 5: Back (-Z) - Vivid Cyan (drawn LAST to prove Z-buffer occlusion)
        CubeFace {
            corners: [[s, -s, -s], [-s, -s, -s], [-s, s, -s], [s, s, -s]],
            normal: [0.0, 0.0, -1.0],
            color: [0.06, 0.95, 0.95],
        },
    ];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (face_idx, face) in faces.iter().enumerate() {
        let base = u16::try_from(face_idx * 4).expect("vertex index fits u16");
        for &position in &face.corners {
            vertices.push(Vertex3D {
                position,
                normal: face.normal,
                color: face.color,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

struct CubeRenderer {
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

fn create_cube_pipeline(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    color_format: ColorFormat3D,
    depth_format: DepthStencilFormat3D,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("monel-scene-3d-test-shader"),
        source: wgpu::ShaderSource::Wgsl(SCENE_3D_WGSL.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("cube-pipeline-layout"),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: u64::try_from(size_of::<Vertex3D>()).expect("stride fits u64"),
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 24,
                shader_location: 2,
            },
        ],
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("cube-3d-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(vertex_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            // Disable culling so depth testing alone enforces face occlusion.
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format.wgpu_format(),
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format.wgpu_format(),
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl CubeRenderer {
    fn new(
        device: &wgpu::Device,
        color_format: ColorFormat3D,
        depth_format: DepthStencilFormat3D,
        sample_count: u32,
    ) -> Self {
        let (vertices, indices) = cube_geometry();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube-vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube-indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let initial_uniforms = SceneUniforms::zeroed();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube-uniforms"),
            contents: bytemuck::bytes_of(&initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cube-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cube-uniform-bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let pipeline = create_cube_pipeline(
            device,
            &bind_group_layout,
            color_format,
            depth_format,
            sample_count,
        );

        Self {
            pipeline,
            vertex_buffer,
            index_buffer,
            index_count: u32::try_from(indices.len()).expect("index count fits u32"),
            uniform_buffer,
            bind_group,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_into_swapchain(
        &self,
        swapchain: &mut SwapChain3D,
        yaw_deg: f32,
        pitch_deg: f32,
        clear_color: wgpu::Color,
        light_dir_ambient: [f32; 4],
        specular_alpha: [f32; 4],
        shininess: f32,
    ) -> monel_gpu_process::graphics3d::SubmittedFrame3D {
        let back_buffer = swapchain
            .acquire_back_buffer()
            .expect("acquire 3D swapchain back buffer");
        let (width, height) = back_buffer.size();
        #[allow(clippy::cast_precision_loss)]
        let aspect = width as f32 / height as f32;

        let camera_z = 3.2_f32;
        let model = mat4_mul(
            mat4_rotation_x(pitch_deg.to_radians()),
            mat4_rotation_y(yaw_deg.to_radians()),
        );
        let view = mat4_translation(0.0, 0.0, -camera_z);
        let proj = mat4_perspective_rh(48.0_f32.to_radians(), aspect, 0.1, 20.0);
        let mvp = mat4_mul(proj, mat4_mul(view, model));

        let uniforms = SceneUniforms {
            mvp,
            model,
            light_dir_ambient,
            view_pos_shininess: [0.0, 0.0, camera_z, shininess],
            specular_alpha,
        };

        let shared = swapchain.shared_device();
        shared
            .queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = shared
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cube-3d-render-encoder"),
            });
        {
            let color_attachment = back_buffer.color_attachment(wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear_color),
                store: wgpu::StoreOp::Store,
            });
            let depth_attachment = back_buffer.depth_stencil_attachment(
                Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                None,
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cube-3d-render-pass"),
                color_attachments: &[Some(color_attachment)],
                depth_stencil_attachment: depth_attachment,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
        shared.queue.submit([encoder.finish()]);

        swapchain
            .submit_frame(back_buffer)
            .expect("submit rendered 3D back buffer")
    }
}

fn count_differing_pixels(a: &Readback, b: &Readback, threshold: f32) -> usize {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    a.pixels
        .iter()
        .zip(&b.pixels)
        .filter(|(pa, pb)| {
            (pa[0] - pb[0]).abs() > threshold
                || (pa[1] - pb[1]).abs() > threshold
                || (pa[2] - pb[2]).abs() > threshold
        })
        .count()
}

fn readback_raw_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    bytes_per_pixel: u32,
) -> Vec<u8> {
    let size = texture.size();
    let unpadded_row = size.width * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_row = unpadded_row.div_ceil(align) * align;
    let buffer_size = u64::from(padded_row) * u64::from(size.height);

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("graphics3d-test-readback"),
        size: buffer_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("graphics3d-test-readback-copy"),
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
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(size.height),
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .expect("map_async callback fired")
        .expect("staging buffer mapped");

    let mapped = slice
        .get_mapped_range()
        .expect("mapped staging buffer range");
    let row_len = usize::try_from(unpadded_row).expect("row bytes fit usize");
    let stride = usize::try_from(padded_row).expect("stride fits usize");
    let height = usize::try_from(size.height).expect("height fits usize");
    let mut out = Vec::with_capacity(row_len * height);
    for row in 0..height {
        let start = row * stride;
        out.extend_from_slice(&mapped[start..start + row_len]);
    }
    drop(mapped);
    staging.unmap();
    out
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
        return f32::from_bits((sign << 31) | (0xff << 23) | (frac << 13));
    }
    f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
}

fn readback_rgba16f_texture(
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
            [
                decode_f16(u16::from_le_bytes([chunk[0], chunk[1]])),
                decode_f16(u16::from_le_bytes([chunk[2], chunk[3]])),
                decode_f16(u16::from_le_bytes([chunk[4], chunk[5]])),
                decode_f16(u16::from_le_bytes([chunk[6], chunk[7]])),
            ]
        })
        .collect()
}

fn upload_solid_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    pixel: [u8; 4],
) -> wgpu::Texture {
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
    let count = usize::try_from(width * height).expect("pixel count fits usize");
    let data = pixel.repeat(count);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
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
    texture
}

fn assert_animated_cube_frames(angles_deg: &[f32], frames: &[Readback]) {
    // 1. Every intermediate frame (0, 30, 60, 90 deg) must differ materially.
    for i in 0..frames.len() {
        for j in (i + 1)..frames.len() {
            let changed = count_differing_pixels(&frames[i], &frames[j], 0.04);
            assert!(
                changed > 800,
                "frames {} deg and {} deg must differ significantly, only {changed} pixels differed",
                angles_deg[i],
                angles_deg[j]
            );
        }
    }

    // 2. Depth occlusion at 0 deg: front (+Z) RED face occludes back (-Z) CYAN face.
    let front_center = pixel_at(&frames[0], 96, 88);
    assert!(
        front_center[0] > 0.50
            && front_center[1] < 0.12
            && front_center[2] < 0.12
            && front_center[3] > 0.99,
        "at 0 deg front red face must occlude back cyan face via depth buffer, got {front_center:?}"
    );

    // 3. Depth occlusion at 90 deg: rotated side face (+X green or -X yellow)
    // now faces camera and dominates center instead of red or cyan.
    let rotated_center = pixel_at(&frames[3], 96, 88);
    assert!(
        rotated_center[1] > 0.45 && rotated_center[2] < 0.15 && rotated_center[3] > 0.99,
        "at 90 deg rotated side face must face the camera with high green channel, got {rotated_center:?}"
    );

    // 4. Semi-transparent 2D HTML overlay + rounded-rect clip + backdrop blur.
    let bg_corner = pixel_at(&frames[0], 8, 8);
    let outside_rounded_corner = pixel_at(&frames[0], 25, 129);
    let inside_glass_hud = pixel_at(&frames[0], 96, 154);
    assert!(
        bg_corner[2] < 0.05 && outside_rounded_corner[2] < 0.06,
        "background and clipped rounded corner should stay dark, got bg={bg_corner:?} corner={outside_rounded_corner:?}"
    );
    assert!(
        inside_glass_hud[2] > bg_corner[2] + 0.18 && inside_glass_hud[3] > 0.99,
        "2D glass overlay with backdrop blur must lift luminance inside the rounded rect, got {inside_glass_hud:?}"
    );
}

#[test]
fn animated_3d_cube_renders_four_distinct_frames_with_depth_occlusion_and_2d_glass_overlay() {
    let _gpu = gpu_session();
    let shared = shared_device();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(192, 192, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let proc_3d = process_id(10);
    let layer_3d = layer_id(100);
    let layer_glass = layer_id(101);
    let layer_tint = layer_id(102);

    let overlay_bounds = RoundedRect::from_rect(
        Rect::new(24.0, 128.0, 168.0, 178.0),
        RoundedRectRadii::from_single_radius(14.0),
    );
    let mut setup_tx = CompositorTransaction::new();
    setup_tx
        .create_layer(layer_3d, proc_3d, None)
        .create_layer(layer_glass, proc_3d, None)
        .set_clip_rounded_rect(layer_glass, Some(overlay_bounds))
        .set_backdrop_blur(layer_glass, Some(4.0))
        .create_layer(layer_tint, proc_3d, None)
        .set_clip_rounded_rect(layer_tint, Some(overlay_bounds))
        .set_opacity(layer_tint, 0.35)
        .set_picture(
            layer_tint,
            solid_rect_picture(
                Rect::new(24.0, 128.0, 168.0, 178.0),
                WorkingColor::new([0.85, 0.90, 1.0, 1.0]),
            ),
        );
    compositor
        .commit(setup_tx)
        .expect("commit 3D canvas + 2D glass overlay layers");

    let config = Surface3DConfig::sdr_rgba8(192, 192)
        .with_depth_stencil(Some(DepthStencilFormat3D::Depth24Plus))
        .with_alpha(RgbAlpha::Opaque)
        .with_buffer_count(2);
    let mut swapchain = SwapChain3D::new(surface_id(1), proc_3d, shared.clone(), config)
        .expect("create double-buffered SwapChain3D");
    let renderer = CubeRenderer::new(
        &shared.device,
        ColorFormat3D::Rgba8Unorm,
        DepthStencilFormat3D::Depth24Plus,
        1,
    );

    let angles_deg = [0.0_f32, 30.0, 60.0, 90.0];
    let mut frames = Vec::with_capacity(angles_deg.len());

    for (frame_idx, &yaw_deg) in angles_deg.iter().enumerate() {
        let submitted = renderer.draw_into_swapchain(
            &mut swapchain,
            yaw_deg,
            14.0,
            wgpu::Color {
                r: 0.04,
                g: 0.05,
                b: 0.08,
                a: 1.0,
            },
            [0.25, 0.35, 0.90, 0.30],
            [0.0, 0.0, 0.0, 1.0],
            16.0,
        );
        let receipt = swapchain
            .present_to_compositor(submitted, &compositor, layer_3d)
            .expect("present 3D frame zero-copy to PageCompositor");

        assert_eq!(
            receipt.presented_lease.slot_index,
            frame_idx % 2,
            "double-buffered swapchain should alternate slots cleanly"
        );
        if frame_idx == 0 {
            assert!(receipt.released_previous.is_none());
        } else {
            let released = receipt
                .released_previous
                .expect("subsequent presentation must release previous monel_frame lease");
            assert_eq!(released.lease.slot_index, (frame_idx - 1) % 2);
        }

        frames.push(
            compositor
                .readback_working_pixels()
                .expect("readback composited 3D + 2D overlay frame"),
        );
    }

    assert_animated_cube_frames(&angles_deg, &frames);
}

#[test]
fn hdr_rgba16float_3d_specular_highlight_survives_end_to_end_in_compositor() {
    let _gpu = gpu_session();
    let shared = shared_device();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(128, 128, 16.0).with_clear_color(WorkingColor::BLACK),
    );
    let proc_hdr = process_id(20);
    let layer_hdr = layer_id(200);

    let mut tx = CompositorTransaction::new();
    tx.create_layer(layer_hdr, proc_hdr, None);
    compositor.commit(tx).expect("commit HDR 3D layer");

    let config = Surface3DConfig::hdr_rgba16f(128, 128)
        .with_alpha(RgbAlpha::Opaque)
        .with_buffer_count(2);
    let mut swapchain = SwapChain3D::new(surface_id(2), proc_hdr, shared.clone(), config)
        .expect("create HDR Rgba16Float SwapChain3D");
    let renderer = CubeRenderer::new(
        &shared.device,
        ColorFormat3D::Rgba16Float,
        DepthStencilFormat3D::Depth32Float,
        1,
    );

    // Align light and view directly with front (+Z) normal so the Blinn-Phong
    // specular highlight reaches linear luminance well above 2.0 (3.5+ red).
    let submitted = renderer.draw_into_swapchain(
        &mut swapchain,
        0.0,
        0.0,
        wgpu::Color::BLACK,
        [0.0, 0.0, 1.0, 0.2],
        [3.6, 2.8, 2.2, 1.0],
        8.0,
    );
    let _receipt = swapchain
        .present_to_compositor(submitted, &compositor, layer_hdr)
        .expect("present HDR Rgba16Float 3D frame");

    // 1. Present into an Rgba16Float output texture with HDR headroom 16.0 and
    // verify extended-range values > 2.0 survive Presenter output unclamped.
    let present_target = shared.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hdr-3d-present-target"),
        size: wgpu::Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let stats = compositor
        .present_to_texture(
            &present_target,
            Some(OutputColor::LinearDisplayP3),
            Some(OutputAlpha::Premultiplied),
            Some(16.0),
        )
        .expect("present HDR 3D composition to Rgba16Float");
    assert!(stats.frame.is_some());

    let output_pixels = readback_rgba16f_texture(&shared.device, &shared.queue, &present_target);
    let center_out = output_pixels[64 * 128 + 64];
    let out_luminance = 0.2126 * center_out[0] + 0.7152 * center_out[1] + 0.0722 * center_out[2];
    assert!(
        center_out[0] > 3.0 && out_luminance > 2.2,
        "HDR 3D specular highlight > 2.0 must survive Presenter Rgba16Float output, got px={center_out:?} lum={out_luminance}"
    );

    // 2. Verify extended-range HDR luminance > 2.0 in Cherenkov working buffer.
    let working = compositor
        .readback_working_pixels()
        .expect("readback HDR working buffer");
    let center_working = pixel_at(&working, 64, 64);
    let working_luminance =
        0.2126 * center_working[0] + 0.7152 * center_working[1] + 0.0722 * center_working[2];
    assert!(
        center_working[0] > 3.0 && working_luminance > 2.2,
        "HDR 3D specular highlight > 2.0 must survive in Cherenkov working space, got px={center_working:?} lum={working_luminance}"
    );
}

#[test]
fn swapchain_resize_mid_animation_and_stale_lease_rejection() {
    let _gpu = gpu_session();
    let shared = shared_device();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(96, 96, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let proc_resize = process_id(30);
    let layer_resize = layer_id(300);

    let mut tx = CompositorTransaction::new();
    tx.create_layer(layer_resize, proc_resize, None);
    compositor.commit(tx).expect("commit resize test layer");

    let config = Surface3DConfig::sdr_bgra8(96, 96)
        .with_alpha(RgbAlpha::Opaque)
        .with_buffer_count(3);
    let mut swapchain = SwapChain3D::new(surface_id(3), proc_resize, shared.clone(), config)
        .expect("create triple-buffered BGRA8 SwapChain3D");
    let renderer = CubeRenderer::new(
        &shared.device,
        ColorFormat3D::Bgra8Unorm,
        DepthStencilFormat3D::Depth24Plus,
        1,
    );

    // Frame 0 at initial 96x96 size.
    let submitted_initial = renderer.draw_into_swapchain(
        &mut swapchain,
        0.0,
        10.0,
        wgpu::Color::BLACK,
        [0.2, 0.3, 0.9, 0.35],
        [0.0, 0.0, 0.0, 1.0],
        16.0,
    );
    swapchain
        .present_to_compositor(submitted_initial, &compositor, layer_resize)
        .expect("present pre-resize frame");
    let before_resize = compositor
        .readback_working_pixels()
        .expect("readback 96x96 frame");
    assert_eq!((before_resize.width, before_resize.height), (96, 96));
    assert!(pixel_at(&before_resize, 48, 48)[0] > 0.45);

    // Acquire a back buffer BEFORE resizing to verify stale-lease rejection.
    let stale_back_buffer = swapchain
        .acquire_back_buffer()
        .expect("acquire pre-resize back buffer");
    assert_eq!(stale_back_buffer.lease().generation, 1);

    let new_gen = swapchain.resize(160, 128).expect("resize SwapChain3D");
    assert_eq!(new_gen, 2);
    assert_eq!(swapchain.size(), (160, 128));
    assert_eq!(swapchain.available_buffer_count(), 3);

    // Submitting the pre-resize lease must fail fast without corrupting state.
    let stale_err = swapchain
        .submit_frame(stale_back_buffer)
        .expect_err("pre-resize back buffer must be rejected as stale");
    assert!(matches!(
        stale_err,
        Graphics3DError::StaleFrameLease {
            lease_generation: 1,
            current_generation: 2,
            ..
        }
    ));
    assert_eq!(swapchain.available_buffer_count(), 3);

    // Resize compositor and render two animated frames at the new 160x128 size.
    compositor
        .resize(160, 128)
        .expect("resize PageCompositor to match SwapChain3D");

    let submitted_a = renderer.draw_into_swapchain(
        &mut swapchain,
        20.0,
        12.0,
        wgpu::Color::BLACK,
        [0.2, 0.3, 0.9, 0.35],
        [0.0, 0.0, 0.0, 1.0],
        16.0,
    );
    swapchain
        .present_to_compositor(submitted_a, &compositor, layer_resize)
        .expect("present resized frame A");
    let frame_a = compositor
        .readback_working_pixels()
        .expect("readback resized frame A");
    assert_eq!((frame_a.width, frame_a.height), (160, 128));

    let submitted_b = renderer.draw_into_swapchain(
        &mut swapchain,
        75.0,
        12.0,
        wgpu::Color::BLACK,
        [0.2, 0.3, 0.9, 0.35],
        [0.0, 0.0, 0.0, 1.0],
        16.0,
    );
    swapchain
        .present_to_compositor(submitted_b, &compositor, layer_resize)
        .expect("present resized frame B");
    let frame_b = compositor
        .readback_working_pixels()
        .expect("readback resized frame B");
    assert_eq!((frame_b.width, frame_b.height), (160, 128));
    assert!(
        count_differing_pixels(&frame_a, &frame_b, 0.05) > 500,
        "resized swapchain must keep rendering animated frames cleanly"
    );
}

#[test]
fn msaa_4x_resolve_produces_antialiased_3d_edges_in_compositor() {
    let _gpu = gpu_session();
    let shared = shared_device();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(128, 128, 1.0).with_clear_color(WorkingColor::BLACK),
    );
    let proc_msaa = process_id(40);
    let layer_msaa = layer_id(400);

    let mut tx = CompositorTransaction::new();
    tx.create_layer(layer_msaa, proc_msaa, None);
    compositor.commit(tx).expect("commit MSAA 4x layer");

    let config = Surface3DConfig::display_p3_rgba8(128, 128)
        .with_msaa_4x()
        .with_alpha(RgbAlpha::Opaque)
        .with_buffer_count(2);
    let mut swapchain = SwapChain3D::new(surface_id(4), proc_msaa, shared.clone(), config)
        .expect("create 4x MSAA Display P3 SwapChain3D");
    let renderer = CubeRenderer::new(
        &shared.device,
        ColorFormat3D::Rgba8Unorm,
        DepthStencilFormat3D::Depth24Plus,
        4,
    );

    let submitted = renderer.draw_into_swapchain(
        &mut swapchain,
        35.0,
        24.0,
        wgpu::Color::BLACK,
        [0.2, 0.4, 0.9, 0.45],
        [0.0, 0.0, 0.0, 1.0],
        16.0,
    );
    swapchain
        .present_to_compositor(submitted, &compositor, layer_msaa)
        .expect("present 4x MSAA resolved frame zero-copy to PageCompositor");

    let rb = compositor
        .readback_working_pixels()
        .expect("readback MSAA 4x composited frame");

    let bg = pixel_at(&rb, 4, 4);
    assert!(
        bg[0] < 0.01 && bg[1] < 0.01 && bg[2] < 0.01,
        "background corner should be black, got {bg:?}"
    );

    // Scan across the rotated 3D silhouette to verify 4x MSAA resolve produced
    // fractional coverage pixels along diagonal edges (strictly between dark
    // background and full face brightness).
    let mut antialiased_edge_pixels = 0usize;
    let mut solid_interior_pixels = 0usize;
    for y in 16..112 {
        for x in 16..112 {
            let px = pixel_at(&rb, x, y);
            let max_rgb = px[0].max(px[1]).max(px[2]);
            if max_rgb > 0.45 {
                solid_interior_pixels += 1;
            } else if max_rgb > 0.03 && max_rgb < 0.40 {
                antialiased_edge_pixels += 1;
            }
        }
    }
    assert!(
        solid_interior_pixels > 1500,
        "expected visible 3D cube interior, found only {solid_interior_pixels} lit pixels"
    );
    assert!(
        antialiased_edge_pixels >= 20,
        "4x MSAA resolve should produce antialiased diagonal silhouette pixels, found {antialiased_edge_pixels}"
    );
}

#[cfg(target_os = "linux")]
fn verify_linux_dmabuf_webgl_import(
    shared: SharedDevice,
    webgl: &mut WebGlExternalSurface,
    compositor: &PageCompositor,
    layer_webgl: CompositorLayerId,
) {
    use std::os::fd::AsRawFd;

    use monel_gpu_process::graphics3d::LinuxDmaBufSurfaceHandle;
    use monel_gpu_process::runtime::RenderRuntime;
    use monel_gpu_process::scene::{NativeImageDescriptor, PixelFormat};

    let runtime =
        RenderRuntime::with_shared_device(shared).expect("create RenderRuntime on shared");
    let allocated = runtime
        .allocate_external_image(64, 64, PixelFormat::Bgra8)
        .expect("allocate real Linux Vulkan DMA-BUF");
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

    // Upload vivid red in BGRA byte order ([B=0, G=0, R=255, A=255]).
    let red_bgra = [0_u8, 0, 255, 255].repeat(64 * 64);
    unsafe { runtime.upload_external_image(descriptor, &red_bgra) }
        .expect("upload BGRA red pixels into Linux DMA-BUF");

    // Import via NativeImageDescriptor (retains independent fd lease).
    let dmabuf_frame_1 =
        unsafe { webgl.import_native_descriptor(descriptor, RgbAlpha::Opaque, FrameColor3D::SRGB) }
            .expect("import WebGL Linux DMA-BUF via NativeImageDescriptor");
    webgl
        .present_to_compositor(dmabuf_frame_1, compositor, layer_webgl)
        .expect("present Linux DMA-BUF WebGL frame 1");

    let rb_dmabuf_1 = compositor
        .readback_working_pixels()
        .expect("readback composited Linux DMA-BUF frame 1");
    let px_dmabuf_1 = pixel_at(&rb_dmabuf_1, 32, 32);
    assert!(
        px_dmabuf_1[0] > 0.72 && px_dmabuf_1[1] < 0.10 && px_dmabuf_1[2] < 0.10,
        "Linux DMA-BUF red WebGL surface should compose zero-copy, got {px_dmabuf_1:?}"
    );

    // Also test consuming AllocatedDmaBuf directly through move-only
    // LinuxDmaBufSurfaceHandle::from_allocated.
    let cyan_bgra = [255_u8, 255, 0, 255].repeat(64 * 64);
    unsafe { runtime.upload_external_image(descriptor, &cyan_bgra) }
        .expect("upload BGRA cyan pixels into Linux DMA-BUF");
    let handle =
        LinuxDmaBufSurfaceHandle::from_allocated(allocated, RgbAlpha::Opaque, FrameColor3D::SRGB)
            .expect("wrap AllocatedDmaBuf into LinuxDmaBufSurfaceHandle");
    let dmabuf_frame_2 = webgl
        .import_handle(handle)
        .expect("import WebGL Linux DMA-BUF via LinuxDmaBufSurfaceHandle");
    webgl
        .present_to_compositor(dmabuf_frame_2, compositor, layer_webgl)
        .expect("present Linux DMA-BUF WebGL frame 2");

    let rb_dmabuf_2 = compositor
        .readback_working_pixels()
        .expect("readback composited Linux DMA-BUF frame 2");
    let px_dmabuf_2 = pixel_at(&rb_dmabuf_2, 32, 32);
    assert!(
        px_dmabuf_2[1] > 0.85 && px_dmabuf_2[2] > 0.85 && px_dmabuf_2[0] < 0.25,
        "Linux DMA-BUF cyan WebGL surface should compose zero-copy, got {px_dmabuf_2:?}"
    );
}

#[test]
fn webgl_external_surface_shared_texture_and_native_dmabuf_zero_copy_composition() {
    let _gpu = gpu_session();
    let shared = shared_device();
    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(64, 64, 1.0).with_clear_color(WorkingColor::TRANSPARENT),
    );
    let proc_webgl = process_id(50);
    let layer_webgl = layer_id(500);

    let mut tx = CompositorTransaction::new();
    tx.create_layer(layer_webgl, proc_webgl, None);
    compositor
        .commit(tx)
        .expect("commit WebGL external surface layer");

    let mut webgl = WebGlExternalSurface::new(surface_id(5), proc_webgl, shared.clone());

    let tex_green = upload_solid_texture(
        &shared.device,
        &shared.queue,
        "webgl-shared-green",
        64,
        64,
        wgpu::TextureFormat::Rgba8Unorm,
        [0, 255, 0, 255],
    );
    let frame_1 = webgl
        .import_wgpu_texture(tex_green, RgbAlpha::Opaque, FrameColor3D::SRGB)
        .expect("import shared wgpu texture 1");
    let receipt_1 = webgl
        .present_to_compositor(frame_1, &compositor, layer_webgl)
        .expect("present WebGL frame 1");
    assert!(receipt_1.released_previous.is_none());
    assert_eq!(webgl.current_size(), Some((64, 64)));
    assert_eq!(webgl.current_format(), Some(ColorFormat3D::Rgba8Unorm));

    let rb_1 = compositor
        .readback_working_pixels()
        .expect("readback WebGL shared texture 1");
    let px_1 = pixel_at(&rb_1, 32, 32);
    assert!(
        px_1[1] > 0.85 && px_1[0] < 0.25 && px_1[3] > 0.99,
        "WebGL shared green texture should compose cleanly, got {px_1:?}"
    );

    let tex_blue = upload_solid_texture(
        &shared.device,
        &shared.queue,
        "webgl-shared-blue",
        64,
        64,
        wgpu::TextureFormat::Bgra8Unorm,
        [255, 0, 0, 255],
    );
    let frame_2 = webgl
        .import_wgpu_texture(tex_blue, RgbAlpha::Opaque, FrameColor3D::SRGB)
        .expect("import shared BGRA8 texture 2");
    let receipt_2 = webgl
        .present_to_compositor(frame_2, &compositor, layer_webgl)
        .expect("present WebGL frame 2");
    assert_eq!(
        receipt_2.released_previous.map(|l| l.frame_serial),
        Some(receipt_1.presented_lease.frame_serial)
    );
    let rb_2 = compositor
        .readback_working_pixels()
        .expect("readback WebGL shared texture 2");
    let px_2 = pixel_at(&rb_2, 32, 32);
    assert!(
        px_2[2] > 0.85 && px_2[0] < 0.10 && px_2[1] < 0.10 && px_2[3] > 0.99,
        "WebGL shared BGRA blue texture should compose cleanly, got {px_2:?}"
    );

    #[cfg(target_os = "linux")]
    verify_linux_dmabuf_webgl_import(shared, &mut webgl, &compositor, layer_webgl);
}

#[test]
fn negative_validation_rejects_invalid_configs_and_external_textures() {
    let _gpu = gpu_session();
    let shared = shared_device();
    let max_dim = shared.device.limits().max_texture_dimension_2d;
    let proc_a = process_id(601);

    assert!(matches!(
        SwapChain3D::new(
            surface_id(60),
            proc_a,
            shared.clone(),
            Surface3DConfig::sdr_rgba8(0, 64),
        ),
        Err(Graphics3DError::InvalidDimensions { width: 0, .. })
    ));
    assert!(matches!(
        SwapChain3D::new(
            surface_id(61),
            proc_a,
            shared.clone(),
            Surface3DConfig::sdr_rgba8(max_dim + 1, 64),
        ),
        Err(Graphics3DError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        SwapChain3D::new(
            surface_id(62),
            proc_a,
            shared.clone(),
            Surface3DConfig::sdr_rgba8(64, 64).with_sample_count(8),
        ),
        Err(Graphics3DError::UnsupportedSampleCount(8))
    ));
    assert!(matches!(
        SwapChain3D::new(
            surface_id(63),
            proc_a,
            shared.clone(),
            Surface3DConfig::sdr_rgba8(64, 64).with_buffer_count(1),
        ),
        Err(Graphics3DError::UnsupportedBufferCount(1))
    ));
    let bad_color = FrameColor {
        reference_white: -1.0,
        ..FrameColor3D::SRGB
    };
    assert!(matches!(
        SwapChain3D::new(
            surface_id(64),
            proc_a,
            shared.clone(),
            Surface3DConfig::sdr_rgba8(64, 64).with_color(bad_color),
        ),
        Err(Graphics3DError::InvalidFrameColor(_))
    ));

    let bad_fmt_tex = shared.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bad-format"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    assert!(matches!(
        SharedTextureSurfaceHandle::new(bad_fmt_tex, RgbAlpha::Opaque, FrameColor3D::SRGB),
        Err(Graphics3DError::UnsupportedExternalTextureFormat(
            wgpu::TextureFormat::R8Unorm
        ))
    ));

    let no_binding_tex = shared.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("no-binding"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    assert!(matches!(
        SharedTextureSurfaceHandle::new(no_binding_tex, RgbAlpha::Opaque, FrameColor3D::SRGB),
        Err(Graphics3DError::InvalidExternalTexture(_))
    ));
}

#[test]
fn negative_validation_rejects_exhausted_mismatched_and_bad_resize_leases() {
    let _gpu = gpu_session();
    let shared = shared_device();
    let max_dim = shared.device.limits().max_texture_dimension_2d;
    let proc_a = process_id(601);
    let proc_b = process_id(602);

    // Depth-enabled swapchain enforces sequential BackBuffer3D acquisition
    // because all ring slots share one DepthStencilBuffer.
    let mut sc_depth = SwapChain3D::new(
        surface_id(64),
        proc_a,
        shared.clone(),
        Surface3DConfig::sdr_rgba8(32, 32).with_buffer_count(2),
    )
    .expect("create depth-enabled swapchain");
    let depth_bb0 = sc_depth
        .acquire_back_buffer()
        .expect("acquire depth slot 0");
    assert!(matches!(
        sc_depth.acquire_back_buffer(),
        Err(Graphics3DError::DepthAttachmentInUse { .. })
    ));
    let depth_sub0 = sc_depth
        .submit_frame(depth_bb0)
        .expect("submit depth slot 0");
    let depth_bb1 = sc_depth
        .acquire_back_buffer()
        .expect("acquire depth slot 1 after submitting slot 0");
    assert_eq!(depth_bb1.lease().slot_index, 1);
    drop(depth_bb1);
    drop(depth_sub0);
    assert_eq!(sc_depth.available_buffer_count(), 2);

    // Depth-less swapchain permits concurrent back-buffer acquisition up to
    // buffer_count and rejects exhaustion with NoAvailableBackBuffer.
    let mut sc_a = SwapChain3D::new(
        surface_id(65),
        proc_a,
        shared.clone(),
        Surface3DConfig::sdr_rgba8(32, 32)
            .with_depth_stencil(None)
            .with_buffer_count(2),
    )
    .expect("create sc_a");
    let mut sc_b = SwapChain3D::new(
        surface_id(66),
        proc_b,
        shared,
        Surface3DConfig::sdr_rgba8(32, 32)
            .with_depth_stencil(None)
            .with_buffer_count(2),
    )
    .expect("create sc_b");

    let bb0 = sc_a.acquire_back_buffer().expect("acquire slot 0");
    let bb1 = sc_a.acquire_back_buffer().expect("acquire slot 1");
    assert!(matches!(
        sc_a.acquire_back_buffer(),
        Err(Graphics3DError::NoAvailableBackBuffer {
            buffer_count: 2,
            ..
        })
    ));
    assert!(matches!(
        sc_b.submit_frame(bb1),
        Err(Graphics3DError::SurfaceMismatch { .. })
    ));
    drop(bb0);
    assert_eq!(sc_a.available_buffer_count(), 2);
    assert!(matches!(
        sc_a.resize(0, 32),
        Err(Graphics3DError::InvalidDimensions { width: 0, .. })
    ));
    assert!(matches!(
        sc_a.resize(max_dim + 1, 32),
        Err(Graphics3DError::InvalidDimensions { .. })
    ));
    assert_eq!(sc_a.size(), (32, 32));
    assert_eq!(sc_a.generation(), 1);
}

#[allow(clippy::too_many_arguments)]
fn setup_multi_process_3d_surfaces(
    shared: &SharedDevice,
    compositor: &PageCompositor,
    registry: &mut Graphics3DSurfaceRegistry,
    renderer: &CubeRenderer,
    proc_crashed: WebContentProcessId,
    proc_survivor: WebContentProcessId,
    crashed_3d_layer: CompositorLayerId,
    crashed_webgl_layer: CompositorLayerId,
    survivor_3d_layer: CompositorLayerId,
) {
    let mut tx = CompositorTransaction::new();
    tx.create_layer(crashed_3d_layer, proc_crashed, None)
        .create_layer(crashed_webgl_layer, proc_crashed, None)
        .set_transform(crashed_webgl_layer, Affine::translate((32.0, 0.0)))
        .create_layer(survivor_3d_layer, proc_survivor, None)
        .set_transform(survivor_3d_layer, Affine::translate((64.0, 0.0)));
    compositor
        .commit(tx)
        .expect("commit multi-process 3D layers");

    registry
        .create_swapchain(
            surface_id(700),
            proc_crashed,
            Surface3DConfig::sdr_rgba8(32, 64).with_alpha(RgbAlpha::Opaque),
        )
        .expect("register crashed SwapChain3D");
    registry
        .create_webgl_surface(surface_id(701), proc_crashed)
        .expect("register crashed WebGlExternalSurface");
    registry
        .create_swapchain(
            surface_id(702),
            proc_survivor,
            Surface3DConfig::sdr_rgba8(64, 64).with_alpha(RgbAlpha::Opaque),
        )
        .expect("register survivor SwapChain3D");

    {
        let sc = registry
            .swapchain_mut(surface_id(700))
            .expect("crashed swapchain");
        let frame = renderer.draw_into_swapchain(
            sc,
            0.0,
            0.0,
            wgpu::Color::RED,
            [0.0, 0.0, 1.0, 0.4],
            [0.0, 0.0, 0.0, 1.0],
            8.0,
        );
        sc.present_to_compositor(frame, compositor, crashed_3d_layer)
            .expect("present crashed SwapChain3D");
    }
    {
        let green_tex = upload_solid_texture(
            &shared.device,
            &shared.queue,
            "crashed-webgl-green",
            32,
            64,
            wgpu::TextureFormat::Rgba8Unorm,
            [0, 255, 0, 255],
        );
        let webgl = registry
            .webgl_surface_mut(surface_id(701))
            .expect("crashed WebGL surface");
        let frame = webgl
            .import_wgpu_texture(green_tex, RgbAlpha::Opaque, FrameColor3D::SRGB)
            .expect("import crashed WebGL texture");
        webgl
            .present_to_compositor(frame, compositor, crashed_webgl_layer)
            .expect("present crashed WebGL surface");
    }
    {
        let sc = registry
            .swapchain_mut(surface_id(702))
            .expect("survivor swapchain");
        let frame = renderer.draw_into_swapchain(
            sc,
            0.0,
            0.0,
            wgpu::Color::BLUE,
            [0.0, 0.0, 1.0, 0.4],
            [0.0, 0.0, 0.0, 1.0],
            8.0,
        );
        sc.present_to_compositor(frame, compositor, survivor_3d_layer)
            .expect("present survivor SwapChain3D");
    }
}

#[test]
fn process_crash_recovery_revokes_crashed_3d_surfaces_while_survivor_renders() {
    let _gpu = gpu_session();
    let shared = shared_device();
    let proc_crashed = process_id(601);
    let proc_survivor = process_id(602);
    let crashed_3d_layer = layer_id(610);
    let crashed_webgl_layer = layer_id(611);
    let survivor_3d_layer = layer_id(612);

    let compositor = new_compositor(
        CompositorConfig::hdr_linear_f16(128, 64, 1.0).with_clear_color(WorkingColor::TRANSPARENT),
    );
    let mut registry = Graphics3DSurfaceRegistry::new(shared.clone());
    let renderer = CubeRenderer::new(
        &shared.device,
        ColorFormat3D::Rgba8Unorm,
        DepthStencilFormat3D::Depth24Plus,
        1,
    );

    setup_multi_process_3d_surfaces(
        &shared,
        &compositor,
        &mut registry,
        &renderer,
        proc_crashed,
        proc_survivor,
        crashed_3d_layer,
        crashed_webgl_layer,
        survivor_3d_layer,
    );
    assert_eq!(registry.live_surface_count(), 3);
    assert_eq!(registry.process_surface_count(proc_crashed), 2);
    assert_eq!(registry.process_surface_count(proc_survivor), 1);

    let before = compositor
        .readback_working_pixels()
        .expect("readback before process crash");
    assert!(pixel_at(&before, 16, 32)[0] > 0.50);
    assert!(pixel_at(&before, 48, 32)[1] > 0.80);
    assert!(pixel_at(&before, 68, 8)[2] > 0.70);

    let report = registry
        .revoke_process(proc_crashed, Some(&compositor))
        .expect("revoke crashed process 3D surfaces and compositor layers");
    assert_eq!(report.process, proc_crashed);
    assert_eq!(report.dropped_swapchains, 1);
    assert_eq!(report.dropped_webgl_surfaces, 1);
    assert_eq!(report.compositor_report.map(|r| r.removed_layers), Some(2));
    assert_eq!(registry.live_surface_count(), 1);
    assert_eq!(registry.process_surface_count(proc_crashed), 0);
    assert!(registry.swapchain(surface_id(700)).is_none());
    assert!(registry.webgl_surface(surface_id(701)).is_none());
    assert!(registry.swapchain(surface_id(702)).is_some());

    let after_crash = compositor
        .readback_working_pixels()
        .expect("readback after crash recovery");
    assert!(
        pixel_at(&after_crash, 16, 32)[3] < 0.01 && pixel_at(&after_crash, 48, 32)[3] < 0.01,
        "crashed process 3D and WebGL layers must vanish cleanly"
    );
    assert!(
        pixel_at(&after_crash, 68, 8)[2] > 0.70,
        "surviving process 3D layer must remain intact"
    );

    let sc = registry
        .swapchain_mut(surface_id(702))
        .expect("survivor swapchain");
    let next_frame = renderer.draw_into_swapchain(
        sc,
        90.0,
        0.0,
        wgpu::Color::GREEN,
        [0.0, 0.0, 1.0, 0.4],
        [0.0, 0.0, 0.0, 1.0],
        8.0,
    );
    sc.present_to_compositor(next_frame, &compositor, survivor_3d_layer)
        .expect("present post-crash survivor 3D frame");
    let after_next = compositor
        .readback_working_pixels()
        .expect("readback post-crash survivor update");
    assert!(
        pixel_at(&after_next, 68, 8)[1] > 0.80,
        "surviving process 3D swapchain must continue rendering after peer crash"
    );
}
