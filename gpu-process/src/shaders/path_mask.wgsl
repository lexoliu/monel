struct ViewportUniform {
    inv_size: vec2<f32>,
    _pad: vec2<f32>,
}

@group(0) @binding(0) var<uniform> viewport: ViewportUniform;
@group(0) @binding(1) var mask_atlas: texture_2d<f32>;
@group(0) @binding(2) var mask_sampler: sampler;

struct PathMaskInstance {
    @location(0) origin_u: vec4<f32>,
    @location(1) v_uv_min: vec4<f32>,
    @location(2) uv_size_kxy: vec4<f32>,
    @location(3) kb_pad: vec2<f32>,
    @location(4) c0: vec4<f32>,
    @location(5) c1: vec4<f32>,
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) grad_t: f32,
    @location(2) @interpolate(flat) c0: vec4<f32>,
    @location(3) @interpolate(flat) c1: vec4<f32>,
}

// Each atlas tile is 128x128 with a 2px transparent border around a 124x124
// normalized [0..1]^2 path interior; pad the quad by 1.5px in tile space so
// rotated bilinear edges never clip.
const LOCAL_PAD: f32 = 1.5 / 124.0;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: PathMaskInstance) -> VsOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-LOCAL_PAD, -LOCAL_PAD),
        vec2<f32>(1.0 + LOCAL_PAD, -LOCAL_PAD),
        vec2<f32>(-LOCAL_PAD, 1.0 + LOCAL_PAD),
        vec2<f32>(1.0 + LOCAL_PAD, -LOCAL_PAD),
        vec2<f32>(1.0 + LOCAL_PAD, 1.0 + LOCAL_PAD),
        vec2<f32>(-LOCAL_PAD, 1.0 + LOCAL_PAD),
    );
    let local = corners[vid];
    let origin = inst.origin_u.xy;
    let u = inst.origin_u.zw;
    let v = inst.v_uv_min.xy;
    let px = origin + u * local.x + v * local.y;
    let ndc = vec2<f32>(
        px.x * viewport.inv_size.x * 2.0 - 1.0,
        1.0 - px.y * viewport.inv_size.y * 2.0,
    );
    var out: VsOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = inst.v_uv_min.zw + local * inst.uv_size_kxy.xy;
    out.grad_t = inst.uv_size_kxy.z * local.x + inst.uv_size_kxy.w * local.y + inst.kb_pad.x;
    out.c0 = inst.c0;
    out.c1 = inst.c1;
    return out;
}

@fragment
fn fs_premul(in: VsOut) -> @location(0) vec4<f32> {
    let mask = textureSample(mask_atlas, mask_sampler, in.uv).r;
    if mask <= 0.001 {
        discard;
    }
    let t = clamp(in.grad_t, 0.0, 1.0);
    return mix(in.c0, in.c1, t) * mask;
}

@group(0) @binding(0) var copy_src: texture_2d<f32>;

struct CopyVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_copy(@builtin(vertex_index) vid: u32) -> CopyVsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: CopyVsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_copy_alpha(in: CopyVsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(copy_src, 0));
    let coord = clamp(
        vec2<i32>(in.uv * dims),
        vec2<i32>(0, 0),
        vec2<i32>(dims) - vec2<i32>(1, 1),
    );
    let a = clamp(textureLoad(copy_src, coord, 0).a, 0.0, 1.0);
    return vec4<f32>(a, 0.0, 0.0, 1.0);
}
