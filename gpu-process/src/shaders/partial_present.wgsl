@group(0) @binding(0) var src_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) src_offset: vec2<u32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.src_offset = vec2<u32>(inst & 0xffffu, (inst >> 16u) & 0xffffu);
    return out;
}

fn linear_to_srgb_channel(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if c <= 0.0031308 {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn linear_premul_to_encoded_premul(c: vec4<f32>) -> vec4<f32> {
    let a = clamp(c.a, 0.0, 1.0);
    if a <= 1e-6 {
        return vec4<f32>(0.0);
    }
    let straight = clamp(c.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
    let enc = vec3<f32>(
        linear_to_srgb_channel(straight.r),
        linear_to_srgb_channel(straight.g),
        linear_to_srgb_channel(straight.b),
    );
    return vec4<f32>(enc * a, a);
}

@fragment
fn fs_premul(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.pos.xy) - vec2<i32>(in.src_offset);
    let c = textureLoad(src_tex, coord, 0);
    let a = clamp(c.a, 0.0, 1.0);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(a)), a);
}

@fragment
fn fs_straight(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.pos.xy) - vec2<i32>(in.src_offset);
    let c = textureLoad(src_tex, coord, 0);
    let a = clamp(c.a, 0.0, 1.0);
    if a <= 1e-6 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(clamp(c.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0)), a);
}

@fragment
fn fs_opaque(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.pos.xy) - vec2<i32>(in.src_offset);
    let c = clamp(textureLoad(src_tex, coord, 0), vec4<f32>(0.0), vec4<f32>(1.0));
    return vec4<f32>(c.rgb, 1.0);
}

@fragment
fn fs_linear_to_p3_premul(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.pos.xy) - vec2<i32>(in.src_offset);
    return linear_premul_to_encoded_premul(textureLoad(src_tex, coord, 0));
}

@fragment
fn fs_linear_to_p3_opaque(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.pos.xy) - vec2<i32>(in.src_offset);
    let c = linear_premul_to_encoded_premul(textureLoad(src_tex, coord, 0));
    return vec4<f32>(c.rgb, 1.0);
}
