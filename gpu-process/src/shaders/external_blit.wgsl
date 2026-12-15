@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct VsIn {
    @location(0) pos_ndc: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) alpha: f32,
    @location(3) opaque_src: f32,
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
    @location(2) opaque_src: f32,
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(v.pos_ndc, 0.0, 1.0);
    out.uv = v.uv;
    out.alpha = v.alpha;
    out.opaque_src = v.opaque_src;
    return out;
}

fn srgb_to_linear_channel(v: f32) -> f32 {
    if v <= 0.04045 {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb_channel(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if c <= 0.0031308 {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn srgb_premul_to_linear_p3_premul(c: vec4<f32>) -> vec4<f32> {
    let a = clamp(c.a, 0.0, 1.0);
    if a <= 1e-6 {
        return vec4<f32>(0.0);
    }
    let straight = clamp(c.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
    let lin = vec3<f32>(
        srgb_to_linear_channel(straight.r),
        srgb_to_linear_channel(straight.g),
        srgb_to_linear_channel(straight.b),
    );
    let p3_lin = vec3<f32>(
        0.8224621 * lin.r + 0.1775380 * lin.g,
        0.0331942 * lin.r + 0.9668058 * lin.g,
        0.0170826 * lin.r + 0.0723974 * lin.g + 0.9105199 * lin.b,
    );
    return vec4<f32>(p3_lin * a, a);
}

fn p3_premul_to_linear_p3_premul(c: vec4<f32>) -> vec4<f32> {
    let a = clamp(c.a, 0.0, 1.0);
    if a <= 1e-6 {
        return vec4<f32>(0.0);
    }
    let straight = clamp(c.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
    let lin = vec3<f32>(
        srgb_to_linear_channel(straight.r),
        srgb_to_linear_channel(straight.g),
        srgb_to_linear_channel(straight.b),
    );
    return vec4<f32>(lin * a, a);
}

fn srgb_premul_to_p3_premul(c: vec4<f32>) -> vec4<f32> {
    let p3_lin_premul = srgb_premul_to_linear_p3_premul(c);
    let a = p3_lin_premul.a;
    if a <= 1e-6 {
        return vec4<f32>(0.0);
    }
    let p3_lin = p3_lin_premul.rgb / a;
    let p3_enc = vec3<f32>(
        linear_to_srgb_channel(p3_lin.r),
        linear_to_srgb_channel(p3_lin.g),
        linear_to_srgb_channel(p3_lin.b),
    );
    return vec4<f32>(p3_enc * a, a);
}

@fragment
fn fs_premul(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.opaque_src > 0.5 {
        c.a = 1.0;
    }
    return clamp(c * in.alpha, vec4<f32>(0.0), vec4<f32>(1.0));
}

@fragment
fn fs_premul_srgb_to_p3(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.opaque_src > 0.5 {
        c.a = 1.0;
    }
    let p3 = srgb_premul_to_p3_premul(c);
    return clamp(p3 * in.alpha, vec4<f32>(0.0), vec4<f32>(1.0));
}

@fragment
fn fs_premul_linear_p3(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.opaque_src > 0.5 {
        c.a = 1.0;
    }
    return vec4<f32>(c.rgb * in.alpha, clamp(c.a * in.alpha, 0.0, 1.0));
}

@fragment
fn fs_premul_srgb_to_linear_p3(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.opaque_src > 0.5 {
        c.a = 1.0;
    }
    let p3_lin = srgb_premul_to_linear_p3_premul(c);
    return vec4<f32>(p3_lin.rgb * in.alpha, clamp(p3_lin.a * in.alpha, 0.0, 1.0));
}

@fragment
fn fs_premul_p3_to_linear_p3(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.opaque_src > 0.5 {
        c.a = 1.0;
    }
    let p3_lin = p3_premul_to_linear_p3_premul(c);
    return vec4<f32>(p3_lin.rgb * in.alpha, clamp(p3_lin.a * in.alpha, 0.0, 1.0));
}

@fragment
fn fs_opaque(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.opaque_src > 0.5 {
        c.a = 1.0;
    }
    let scaled = clamp(c * in.alpha, vec4<f32>(0.0), vec4<f32>(1.0));
    return vec4<f32>(scaled.rgb, 1.0);
}
