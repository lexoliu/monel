@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct VsIn {
    @location(0) corner0: vec4<f32>,
    @location(1) corner1: vec4<f32>,
    @location(2) corner2: vec4<f32>,
    @location(3) corner3: vec4<f32>,
    @location(4) params: vec2<f32>, // x = alpha, y = opaque_src
    @location(5) clip_rect: vec4<f32>,
    @location(6) clip_radii: vec4<f32>,
    @location(7) clip_rect2: vec4<f32>,
    @location(8) clip_radii2: vec4<f32>,
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) params: vec2<f32>,
    @location(2) clip_rect: vec4<f32>,
    @location(3) clip_radii: vec4<f32>,
    @location(4) clip_rect2: vec4<f32>,
    @location(5) clip_radii2: vec4<f32>,
}

@vertex
fn vs_main(v: VsIn, @builtin(vertex_index) vertex: u32) -> VsOut {
    let corners = array(v.corner0, v.corner1, v.corner2, v.corner3);
    let corner = corners[array(0u, 1u, 2u, 1u, 3u, 2u)[vertex]];
    var out: VsOut;
    out.pos = vec4<f32>(corner.xy, 0.0, 1.0);
    out.uv = corner.zw;
    out.params = v.params;
    out.clip_rect = v.clip_rect;
    out.clip_radii = v.clip_radii;
    out.clip_rect2 = v.clip_rect2;
    out.clip_radii2 = v.clip_radii2;
    return out;
}

// Analytical anti-aliased SDF coverage for an axis-aligned rounded rectangle
// clip_rect = (x0, y0, x1, y1), clip_radii = (tl, tr, br, bl) in device px.
fn rounded_clip_coverage(frag_xy: vec2<f32>, clip_rect: vec4<f32>, clip_radii: vec4<f32>) -> f32 {
    let max_r = max(max(clip_radii.x, clip_radii.y), max(clip_radii.z, clip_radii.w));
    if max_r <= 0.0 {
        return 1.0;
    }
    let half_size = max(0.5 * (clip_rect.zw - clip_rect.xy), vec2<f32>(0.0));
    let center = 0.5 * (clip_rect.xy + clip_rect.zw);
    let p = frag_xy - center;
    var r = clip_radii.z;
    if p.x < 0.0 {
        if p.y < 0.0 {
            r = clip_radii.x;
        } else {
            r = clip_radii.w;
        }
    } else if p.y < 0.0 {
        r = clip_radii.y;
    }
    r = min(r, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(r);
    let dist = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    return clamp(0.5 - dist, 0.0, 1.0);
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
    let cov = min(
        rounded_clip_coverage(in.pos.xy, in.clip_rect, in.clip_radii),
        rounded_clip_coverage(in.pos.xy, in.clip_rect2, in.clip_radii2),
    );
    if cov <= 0.0 {
        discard;
    }
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.params.y > 0.5 {
        c.a = 1.0;
    }
    return clamp(c * (in.params.x * cov), vec4<f32>(0.0), vec4<f32>(1.0));
}

@fragment
fn fs_premul_srgb_to_p3(in: VsOut) -> @location(0) vec4<f32> {
    let cov = min(
        rounded_clip_coverage(in.pos.xy, in.clip_rect, in.clip_radii),
        rounded_clip_coverage(in.pos.xy, in.clip_rect2, in.clip_radii2),
    );
    if cov <= 0.0 {
        discard;
    }
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.params.y > 0.5 {
        c.a = 1.0;
    }
    let p3 = srgb_premul_to_p3_premul(c);
    return clamp(p3 * (in.params.x * cov), vec4<f32>(0.0), vec4<f32>(1.0));
}

@fragment
fn fs_premul_linear_p3(in: VsOut) -> @location(0) vec4<f32> {
    let cov = min(
        rounded_clip_coverage(in.pos.xy, in.clip_rect, in.clip_radii),
        rounded_clip_coverage(in.pos.xy, in.clip_rect2, in.clip_radii2),
    );
    if cov <= 0.0 {
        discard;
    }
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.params.y > 0.5 {
        c.a = 1.0;
    }
    let a = in.params.x * cov;
    return vec4<f32>(c.rgb * a, clamp(c.a * a, 0.0, 1.0));
}

@fragment
fn fs_premul_srgb_to_linear_p3(in: VsOut) -> @location(0) vec4<f32> {
    let cov = min(
        rounded_clip_coverage(in.pos.xy, in.clip_rect, in.clip_radii),
        rounded_clip_coverage(in.pos.xy, in.clip_rect2, in.clip_radii2),
    );
    if cov <= 0.0 {
        discard;
    }
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.params.y > 0.5 {
        c.a = 1.0;
    }
    let p3_lin = srgb_premul_to_linear_p3_premul(c);
    let a = in.params.x * cov;
    return vec4<f32>(p3_lin.rgb * a, clamp(p3_lin.a * a, 0.0, 1.0));
}

@fragment
fn fs_premul_p3_to_linear_p3(in: VsOut) -> @location(0) vec4<f32> {
    let cov = min(
        rounded_clip_coverage(in.pos.xy, in.clip_rect, in.clip_radii),
        rounded_clip_coverage(in.pos.xy, in.clip_rect2, in.clip_radii2),
    );
    if cov <= 0.0 {
        discard;
    }
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.params.y > 0.5 {
        c.a = 1.0;
    }
    let p3_lin = p3_premul_to_linear_p3_premul(c);
    let a = in.params.x * cov;
    return vec4<f32>(p3_lin.rgb * a, clamp(p3_lin.a * a, 0.0, 1.0));
}

@fragment
fn fs_opaque(in: VsOut) -> @location(0) vec4<f32> {
    let cov = min(
        rounded_clip_coverage(in.pos.xy, in.clip_rect, in.clip_radii),
        rounded_clip_coverage(in.pos.xy, in.clip_rect2, in.clip_radii2),
    );
    if cov <= 0.0 {
        discard;
    }
    var c = textureSample(src_tex, src_sampler, in.uv);
    if in.params.y > 0.5 {
        c.a = 1.0;
    }
    let scaled = clamp(c * (in.params.x * cov), vec4<f32>(0.0), vec4<f32>(1.0));
    return vec4<f32>(scaled.rgb, 1.0);
}
