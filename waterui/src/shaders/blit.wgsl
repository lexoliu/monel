struct BlitUniforms {
    scroll_uv: vec2<f32>,
    viewport_px: vec2<f32>,
};

@group(0) @binding(0)
var page_texture: texture_2d<f32>;

@group(0) @binding(1)
var page_sampler: sampler;

@group(0) @binding(2)
var<uniform> uniforms: BlitUniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );

    var out: VertexOutput;
    out.position = vec4<f32>(pos[vertex_index], 0.0, 1.0);
    out.uv = uvs[vertex_index];
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let sample_uv = in.uv + uniforms.scroll_uv;
    let clamped_uv = clamp(sample_uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
    let sampled = textureSample(page_texture, page_sampler, clamped_uv);
    let in_bounds = sample_uv.x >= 0.0 && sample_uv.x <= 1.0 && sample_uv.y >= 0.0 && sample_uv.y <= 1.0;
    return select(vec4<f32>(0.06, 0.07, 0.09, 1.0), sampled, in_bounds);
}
