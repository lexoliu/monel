// CoreGraphics / WebCore PlusDarker blend pass over two premultiplied RGBA16F
// textures in the surface's storage space.

@group(0) @binding(0) var dst_texture: texture_2d<f32>;
@group(0) @binding(1) var src_texture: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    var out: VertexOutput;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let coords = vec2<i32>(floor(in.position.xy));
    let dst = textureLoad(dst_texture, coords, 0);
    let src = textureLoad(src_texture, coords, 0);
    let out_a = min(1.0, src.a + dst.a);
    let out_rgb = max(
        vec3<f32>(0.0),
        src.rgb + dst.rgb + vec3<f32>(out_a - src.a - dst.a),
    );
    return vec4<f32>(out_rgb, out_a);
}
