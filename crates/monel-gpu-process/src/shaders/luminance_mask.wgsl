@group(0) @binding(0)
var source_texture: texture_2d<f32>;

@group(0) @binding(1)
var destination_texture: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn convert(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(source_texture);
    if invocation.x >= dimensions.x || invocation.y >= dimensions.y {
        return;
    }

    let coordinate = vec2<i32>(invocation.xy);
    let source = textureLoad(source_texture, coordinate, 0);
    let luminance = dot(source.rgb, vec3<f32>(0.2125, 0.7154, 0.0721)) * source.a;
    textureStore(destination_texture, coordinate, vec4<f32>(0.0, 0.0, 0.0, luminance));
}
