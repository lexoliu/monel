struct Parameters {
    bounds: vec4<f32>,
}

@group(0) @binding(0)
var source_texture: texture_2d<f32>;

@group(0) @binding(1)
var destination_texture: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(2)
var<uniform> parameters: Parameters;

@compute @workgroup_size(8, 8, 1)
fn apply(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(source_texture);
    if invocation.x >= dimensions.x || invocation.y >= dimensions.y {
        return;
    }
    let position = vec2<f32>(invocation.xy) + vec2<f32>(0.5);
    var result = vec4<f32>(0.0);
    if all(position >= parameters.bounds.xy) && all(position < parameters.bounds.zw) {
        result = textureLoad(source_texture, vec2<i32>(invocation.xy), 0);
    }
    textureStore(destination_texture, vec2<i32>(invocation.xy), result);
}
