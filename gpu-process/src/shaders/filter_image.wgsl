struct Parameters {
    source_rect: vec4<f32>,
    destination_rect: vec4<f32>,
}

@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var destination_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;
@group(0) @binding(3) var image_sampler: sampler;

@compute @workgroup_size(8, 8, 1)
fn apply(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(destination_texture);
    if invocation.x >= dimensions.x || invocation.y >= dimensions.y {
        return;
    }
    let position = vec2<f32>(invocation.xy) + vec2<f32>(0.5);
    let destination_end = parameters.destination_rect.xy + parameters.destination_rect.zw;
    if any(position < parameters.destination_rect.xy) || any(position >= destination_end) {
        textureStore(destination_texture, vec2<i32>(invocation.xy), vec4<f32>(0.0));
        return;
    }
    let relative = (position - parameters.destination_rect.xy) / parameters.destination_rect.zw;
    let source_position = parameters.source_rect.xy + relative * parameters.source_rect.zw;
    let source_dimensions = vec2<f32>(textureDimensions(source_texture));
    let sampled = textureSampleLevel(source_texture, image_sampler, source_position / source_dimensions, 0.0);
    textureStore(destination_texture, vec2<i32>(invocation.xy), sampled);
}
