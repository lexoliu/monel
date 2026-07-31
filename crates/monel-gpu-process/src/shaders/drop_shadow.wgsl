struct Parameters {
    offset: vec2<f32>,
    color: vec4<f32>,
}

@group(0) @binding(0)
var source_texture: texture_2d<f32>;

@group(0) @binding(1)
var blurred_texture: texture_2d<f32>;

@group(0) @binding(2)
var destination_texture: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(3)
var<uniform> parameters: Parameters;

fn transparent_alpha(coordinate: vec2<i32>, dimensions: vec2<u32>) -> f32 {
    if any(coordinate < vec2<i32>(0)) || any(coordinate >= vec2<i32>(dimensions)) {
        return 0.0;
    }
    return textureLoad(blurred_texture, coordinate, 0).a;
}

fn bilinear_alpha(position: vec2<f32>, dimensions: vec2<u32>) -> f32 {
    let base = vec2<i32>(floor(position));
    let fraction = fract(position);
    let top = mix(
        transparent_alpha(base, dimensions),
        transparent_alpha(base + vec2<i32>(1, 0), dimensions),
        fraction.x,
    );
    let bottom = mix(
        transparent_alpha(base + vec2<i32>(0, 1), dimensions),
        transparent_alpha(base + vec2<i32>(1, 1), dimensions),
        fraction.x,
    );
    return mix(top, bottom, fraction.y);
}

@compute @workgroup_size(8, 8, 1)
fn compose(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(source_texture);
    if invocation.x >= dimensions.x || invocation.y >= dimensions.y {
        return;
    }

    let coordinate = vec2<i32>(invocation.xy);
    let source = textureLoad(source_texture, coordinate, 0);
    let shadow_source = vec2<f32>(coordinate) - parameters.offset;
    let shadow_alpha = bilinear_alpha(shadow_source, dimensions) * parameters.color.a;
    let shadow = vec4<f32>(parameters.color.rgb * shadow_alpha, shadow_alpha);
    let result = source + shadow * (1.0 - source.a);
    textureStore(destination_texture, coordinate, result);
}
