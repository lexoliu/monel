struct Parameters {
    direction: vec2<i32>,
    sigma: f32,
    radius: u32,
    edge_mode: u32,
    origin: vec2<u32>,
}

@group(0) @binding(0)
var source_texture: texture_2d<f32>;

@group(0) @binding(1)
var destination_texture: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(2)
var<uniform> parameters: Parameters;

@group(0) @binding(3)
var backdrop_texture: texture_storage_2d<rgba16float, write>;

fn gaussian(destination: vec2<i32>) -> vec4<f32> {
    let dimensions = textureDimensions(source_texture);
    let variance = parameters.sigma * parameters.sigma;
    var accumulated = vec4<f32>(0.0);
    var total_weight = 0.0;
    let radius = i32(parameters.radius);
    for (var offset = -radius; offset <= radius; offset += 1) {
        let distance = f32(offset);
        let weight = exp(-0.5 * distance * distance / variance);
        total_weight += weight;
        var source = destination + vec2<i32>(parameters.origin) + parameters.direction * offset;
        if parameters.edge_mode == 1u {
            source = clamp(source, vec2<i32>(0), vec2<i32>(dimensions) - vec2<i32>(1));
        } else if parameters.edge_mode == 2u {
            source = (source % vec2<i32>(dimensions) + vec2<i32>(dimensions)) % vec2<i32>(dimensions);
        }
        if all(source >= vec2<i32>(0)) && all(source < vec2<i32>(dimensions)) {
            accumulated += textureLoad(source_texture, source, 0) * weight;
        }
    }
    return accumulated / total_weight;
}

@compute @workgroup_size(8, 8, 1)
fn blur(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if all(invocation.xy < textureDimensions(destination_texture)) {
        textureStore(destination_texture, invocation.xy, gaussian(vec2<i32>(invocation.xy)));
    }
}

@compute @workgroup_size(8, 8, 1)
fn backdrop(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if all(invocation.xy < textureDimensions(backdrop_texture)) {
        textureStore(backdrop_texture, invocation.xy, gaussian(vec2<i32>(invocation.xy)));
    }
}
