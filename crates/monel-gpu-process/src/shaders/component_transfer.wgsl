struct Parameters {
    values: array<vec4<u32>, 256>,
}

@group(0) @binding(0)
var source_texture: texture_2d<f32>;

@group(0) @binding(1)
var destination_texture: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(2)
var<storage, read> parameters: Parameters;

@compute @workgroup_size(8, 8, 1)
fn apply(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(source_texture);
    if invocation.x >= dimensions.x || invocation.y >= dimensions.y {
        return;
    }

    let coordinate = vec2<i32>(invocation.xy);
    let premultiplied = textureLoad(source_texture, coordinate, 0);
    var source = premultiplied;
    if premultiplied.a > 0.0 {
        source = vec4<f32>(premultiplied.rgb / premultiplied.a, premultiplied.a);
    }

    let indices = vec4<u32>(round(clamp(source, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    var result = vec4<f32>(
        f32(parameters.values[indices.r].r),
        f32(parameters.values[indices.g].g),
        f32(parameters.values[indices.b].b),
        f32(parameters.values[indices.a].a),
    ) / 255.0;
    result = vec4<f32>(result.rgb * result.a, result.a);
    textureStore(destination_texture, coordinate, result);
}
