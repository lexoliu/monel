struct Parameters {
    kernel_size: vec2<u32>,
    target_offset: vec2<u32>,
    divisor: f32,
    bias: f32,
    edge_mode: u32,
    preserve_alpha: u32,
    unit_length: vec2<f32>,
    padding: vec2<u32>,
}

@group(0) @binding(0)
var source_texture: texture_2d<f32>;

@group(0) @binding(1)
var destination_texture: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(2)
var<uniform> parameters: Parameters;

@group(0) @binding(3)
var<storage, read> kernel: array<f32>;

fn source_pixel(position: vec2<i32>, dimensions: vec2<u32>) -> vec4<f32> {
    var coordinate = position;
    if parameters.edge_mode == 1u {
        coordinate = clamp(coordinate, vec2<i32>(0), vec2<i32>(dimensions) - vec2<i32>(1));
    } else if parameters.edge_mode == 2u {
        let size = vec2<i32>(dimensions);
        coordinate = ((coordinate % size) + size) % size;
    } else if any(coordinate < vec2<i32>(0)) || any(coordinate >= vec2<i32>(dimensions)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(source_texture, coordinate, 0);
}

@compute @workgroup_size(8, 8, 1)
fn apply(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(source_texture);
    if invocation.x >= dimensions.x || invocation.y >= dimensions.y {
        return;
    }
    let coordinate = vec2<i32>(invocation.xy);
    var total = vec4<f32>(0.0);
    for (var y = 0u; y < parameters.kernel_size.y; y += 1u) {
        for (var x = 0u; x < parameters.kernel_size.x; x += 1u) {
            let delta = vec2<f32>(
                f32(i32(x) - i32(parameters.target_offset.x)),
                f32(i32(y) - i32(parameters.target_offset.y)),
            ) * parameters.unit_length;
            let sample_coordinate = coordinate + vec2<i32>(round(delta));
            let reversed = parameters.kernel_size.x * parameters.kernel_size.y - 1u - (y * parameters.kernel_size.x + x);
            let sample = source_pixel(sample_coordinate, dimensions);
            total += sample * kernel[reversed];
        }
    }
    var result = clamp(total / parameters.divisor + vec4<f32>(parameters.bias), vec4<f32>(0.0), vec4<f32>(1.0));
    if parameters.preserve_alpha != 0u {
        let source = textureLoad(source_texture, coordinate, 0);
        result = vec4<f32>(min(result.rgb, vec3<f32>(source.a)), source.a);
    } else {
        result = vec4<f32>(min(result.rgb, vec3<f32>(result.a)), result.a);
    }
    textureStore(destination_texture, coordinate, result);
}
