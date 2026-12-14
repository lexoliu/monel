struct Parameters {
    turbulence_type: u32,
    num_octaves: u32,
    stitch_tiles: u32,
    padding: u32,
    base_frequency: vec2<f32>,
    filter_scale: vec2<f32>,
    stitch: vec4<i32>,
}

@group(0) @binding(0) var destination_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> parameters: Parameters;
@group(0) @binding(2) var<storage, read> lattice_selector: array<u32>;
@group(0) @binding(3) var<storage, read> gradients: array<vec2<f32>>;

fn smooth_curve(value: f32) -> f32 {
    return value * value * (3.0 - 2.0 * value);
}

fn noise_channel(channel: u32, noise: vec2<f32>, stitch: vec4<i32>) -> f32 {
    let position = noise + vec2<f32>(4096.0);
    var index = vec2<i32>(position);
    var next_index = index + vec2<i32>(1);
    let fraction = position - vec2<f32>(index);

    if parameters.stitch_tiles != 0u {
        if index.x >= stitch.z { index.x -= stitch.x; }
        if next_index.x >= stitch.z { next_index.x -= stitch.x; }
        if index.y >= stitch.w { index.y -= stitch.y; }
        if next_index.y >= stitch.w { next_index.y -= stitch.y; }
    }

    index &= vec2<i32>(255);
    next_index &= vec2<i32>(255);
    let lattice_index = lattice_selector[u32(index.x)];
    let next_lattice_index = lattice_selector[u32(next_index.x)];
    let b00 = lattice_selector[lattice_index + u32(index.y)];
    let b10 = lattice_selector[next_lattice_index + u32(index.y)];
    let b01 = lattice_selector[lattice_index + u32(next_index.y)];
    let b11 = lattice_selector[next_lattice_index + u32(next_index.y)];
    let gradient_offset = channel * 256u;
    let q00 = gradients[gradient_offset + b00];
    let q10 = gradients[gradient_offset + b10];
    let q01 = gradients[gradient_offset + b01];
    let q11 = gradients[gradient_offset + b11];
    let sx = smooth_curve(fraction.x);
    let sy = smooth_curve(fraction.y);
    let upper = mix(dot(fraction, q00), dot(vec2<f32>(fraction.x - 1.0, fraction.y), q10), sx);
    let lower = mix(dot(vec2<f32>(fraction.x, fraction.y - 1.0), q01), dot(fraction - vec2<f32>(1.0), q11), sx);
    return mix(upper, lower, sy);
}

fn noise(noise_vector: vec2<f32>, stitch: vec4<i32>) -> vec4<f32> {
    return vec4<f32>(
        noise_channel(0u, noise_vector, stitch),
        noise_channel(1u, noise_vector, stitch),
        noise_channel(2u, noise_vector, stitch),
        noise_channel(3u, noise_vector, stitch)
    );
}

@compute @workgroup_size(8, 8, 1)
fn apply(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(destination_texture);
    if invocation.x >= dimensions.x || invocation.y >= dimensions.y {
        return;
    }

    let point = (vec2<f32>(invocation.xy) + vec2<f32>(1.0)) / parameters.filter_scale;
    var noise_vector = point * parameters.base_frequency;
    var stitch = parameters.stitch;
    var ratio = 1.0;
    var result = vec4<f32>(0.0);
    for (var octave = 0u; octave < parameters.num_octaves; octave++) {
        let octave_noise = noise(noise_vector, stitch);
        if parameters.turbulence_type == 1u {
            result += octave_noise / ratio;
        } else {
            result += abs(octave_noise) / ratio;
        }
        noise_vector *= 2.0;
        ratio *= 2.0;
        if parameters.stitch_tiles != 0u {
            stitch.x *= 2;
            stitch.z = 2 * stitch.z - 4096;
            stitch.y *= 2;
            stitch.w = 2 * stitch.w - 4096;
        }
    }
    if parameters.turbulence_type == 1u {
        result = result * 0.5 + vec4<f32>(0.5);
    }
    result = clamp(result, vec4<f32>(0.0), vec4<f32>(1.0));
    textureStore(destination_texture, vec2<i32>(invocation.xy), vec4<f32>(result.rgb * result.a, result.a));
}
