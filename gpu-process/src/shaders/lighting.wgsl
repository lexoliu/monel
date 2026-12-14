struct Parameters {
    header: vec4<u32>,
    lighting_color: vec4<f32>,
    coefficients: vec4<f32>,
    light_position: vec4<f32>,
    light_direction: vec4<f32>,
    bounds: vec4<f32>,
}

@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var destination_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

fn alpha_at(position: vec2<i32>) -> f32 {
    return textureLoad(source_texture, position, 0).a;
}

fn surface_normal(position: vec2<i32>, minimum: vec2<i32>, maximum: vec2<i32>) -> vec3<f32> {
    let center = alpha_at(position);
    var normal_2d = vec2<f32>(0.0);
    var factor = vec2<f32>(-0.25);
    if all(position == minimum) {
        let right = alpha_at(position + vec2<i32>(1, 0));
        let bottom = alpha_at(position + vec2<i32>(0, 1));
        let bottom_right = alpha_at(position + vec2<i32>(1, 1));
        normal_2d = vec2<f32>(-2.0 * center + 2.0 * right - bottom + bottom_right, -2.0 * center - right + 2.0 * bottom + bottom_right);
        factor = vec2<f32>(-2.0 / 3.0);
    } else if all(position == vec2<i32>(maximum.x, minimum.y)) {
        let left = alpha_at(position - vec2<i32>(1, 0));
        let bottom_left = alpha_at(position + vec2<i32>(-1, 1));
        let bottom = alpha_at(position + vec2<i32>(0, 1));
        normal_2d = vec2<f32>(-2.0 * left + 2.0 * center - bottom_left + bottom, -left - 2.0 * center + bottom_left + 2.0 * bottom);
        factor = vec2<f32>(-2.0 / 3.0);
    } else if all(position == vec2<i32>(minimum.x, maximum.y)) {
        let right = alpha_at(position + vec2<i32>(1, 0));
        let top = alpha_at(position + vec2<i32>(0, -1));
        let top_right = alpha_at(position + vec2<i32>(1, -1));
        normal_2d = vec2<f32>(-top + top_right - 2.0 * center + 2.0 * right, -2.0 * top - top_right + 2.0 * center + right);
        factor = vec2<f32>(-2.0 / 3.0);
    } else if all(position == maximum) {
        let left = alpha_at(position + vec2<i32>(-1, 0));
        let top_left = alpha_at(position + vec2<i32>(-1, -1));
        let top = alpha_at(position + vec2<i32>(0, -1));
        normal_2d = vec2<f32>(-top_left + top - 2.0 * left + 2.0 * center, -top_left - 2.0 * top + left + 2.0 * center);
        factor = vec2<f32>(-2.0 / 3.0);
    } else if position.y == minimum.y {
        let left = alpha_at(position + vec2<i32>(-1, 0));
        let right = alpha_at(position + vec2<i32>(1, 0));
        let bottom_left = alpha_at(position + vec2<i32>(-1, 1));
        let bottom = alpha_at(position + vec2<i32>(0, 1));
        let bottom_right = alpha_at(position + vec2<i32>(1, 1));
        normal_2d = vec2<f32>(-2.0 * left + 2.0 * right - bottom_left + bottom_right, -left - 2.0 * center - right + bottom_left + 2.0 * bottom + bottom_right);
        factor = vec2<f32>(-1.0 / 3.0, -0.5);
    } else if position.y == maximum.y {
        let left = alpha_at(position + vec2<i32>(-1, 0));
        let right = alpha_at(position + vec2<i32>(1, 0));
        let top_left = alpha_at(position + vec2<i32>(-1, -1));
        let top = alpha_at(position + vec2<i32>(0, -1));
        let top_right = alpha_at(position + vec2<i32>(1, -1));
        normal_2d = vec2<f32>(-top_left + top_right - 2.0 * left + 2.0 * right, -top_left - 2.0 * top - top_right + left + 2.0 * center + right);
        factor = vec2<f32>(-1.0 / 3.0, -0.5);
    } else if position.x == minimum.x {
        let top = alpha_at(position + vec2<i32>(0, -1));
        let top_right = alpha_at(position + vec2<i32>(1, -1));
        let right = alpha_at(position + vec2<i32>(1, 0));
        let bottom = alpha_at(position + vec2<i32>(0, 1));
        let bottom_right = alpha_at(position + vec2<i32>(1, 1));
        normal_2d = vec2<f32>(-top + top_right - 2.0 * center + 2.0 * right - bottom + bottom_right, -2.0 * top - top_right + 2.0 * bottom + bottom_right);
        factor = vec2<f32>(-0.5, -1.0 / 3.0);
    } else if position.x == maximum.x {
        let top_left = alpha_at(position + vec2<i32>(-1, -1));
        let top = alpha_at(position + vec2<i32>(0, -1));
        let left = alpha_at(position + vec2<i32>(-1, 0));
        let bottom_left = alpha_at(position + vec2<i32>(-1, 1));
        let bottom = alpha_at(position + vec2<i32>(0, 1));
        normal_2d = vec2<f32>(-top_left + top - 2.0 * left + 2.0 * center - bottom_left + bottom, -top_left - 2.0 * top + bottom_left + 2.0 * bottom);
        factor = vec2<f32>(-0.5, -1.0 / 3.0);
    } else {
        let top_left = alpha_at(position + vec2<i32>(-1, -1));
        let top = alpha_at(position + vec2<i32>(0, -1));
        let top_right = alpha_at(position + vec2<i32>(1, -1));
        let left = alpha_at(position + vec2<i32>(-1, 0));
        let right = alpha_at(position + vec2<i32>(1, 0));
        let bottom_left = alpha_at(position + vec2<i32>(-1, 1));
        let bottom = alpha_at(position + vec2<i32>(0, 1));
        let bottom_right = alpha_at(position + vec2<i32>(1, 1));
        normal_2d = vec2<f32>(-top_left + top_right - 2.0 * left + 2.0 * right - bottom_left + bottom_right, -top_left - 2.0 * top - top_right + bottom_left + 2.0 * bottom + bottom_right);
    }
    return normalize(vec3<f32>(factor * normal_2d * parameters.coefficients.x, 1.0));
}

fn lighting_data(position: vec2<i32>, height: f32) -> vec4<f32> {
    if parameters.header.y == 0u {
        let azimuth = radians(parameters.light_position.x);
        let elevation = radians(parameters.light_position.y);
        let light = vec3<f32>(cos(azimuth) * cos(elevation), sin(azimuth) * cos(elevation), sin(elevation));
        return vec4<f32>(light, 1.0);
    }
    let light = parameters.light_position.xyz - vec3<f32>(vec2<f32>(position), height);
    let light_length = length(light);
    if parameters.header.y != 2u {
        return vec4<f32>(light, light_length);
    }
    let cosine = dot(light, parameters.light_direction.xyz) / light_length;
    let cone_angle = min(abs(parameters.light_direction.w), 90.0);
    let cutoff = select(0.0, cos(radians(180.0 - cone_angle)), cone_angle != 0.0);
    let full_light = cutoff - 0.016;
    if cosine > cutoff {
        return vec4<f32>(light, -light_length);
    }
    var spot_strength = select(pow(max(-cosine, 0.0), parameters.coefficients.w), -cosine, parameters.coefficients.w == 1.0);
    if cosine > full_light {
        spot_strength *= (cutoff - cosine) / (cutoff - full_light);
    }
    return vec4<f32>(light * min(spot_strength, 1.0), light_length);
}

@compute @workgroup_size(8, 8, 1)
fn apply(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(source_texture);
    if invocation.x >= dimensions.x || invocation.y >= dimensions.y {
        return;
    }
    let position = vec2<i32>(invocation.xy);
    let minimum = vec2<i32>(floor(parameters.bounds.xy));
    let maximum = vec2<i32>(ceil(parameters.bounds.zw)) - vec2<i32>(1);
    if position.x < minimum.x || position.y < minimum.y || position.x > maximum.x || position.y > maximum.y {
        textureStore(destination_texture, position, vec4<f32>(0.0));
        return;
    }
    if maximum.x - minimum.x < 2 || maximum.y - minimum.y < 2 {
        textureStore(destination_texture, position, textureLoad(source_texture, position, 0));
        return;
    }
    let source_alpha = alpha_at(position);
    let normal = surface_normal(position, minimum, maximum);
    let light_data = lighting_data(position, source_alpha * parameters.coefficients.x);
    var light_color = parameters.lighting_color.rgb;
    var light_vector = light_data.xyz;
    var light_length = abs(light_data.w);
    if parameters.header.y == 2u {
        if light_data.w < 0.0 {
            light_color = vec3<f32>(0.0);
        } else {
            let spot_strength = length(light_vector) / light_length;
            light_color *= spot_strength;
            light_vector /= max(spot_strength, 0.000001);
        }
    }
    var strength = 0.0;
    if parameters.header.x == 0u {
        strength = parameters.coefficients.y * dot(normal, light_vector) / light_length;
    } else {
        let halfway = vec3<f32>(light_vector.xy, light_vector.z + light_length);
        let cosine = max(dot(normal, halfway) / length(halfway), 0.0);
        strength = parameters.coefficients.y * select(pow(cosine, parameters.coefficients.z), cosine, parameters.coefficients.z == 1.0);
    }
    strength = clamp(strength, 0.0, 1.0);
    let rgb = min(floor(strength * light_color * 255.0 + vec3<f32>(0.0001)), vec3<f32>(255.0)) / 255.0;
    let alpha = select(1.0, max(rgb.r, max(rgb.g, rgb.b)), parameters.header.x != 0u);
    textureStore(destination_texture, position, vec4<f32>(rgb, alpha));
}
