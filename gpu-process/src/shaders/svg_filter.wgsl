struct Parameters {
    kind: u32,
    mode: u32,
    vector: vec4<f32>,
}

@group(0) @binding(0)
var input_texture: texture_2d<f32>;

@group(0) @binding(1)
var input2_texture: texture_2d<f32>;

@group(0) @binding(2)
var destination_texture: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(3)
var<uniform> parameters: Parameters;

@group(0) @binding(4)
var linear_sampler: sampler;

fn straight_rgb(color: vec4<f32>) -> vec3<f32> {
    if color.a == 0.0 {
        return vec3<f32>(0.0);
    }
    return color.rgb / color.a;
}

fn color_dodge(backdrop: f32, source: f32) -> f32 {
    if backdrop == 0.0 {
        return 0.0;
    }
    if source >= 1.0 {
        return 1.0;
    }
    return min(1.0, backdrop / (1.0 - source));
}

fn color_burn(backdrop: f32, source: f32) -> f32 {
    if backdrop >= 1.0 {
        return 1.0;
    }
    if source == 0.0 {
        return 0.0;
    }
    return 1.0 - min(1.0, (1.0 - backdrop) / source);
}

fn soft_light(backdrop: f32, source: f32) -> f32 {
    if source <= 0.5 {
        return backdrop - (1.0 - 2.0 * source) * backdrop * (1.0 - backdrop);
    }
    var d = sqrt(backdrop);
    if backdrop <= 0.25 {
        d = ((16.0 * backdrop - 12.0) * backdrop + 4.0) * backdrop;
    }
    return backdrop + (2.0 * source - 1.0) * (d - backdrop);
}

fn luminosity(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.3, 0.59, 0.11));
}

fn saturation(color: vec3<f32>) -> f32 {
    return max(color.r, max(color.g, color.b)) - min(color.r, min(color.g, color.b));
}

fn clip_color(color: vec3<f32>) -> vec3<f32> {
    let luminance = luminosity(color);
    let minimum = min(color.r, min(color.g, color.b));
    let maximum = max(color.r, max(color.g, color.b));
    var result = color;
    if minimum < 0.0 {
        result = vec3<f32>(luminance) + (result - vec3<f32>(luminance)) * luminance / (luminance - minimum);
    }
    if maximum > 1.0 {
        result = vec3<f32>(luminance) + (result - vec3<f32>(luminance)) * (1.0 - luminance) / (maximum - luminance);
    }
    return result;
}

fn set_luminosity(color: vec3<f32>, desired: f32) -> vec3<f32> {
    return clip_color(color + vec3<f32>(desired - luminosity(color)));
}

fn set_saturation(color: vec3<f32>, desired: f32) -> vec3<f32> {
    let minimum = min(color.r, min(color.g, color.b));
    let maximum = max(color.r, max(color.g, color.b));
    if maximum == minimum {
        return vec3<f32>(0.0);
    }
    return (color - vec3<f32>(minimum)) * desired / (maximum - minimum);
}

fn blend(backdrop: vec3<f32>, source: vec3<f32>, mode: u32) -> vec3<f32> {
    switch mode {
        case 1u: { return source; }
        case 2u: { return backdrop * source; }
        case 3u: { return backdrop + source - backdrop * source; }
        case 4u: { return min(backdrop, source); }
        case 5u: { return max(backdrop, source); }
        case 6u: {
            return select(
                2.0 * backdrop * source,
                1.0 - 2.0 * (1.0 - backdrop) * (1.0 - source),
                backdrop > vec3<f32>(0.5),
            );
        }
        case 7u: {
            return vec3<f32>(
                color_dodge(backdrop.r, source.r),
                color_dodge(backdrop.g, source.g),
                color_dodge(backdrop.b, source.b),
            );
        }
        case 8u: {
            return vec3<f32>(
                color_burn(backdrop.r, source.r),
                color_burn(backdrop.g, source.g),
                color_burn(backdrop.b, source.b),
            );
        }
        case 9u: {
            return select(
                2.0 * backdrop * source,
                1.0 - 2.0 * (1.0 - backdrop) * (1.0 - source),
                source > vec3<f32>(0.5),
            );
        }
        case 10u: {
            return vec3<f32>(
                soft_light(backdrop.r, source.r),
                soft_light(backdrop.g, source.g),
                soft_light(backdrop.b, source.b),
            );
        }
        case 11u: { return abs(backdrop - source); }
        case 12u: { return backdrop + source - 2.0 * backdrop * source; }
        case 13u: { return set_luminosity(set_saturation(source, saturation(backdrop)), luminosity(backdrop)); }
        case 14u: { return set_luminosity(set_saturation(backdrop, saturation(source)), luminosity(backdrop)); }
        case 15u: { return set_luminosity(source, luminosity(backdrop)); }
        case 16u: { return set_luminosity(backdrop, luminosity(source)); }
        case 17u: { return max(vec3<f32>(0.0), backdrop + source - vec3<f32>(1.0)); }
        case 18u: { return min(vec3<f32>(1.0), backdrop + source); }
        default: { return vec3<f32>(0.0); }
    }
}

fn blend_composite(source: vec4<f32>, backdrop: vec4<f32>, mode: u32) -> vec4<f32> {
    let blended = blend(straight_rgb(backdrop), straight_rgb(source), mode);
    let alpha_product = source.a * backdrop.a;
    return vec4<f32>(
        source.rgb * (1.0 - backdrop.a) + backdrop.rgb * (1.0 - source.a) + blended * alpha_product,
        source.a + backdrop.a - alpha_product,
    );
}

fn composite(source: vec4<f32>, backdrop: vec4<f32>, operation: u32, coefficients: vec4<f32>) -> vec4<f32> {
    switch operation {
        case 1u: { return source + backdrop * (1.0 - source.a); }
        case 2u: { return source * backdrop.a; }
        case 3u: { return source * (1.0 - backdrop.a); }
        case 4u: { return source * backdrop.a + backdrop * (1.0 - source.a); }
        case 5u: { return source * (1.0 - backdrop.a) + backdrop * (1.0 - source.a); }
        case 6u: {
            let arithmetic = clamp(
                coefficients.x * source * backdrop + coefficients.y * source + coefficients.z * backdrop + vec4<f32>(coefficients.w),
                vec4<f32>(0.0),
                vec4<f32>(1.0),
            );
            return vec4<f32>(min(arithmetic.rgb, vec3<f32>(arithmetic.a)), arithmetic.a);
        }
        case 7u: { return min(source + backdrop, vec4<f32>(1.0)); }
        default: { return vec4<f32>(0.0); }
    }
}

fn morphology(coordinate: vec2<i32>, dimensions: vec2<u32>, operation: u32, radius: vec2<f32>) -> vec4<f32> {
    let integer_radius = vec2<i32>(floor(radius));
    var result = select(vec4<f32>(1.0), vec4<f32>(0.0), operation == 2u);
    for (var y = -integer_radius.y; y <= integer_radius.y; y += 1) {
        for (var x = -integer_radius.x; x <= integer_radius.x; x += 1) {
            let sample_coordinate = clamp(coordinate + vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(dimensions) - vec2<i32>(1));
            let loaded = textureLoad(input_texture, sample_coordinate, 0);
            let sample = vec4<f32>(min(loaded.rgb, vec3<f32>(loaded.a)), loaded.a);
            result = select(min(result, sample), max(result, sample), operation == 2u);
        }
    }
    return result;
}

fn selected_channel(color: vec4<f32>, selector: u32) -> f32 {
    let straight = vec4<f32>(straight_rgb(color), color.a);
    switch selector {
        case 1u: { return straight.r; }
        case 2u: { return straight.g; }
        case 3u: { return straight.b; }
        case 4u: { return straight.a; }
        default: { return 0.0; }
    }
}

fn displace(coordinate: vec2<i32>, dimensions: vec2<u32>, map: vec4<f32>, packed_channels: u32, scale: vec2<f32>) -> vec4<f32> {
    let x_channel = packed_channels & 255u;
    let y_channel = (packed_channels >> 8u) & 255u;
    let offset = vec2<i32>(
        i32(scale.x * (selected_channel(map, x_channel) - 0.5) + 0.5),
        i32(scale.y * (selected_channel(map, y_channel) - 0.5) + 0.5),
    );
    let sample_coordinate = coordinate + offset;
    if any(sample_coordinate < vec2<i32>(0)) || any(sample_coordinate >= vec2<i32>(dimensions)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(input_texture, sample_coordinate, 0);
}

fn tile(position: vec2<f32>, tile_rect: vec4<f32>) -> vec4<f32> {
    let tile_size = tile_rect.zw;
    let repeated = tile_rect.xy + ((position - tile_rect.xy) % tile_size + tile_size) % tile_size;
    return textureLoad(input_texture, vec2<i32>(floor(repeated)), 0);
}

@compute @workgroup_size(8, 8, 1)
fn apply(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let dimensions = textureDimensions(input_texture);
    if invocation.x >= dimensions.x || invocation.y >= dimensions.y {
        return;
    }
    let coordinate = vec2<i32>(invocation.xy);
    let input = textureLoad(input_texture, coordinate, 0);
    let input2 = textureLoad(input2_texture, coordinate, 0);
    var result = vec4<f32>(0.0);
    switch parameters.kind {
        case 0u: { result = vec4<f32>(0.0, 0.0, 0.0, input.a); }
        case 1u: { result = vec4<f32>(parameters.vector.rgb * parameters.vector.a, parameters.vector.a); }
        case 2u: {
            let position = (vec2<f32>(invocation.xy) + vec2<f32>(0.5) - parameters.vector.xy) / vec2<f32>(dimensions);
            let inside = all(position >= vec2<f32>(0.0)) && all(position <= vec2<f32>(1.0));
            result = select(vec4<f32>(0.0), textureSampleLevel(input_texture, linear_sampler, position, 0.0), inside);
        }
        case 3u: { result = blend_composite(input, input2, parameters.mode); }
        case 4u: { result = composite(input, input2, parameters.mode, parameters.vector); }
        case 5u: { result = morphology(coordinate, dimensions, parameters.mode, parameters.vector.xy); }
        case 6u: { result = displace(coordinate, dimensions, input2, parameters.mode, parameters.vector.xy); }
        case 7u: { result = tile(vec2<f32>(invocation.xy) + vec2<f32>(0.5), parameters.vector); }
        default: { result = vec4<f32>(0.0); }
    }
    textureStore(destination_texture, coordinate, result);
}
