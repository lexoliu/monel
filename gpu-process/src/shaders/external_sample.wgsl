// Zero-copy external image sampler rendering into Cherenkov's WORKING_FORMAT
// (Rgba16Float premultiplied linear Display P3) attachment.
// Compiled via `cherenkov_gpu::interop::shader_module`, which provides
// `space_srgb_decode`, `space_from_srgb`, and `SPACE_SRGB_TO_P3`.

struct ExternalSampleParams {
    // Inverse mapping from output pixel coordinates into tile-local source
    // pixel coordinates: x = dot(inv_row0.xy, pos) + inv_row0.z.
    inv_row0: vec4<f32>,
    inv_row1: vec4<f32>,
    // Source sub-rectangle in physical source texels: [x0, y0, width, height].
    src_rect: vec4<f32>,
    // [cell_width, cell_height, texture_width, texture_height].
    tile_size: vec4<f32>,
    // x: repeat_x (0|1), y: repeat_y (0|1),
    // z: source_kind (0=premul sRGB, 1=opaque sRGB, 2=straight sRGB,
    //                 3=premul linear P3, 4=premul encoded P3, 5=premul linear sRGB,
    //                 6=opaque encoded P3),
    // w: filter_mode (0=nearest, 1=bilinear).
    flags: vec4<u32>,
    // x: opacity multiplier, yzw: reserved.
    extra: vec4<f32>,
}

@group(0) @binding(0) var src_texture: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> params: ExternalSampleParams;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    var out: VertexOutput;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn decode_source(raw: vec4<f32>, kind: u32) -> vec4<f32> {
    switch kind {
        case 0u: {
            // Premultiplied sRGB-encoded -> premultiplied linear Display P3.
            return space_from_srgb(raw);
        }
        case 1u: {
            // Opaque sRGB-encoded (e.g. BGRX8) -> premultiplied linear Display P3.
            return vec4<f32>(SPACE_SRGB_TO_P3 * space_srgb_decode(raw.rgb), 1.0);
        }
        case 2u: {
            // Straight-alpha sRGB-encoded -> premultiplied linear Display P3.
            let lin = SPACE_SRGB_TO_P3 * space_srgb_decode(raw.rgb);
            return vec4<f32>(lin * raw.a, raw.a);
        }
        case 3u: {
            // Already premultiplied linear Display P3.
            return raw;
        }
        case 4u: {
            // Premultiplied Display P3 with sRGB transfer.
            if raw.a <= 0.0 {
                return vec4<f32>(0.0);
            }
            let straight = raw.rgb / raw.a;
            return vec4<f32>(space_srgb_decode(straight) * raw.a, raw.a);
        }
        case 5u: {
            // Premultiplied linear sRGB -> premultiplied linear Display P3.
            return vec4<f32>(SPACE_SRGB_TO_P3 * raw.rgb, raw.a);
        }
        case 6u: {
            // Opaque Display P3 with sRGB transfer (e.g. BGRX8 Display P3) -> linear Display P3.
            return vec4<f32>(space_srgb_decode(raw.rgb), 1.0);
        }
        default: {
            return space_from_srgb(raw);
        }
    }
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let pos = in.position.xy;
    var lx = params.inv_row0.x * pos.x + params.inv_row0.y * pos.y + params.inv_row0.z;
    var ly = params.inv_row1.x * pos.x + params.inv_row1.y * pos.y + params.inv_row1.z;

    let cell_w = params.tile_size.x;
    let cell_h = params.tile_size.y;
    if params.flags.x != 0u {
        lx = lx - floor(lx / cell_w) * cell_w;
    }
    if params.flags.y != 0u {
        ly = ly - floor(ly / cell_h) * cell_h;
    }

    let src_x0 = params.src_rect.x;
    let src_y0 = params.src_rect.y;
    let src_w = params.src_rect.z;
    let src_h = params.src_rect.w;

    if lx < 0.0 || lx >= src_w || ly < 0.0 || ly >= src_h {
        return vec4<f32>(0.0);
    }

    let sx = src_x0 + lx;
    let sy = src_y0 + ly;
    var raw: vec4<f32>;

    if params.flags.w == 0u {
        let min_i = vec2<i32>(i32(floor(src_x0)), i32(floor(src_y0)));
        let max_i = vec2<i32>(
            max(min_i.x, i32(ceil(src_x0 + src_w)) - 1),
            max(min_i.y, i32(ceil(src_y0 + src_h)) - 1),
        );
        let coord = clamp(vec2<i32>(floor(vec2<f32>(sx, sy))), min_i, max_i);
        raw = textureLoad(src_texture, coord, 0);
    } else {
        let cx = select(
            src_x0 + 0.5 * src_w,
            clamp(sx, src_x0 + 0.5, src_x0 + src_w - 0.5),
            src_w >= 1.0,
        );
        let cy = select(
            src_y0 + 0.5 * src_h,
            clamp(sy, src_y0 + 0.5, src_y0 + src_h - 0.5),
            src_h >= 1.0,
        );
        let uv = vec2<f32>(cx / params.tile_size.z, cy / params.tile_size.w);
        raw = textureSampleLevel(src_texture, src_sampler, uv, 0.0);
    }

    return decode_source(raw, params.flags.z) * params.extra.x;
}
