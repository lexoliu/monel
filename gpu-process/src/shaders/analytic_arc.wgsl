struct ViewportUniform {
    inv_size: vec2<f32>,
    _pad: vec2<f32>,
}

@group(0) @binding(0) var<uniform> viewport: ViewportUniform;

struct PrimInstance {
    @location(0) center: vec2<f32>,
    // kind 0 (stroked arc, butt cap) / kind 1 (filled pie wedge):
    //   (radius, half_width, start_angle, sweep_angle)
    // kind 2 (line butt / solid rect) / kind 3 (line round) / kind 4 (line square):
    //   (half_len, half_width, axis_x, axis_y)
    // kind 5 (filled triangle with vertices center, center + geom.xy, center + geom.zw):
    //   (e1_x, e1_y, e2_x, e2_y)
    // kind 6 (filled rotated rounded rect):
    //   geom = (half_w, half_h, axis_x, axis_y),
    //   extra_packed = (pack2x16float(r_tr, r_br), pack2x16float(r_tl, r_bl))
    @location(1) geom: vec4<f32>,
    @location(2) color: vec4<f32>,  // premultiplied target-space RGBA (Unorm8x4)
    @location(3) kind: u32,
    @location(4) extra_packed: vec2<u32>,
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec2<f32>,
    @location(1) @interpolate(flat) geom: vec4<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) kind: u32,
    @location(4) @interpolate(flat) extra: vec4<f32>,
}

// Keep the full-turn tolerance used by the canvas distance field.
const FULL_TURN = 6.2831;
const EDGE_PAD = 1.5;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: PrimInstance) -> VsOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let corner = corners[vid];
    var rel: vec2<f32>;
    var px: vec2<f32>;
    var extra = vec4<f32>(0.0);
    if inst.kind <= 1u {
        let half_width = select(inst.geom.y, 0.0, inst.kind == 1u);
        let outer = inst.geom.x + half_width;
        let sweep = inst.geom.w;
        if abs(sweep) < FULL_TURN {
            // In bisector space the sweep is symmetric around +x. For a
            // reflex sweep the outer rim reaches furthest behind the center.
            let mid = inst.geom.z + 0.5 * sweep;
            let axis = vec2<f32>(cos(mid), sin(mid));
            let half_sweep = 0.5 * abs(sweep);
            let edge = vec2<f32>(cos(half_sweep), sin(half_sweep));
            let inner = select(max(inst.geom.x - half_width, 0.0), 0.0, inst.kind == 1u);
            let left = edge.x * select(inner, outer, edge.x < 0.0);
            let top = outer * select(edge.y, 1.0, edge.x < 0.0);
            rel = vec2<f32>(select(left, outer, corner.x > 0.0), corner.y * top)
                + corner * EDGE_PAD;
            px = inst.center + axis * rel.x + vec2<f32>(-axis.y, axis.x) * rel.y;
            extra = vec4<f32>(edge, 0.0, 0.0);
        } else {
            rel = corner * (outer + EDGE_PAD);
            px = inst.center + rel;
        }
    } else if inst.kind == 5u {
        let p1 = inst.geom.xy;
        let p2 = inst.geom.zw;
        let bmin = min(vec2<f32>(0.0), min(p1, p2)) - vec2<f32>(1.5);
        let bmax = max(vec2<f32>(0.0), max(p1, p2)) + vec2<f32>(1.5);
        let t = corner * 0.5 + vec2<f32>(0.5);
        rel = mix(bmin, bmax, t);
        px = inst.center + rel;
    } else {
        let half_len = inst.geom.x;
        let half_width = inst.geom.y;
        let axis = vec2<f32>(inst.geom.z, inst.geom.w);
        let perp = vec2<f32>(-axis.y, axis.x);
        let pad_len = select(1.5, half_width + 1.5, inst.kind == 3u || inst.kind == 4u);
        let lx = corner.x * (half_len + pad_len);
        let ly = corner.y * (half_width + 1.5);
        rel = vec2<f32>(lx, ly);
        px = inst.center + axis * lx + perp * ly;
    }
    let ndc = vec2<f32>(
        px.x * viewport.inv_size.x * 2.0 - 1.0,
        1.0 - px.y * viewport.inv_size.y * 2.0,
    );
    var out: VsOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.rel = rel;
    out.geom = inst.geom;
    out.color = inst.color;
    out.kind = inst.kind;
    if inst.kind == 6u {
        extra = vec4<f32>(
            unpack2x16float(inst.extra_packed.x),
            unpack2x16float(inst.extra_packed.y),
        );
    }
    out.extra = extra;
    return out;
}

@fragment
fn fs_premul(in: VsOut) -> @location(0) vec4<f32> {
    var sdf: f32;
    if in.kind <= 1u {
        let radius = in.geom.x;
        let half_width = in.geom.y;
        let dist = length(in.rel);

        if in.kind == 0u {
            sdf = abs(dist - radius) - half_width;
        } else {
            sdf = dist - radius;
        }

        if abs(in.geom.w) < FULL_TURN {
            let u = vec2<f32>(in.rel.x, abs(in.rel.y));
            let e = in.extra.xy;
            // Both angles are in [0, pi]. The cross product signs the
            // distance to the ray, whose closest point may be its origin.
            let cross = e.x * u.y - e.y * u.x;
            let signed_ray = select(-dist, dist, cross > 0.0);
            let edge_distance = select(signed_ray, cross, dot(u, e) >= 0.0);
            sdf = max(sdf, edge_distance);
        }
    } else if in.kind == 5u {
        let p0 = vec2<f32>(0.0, 0.0);
        let p1 = in.geom.xy;
        let p2 = in.geom.zw;
        let e0 = p1 - p0;
        let e1 = p2 - p1;
        let e2 = p0 - p2;
        let v0 = in.rel - p0;
        let v1 = in.rel - p1;
        let v2 = in.rel - p2;
        let pq0 = v0 - e0 * clamp(dot(v0, e0) / max(dot(e0, e0), 1e-12), 0.0, 1.0);
        let pq1 = v1 - e1 * clamp(dot(v1, e1) / max(dot(e1, e1), 1e-12), 0.0, 1.0);
        let pq2 = v2 - e2 * clamp(dot(v2, e2) / max(dot(e2, e2), 1e-12), 0.0, 1.0);
        let s = sign(e0.x * e2.y - e0.y * e2.x);
        let d = min(
            min(
                vec2<f32>(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x)),
                vec2<f32>(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x)),
            ),
            vec2<f32>(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x)),
        );
        sdf = -sqrt(d.x) * sign(d.y);
    } else if in.kind == 6u {
        let half_size = in.geom.xy;
        let r_pair = select(in.extra.zw, in.extra.xy, in.rel.x > 0.0);
        let radius = select(r_pair.x, r_pair.y, in.rel.y > 0.0);
        let q = abs(in.rel) - half_size + vec2<f32>(radius);
        sdf = min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0))) - radius;
    } else if in.kind == 3u {
        let half_len = in.geom.x;
        let half_width = in.geom.y;
        let dx = max(abs(in.rel.x) - half_len, 0.0);
        sdf = length(vec2<f32>(dx, in.rel.y)) - half_width;
    } else {
        let half_len = in.geom.x + select(0.0, in.geom.y, in.kind == 4u);
        let half_width = in.geom.y;
        let q = abs(in.rel) - vec2<f32>(half_len, half_width);
        sdf = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
    }

    let cov = clamp(0.5 - sdf, 0.0, 1.0);
    if cov <= 0.0 {
        discard;
    }
    return in.color * cov;
}
