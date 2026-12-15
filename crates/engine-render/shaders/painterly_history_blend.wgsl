// Painterly Pass 3.5 (only dispatched when `history_enabled`):
// Temporal Pigment & Impasto Height Ping-Pong Blend with Motion-Gated Repaint & Mixbox Pigment Mixing.

struct PainterlyUniform {
    brush_a: vec4<f32>,
    brush_b: vec4<f32>,
    brush_c: vec4<f32>,
    flow_a: vec4<f32>,
    flow_b: vec4<f32>,
    impasto_a: vec4<f32>,
    impasto_b: vec4<f32>,
    ink_a: vec4<f32>,
    ink_b: vec4<f32>,
    frame_col: vec4<f32>,
    history_a: vec4<f32>,      // x=retention, y=motion_repaint_thresh, z=mixbox_blend, w=relief_light_mode
    relief_point: vec4<f32>,   // x=point_u, y=point_v, z=history_valid, w=camera_reproject
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
    medium_params: vec4<f32>,
    anime_a: vec4<f32>,
    anime_b: vec4<f32>,
    seed_tiles: vec4<u32>,
};

@group(0) @binding(0) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(1) var cur_paint_color: texture_2d<f32>;
@group(0) @binding(2) var cur_paint_height: texture_2d<f32>;
@group(0) @binding(3) var prev_paint_color: texture_2d<f32>;
@group(0) @binding(4) var prev_paint_height: texture_2d<f32>;
@group(0) @binding(5) var gbuf_velocity: texture_2d<f32>;
@group(0) @binding(6) var linear_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FsOut {
    @location(0) out_color: vec4<f32>,
    @location(1) out_height: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn mixbox_rgb_to_ks(c: vec3<f32>) -> vec3<f32> {
    let r = clamp(c, vec3<f32>(0.002), vec3<f32>(0.998));
    return ((vec3<f32>(1.0) - r) * (vec3<f32>(1.0) - r)) / (2.0 * r);
}

fn mixbox_ks_to_rgb(ks: vec3<f32>) -> vec3<f32> {
    let k = max(ks, vec3<f32>(0.0));
    return clamp(vec3<f32>(1.0) + k - sqrt(k * k + 2.0 * k), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn mixbox_lerp_hdr(a: vec3<f32>, b: vec3<f32>, t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let peak = max(1.0, max(max(a.r, max(a.g, a.b)), max(b.r, max(b.g, b.b))));
    let an = clamp(a / peak, vec3<f32>(0.0), vec3<f32>(1.0));
    let bn = clamp(b / peak, vec3<f32>(0.0), vec3<f32>(1.0));
    let ks = mix(mixbox_rgb_to_ks(an), mixbox_rgb_to_ks(bn), t);
    let km = mixbox_ks_to_rgb(ks) * peak;
    let lin = mix(a, b, t);
    return mix(lin, km, 0.78);
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let dims = vec2<i32>(textureDimensions(cur_paint_color));
    let ipx = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    let cur_c = textureLoad(cur_paint_color, ipx, 0);
    let cur_h = textureLoad(cur_paint_height, ipx, 0);

    var out: FsOut;
    if (paint_u.relief_point.z < 0.5) {
        out.out_color = cur_c;
        out.out_height = cur_h;
        return out;
    }

    let vdims = vec2<i32>(textureDimensions(gbuf_velocity, 0));
    let vpx = clamp(vec2<i32>(floor(in.uv * vec2<f32>(vdims))), vec2<i32>(0), vdims - vec2<i32>(1));
    let vel = textureLoad(gbuf_velocity, vpx, 0).xy;
    let prev_uv = in.uv - vel;
    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
        out.out_color = cur_c;
        out.out_height = cur_h;
        return out;
    }

    let prev_c = textureSampleLevel(prev_paint_color, linear_sampler, prev_uv, 0.0);
    let prev_h = textureSampleLevel(prev_paint_height, linear_sampler, prev_uv, 0.0);

    let denom = max(0.25, max(length(cur_c.rgb), length(prev_c.rgb)));
    let diff = length(cur_c.rgb - prev_c.rgb) / denom;
    let thresh = max(paint_u.history_a.y, 0.002);
    let repaint_w = smoothstep(thresh, thresh * 2.5 + 0.02, diff);
    let retain = clamp(paint_u.history_a.x * (1.0 - repaint_w * 0.88), 0.0, 0.98);

    let medium = u32(paint_u.medium_params.x + 0.5);
    let lin_rgb = mix(cur_c.rgb, prev_c.rgb, retain);
    var blended_rgb = lin_rgb;
    // Skip Kubelka-Munk Mixbox for Watercolor (spectral transmittance) and AnimeCel (clean cel bands)
    if (medium < 2u && paint_u.history_a.z > 0.001) {
        let mb = mixbox_lerp_hdr(cur_c.rgb, prev_c.rgb, retain);
        blended_rgb = mix(lin_rgb, mb, paint_u.history_a.z);
    }

    let out_a = select(
        mix(cur_c.a, prev_c.a, retain),
        mix(cur_c.a, max(cur_c.a, prev_c.a), retain),
        medium < 2u
    );
    var out_h = mix(cur_h, prev_h, retain);
    if (medium == 1u) {
        // Impasto: preserve peak stacked height in .r while linearly blending gloss/ridge/flatten in .gba
        out_h = vec4<f32>(
            mix(cur_h.r, max(cur_h.r, prev_h.r), retain),
            mix(cur_h.gba, prev_h.gba, retain)
        );
    } else if (medium == 0u) {
        out_h = mix(cur_h, max(cur_h, prev_h), retain);
    }

    out.out_color = vec4<f32>(max(blended_rgb, vec3<f32>(0.0)), out_a);
    out.out_height = out_h;
    return out;
}
