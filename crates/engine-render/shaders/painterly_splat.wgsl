// Prepended with `common/pbr_brdf.wgsl` (provides `decode_octahedral_normal`).
// Painterly Pass 3: 3DGS-Native 3-Layer Coarse-to-Fine Brushstrokes (`painterly_splat.wgsl`).
// Reads bounded 3D-anchored `stroke_list` emitted by `painterly_seed.wgsl` across 3 ordered indirect draws:
//   - Layer 0 (24px tiles): Broad planar oil/watercolor block-in on low-detail surfaces
//   - Layer 1 (12px tiles): Mid-scale directional form strokes following smoothed ETF flow
//   - Layer 2 ( 6px tiles): Crisp fine detail, architectural edges & luminous highlight accents
// Features:
//   - Decoupled from raw `splat_scale` inflation (no 56x38px giant confetti stickers!)
//   - Fragment-level `gbuf_depth` + `gbuf_normal` + `gbuf_instance` silhouette & corner guard
//   - HDR highlight shoulder compression so bright streetlamps stay crisp instead of nuclear smudges
//   - Medium-specific shading: Oil/Impasto sculpted ridges vs Watercolor Edge Darkening & matte granulation

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct StyleUniform {
    splat_params: vec4<f32>,
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
};

struct PainterlyUniform {
    brush_a: vec4<f32>,      // x=brush_size, y=brush_length, z=brush_thinness, w=brush_roundness
    brush_b: vec4<f32>,      // x=brush_bend, y=brush_softness, z=bristle_density, w=grain_strength
    brush_c: vec4<f32>,      // x=streak_length, y=edge_paint_load, z=paint_opacity, w=saturation_boost
    flow_a: vec4<f32>,       // x=hue_variation, y=value_variation, z=flow_align_strength, w=depth_influence
    flow_b: vec4<f32>,       // x=detail_influence, y=min_size_mult, z=max_size_mult, w=depth_adaptive_enabled
    impasto_a: vec4<f32>,    // x=relief_strength, y=impasto_specular, z=paper_strength, w=paper_scale
    impasto_b: vec4<f32>,    // x=light_offset_x, y=light_offset_y, z=light_height, w=frame_margin_px
    ink_a: vec4<f32>,        // xyz=ink_outline_color_linear, w=ink_outline_opacity
    ink_b: vec4<f32>,        // x=ink_outline_thickness, y=ink_outline_handmade, z=flags, w=wc_paper_reserve
    frame_col: vec4<f32>,    // xyz=frame_color_linear, w=cpu_visible_override
    history_a: vec4<f32>,    // x=history_retention, y=motion_repaint_thresh, z=mixbox_blend, w=relief_light_mode
    relief_point: vec4<f32>, // x=point_u, y=point_v, z=history_valid, w=camera_reproject
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
    medium_params: vec4<f32>, // x=medium(0=Oil,1=Impasto,2=Watercolor,3=AnimeCel), y=edge_overhang_px, z=wc_edge_darkening, w=wc_granulation
    anime_a: vec4<f32>,       // x=cel_steps, y=cel_softness, z=rim_strength, w=shadow_hatch
    anime_b: vec4<f32>,       // xyz=shadow_tint_linear, w=0
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(3) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(4) var<storage, read> stroke_list: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> exposure_state: array<vec4<f32>>;
@group(0) @binding(6) var scene_hdr: texture_2d<f32>;
@group(0) @binding(7) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(8) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(9) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(10) var gbuf_instance: texture_2d<u32>;
@group(0) @binding(11) var paint_tensor: texture_2d<f32>;
@group(0) @binding(12) var paper_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,             // normalized brush coordinates in [-pad, +pad]
    @location(1) stroke_rgb_op: vec4<f32>,        // rgb = linear lit HDR pigment, a = stroke opacity
    @location(2) brush_params: vec4<f32>,         // x = bend_signed, y = roundness, z = seed_phase, w = height_scale
    @location(3) zone_mods: vec2<f32>,            // x = bristle_mult, y = grain_mult
    @location(4) center_depth_layer: vec4<f32>,   // xy = center_px, z = stroke_depth, w = layer_id
    @location(5) stroke_norm: vec3<f32>,          // world-space surface normal at stroke center
    @location(6) @interpolate(flat) stroke_inst: u32,
};

struct FsOut {
    @location(0) paint_color: vec4<f32>,
    @location(1) paint_height: vec4<f32>,
};

const QUAD_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
);

const PI_LOCAL: f32 = 3.14159265;

fn hash_u32(x: u32) -> f32 {
    var h = x;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h & 0xFFFFFFu) / 16777216.0;
}

fn rotate_hue_linear(col: vec3<f32>, angle_rad: f32) -> vec3<f32> {
    let k = vec3<f32>(0.57735027);
    let c = cos(angle_rad);
    let s = sin(angle_rad);
    return max(col * c + cross(k, col) * s + k * dot(k, col) * (1.0 - c), vec3<f32>(0.0));
}

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn quantize_anime_cel_splat(
    col_in: vec3<f32>,
    steps: f32,
    softness: f32,
    shadow_tint: vec3<f32>,
    sat_boost: f32,
) -> vec4<f32> {
    let col = max(col_in, vec3<f32>(0.0));
    let lum = luma_rec709(col);
    let l_norm = lum / (lum + 0.55);
    let n_steps = clamp(steps, 2.0, 5.0);
    let scaled = clamp(l_norm, 0.0, 0.999) * n_steps;
    let band = floor(scaled);
    let frac = scaled - band;
    let s_half = clamp(softness * 0.5, 0.01, 0.25);
    let step_t = smoothstep(0.5 - s_half, 0.5 + s_half, frac);
    let q_norm = clamp((band + step_t + 0.28) / (n_steps + 0.28), 0.03, 0.96);

    let target_lum = (q_norm * 0.55) / max(1.0 - q_norm, 0.06);
    let cel_lum = mix(lum, target_lum, smoothstep(0.008, 0.045, lum));
    let scale = clamp(cel_lum / max(lum, 1e-4), 0.18, 2.15);
    var q_col = col * scale;

    let q_l = luma_rec709(q_col);
    q_col = max(mix(vec3<f32>(q_l), q_col, sat_boost), vec3<f32>(0.0));

    let shadow_w = 1.0 - smoothstep(0.18, 0.62, l_norm);
    let lit_w = smoothstep(0.55, 0.85, l_norm);
    let tint_l = max(luma_rec709(shadow_tint), 0.15);
    let norm_tint = mix(vec3<f32>(1.0), shadow_tint / tint_l, 0.72);
    let lit_warm = vec3<f32>(1.03, 1.01, 0.96);
    let tint_mult = mix(mix(vec3<f32>(1.0), norm_tint, shadow_w * 0.65), lit_warm, lit_w * 0.35);
    q_col = max(q_col * tint_mult, vec3<f32>(0.0));
    return vec4<f32>(q_col, shadow_w);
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
    return mix(lin, km, 0.80);
}

fn rgb_to_hsv(c_in: vec3<f32>) -> vec3<f32> {
    let c = c_in / max(1.0, max(c_in.r, max(c_in.g, c_in.b)));
    let cmax = max(c.r, max(c.g, c.b));
    let cmin = min(c.r, min(c.g, c.b));
    let delta = cmax - cmin;
    var h = 0.0;
    if (delta > 1e-4) {
        if (cmax == c.r) {
            h = (c.g - c.b) / delta;
            if (h < 0.0) { h = h + 6.0; }
        } else if (cmax == c.g) {
            h = (c.b - c.r) / delta + 2.0;
        } else {
            h = (c.r - c.g) / delta + 4.0;
        }
        h = fract(h / 6.0);
    }
    let s = select(0.0, delta / cmax, cmax > 1e-4);
    return vec3<f32>(h, s, cmax);
}

fn eval_brush_zone_mod(rgb: vec3<f32>) -> vec4<f32> {
    var acc = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    let hsv = rgb_to_hsv(max(rgb, vec3<f32>(0.0)));
    for (var i = 0u; i < 4u; i = i + 1u) {
        let zm = paint_u.zone_mods[i];
        if (zm.x <= 0.0) {
            continue;
        }
        let zb = paint_u.zone_bounds[i];
        let h_match = select(
            hsv.x >= zb.x && hsv.x <= zb.y,
            hsv.x >= zb.x || hsv.x <= zb.y,
            zb.x > zb.y
        );
        if (h_match && hsv.y >= zb.z && hsv.z >= zb.w) {
            acc = vec4<f32>(acc.x * zm.x, acc.y * zm.y, acc.z * zm.z, acc.w * zm.w);
        }
    }
    return acc;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    var out: VsOut;
    if (iid >= arrayLength(&stroke_list)) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let entry = stroke_list[iid];
    let splat_idx = entry.x;
    let layer_id = entry.y;
    if (splat_idx >= arrayLength(&projected)) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let p = projected[splat_idx];
    let radius = p.center_depth_radius.w;
    if (radius <= 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let center_px = p.center_depth_radius.xy;
    let ipx = clamp(vec2<i32>(floor(center_px)), vec2<i32>(0), dims - vec2<i32>(1));

    // Double-check surface visibility (defensive guard against stale/empty slots)
    let g_depth = textureLoad(gbuf_depth, ipx, 0).r;
    let g_alb_a = textureLoad(gbuf_albedo, ipx, 0).a;
    if (g_alb_a < 0.08 || g_depth <= 1e-4 || g_depth >= 900.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let g_inst = textureLoad(gbuf_instance, ipx, 0).r;
    let g_norm = decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy);

    // Stable 3D-world-locked random traits per splat
    let meta_bits = bitcast<u32>(p.normal_meta.w);
    let seed_byte = (meta_bits >> 24u) & 0xFFu;
    let h0 = hash_u32(splat_idx * 1664525u + seed_byte * 1013904223u + 17u);
    let h1 = hash_u32(splat_idx * 22695477u + seed_byte * 374761393u + 53u);
    let h2 = hash_u32(splat_idx * 1103515245u + seed_byte * 668265263u + 97u);
    let h3 = hash_u32(splat_idx * 636413622u + seed_byte * 2147483647u + 131u);

    let medium = u32(paint_u.medium_params.x + 0.5);
    let is_anime = medium == 3u;

    // Correlated stroke profile (broad swipe / sculpted dab / crisp accent)
    var len_var = 1.0;
    var wid_var = 1.0;
    var round_off = 0.0;
    if (h0 < 0.34) {
        len_var = 1.05 + h1 * 0.20;
        wid_var = 0.96 + h2 * 0.16;
        round_off = -0.10;
    } else if (h0 < 0.72) {
        len_var = 0.84 + h1 * 0.22;
        wid_var = 0.88 + h2 * 0.18;
        round_off = 0.14;
    } else {
        len_var = 1.14 + h1 * 0.24;
        wid_var = 0.72 + h2 * 0.16;
        round_off = -0.05;
    }
    if (is_anime) {
        // Sleek decisive tapered Japanese anime marker/brush flick proportions
        len_var = len_var * 1.12;
        wid_var = wid_var * 0.86;
    }

    let zmod = eval_brush_zone_mod(max(p.color_ramp.rgb, vec3<f32>(0.0)));
    let tensor = textureLoad(paint_tensor, ipx, 0);
    let t_conf = length(tensor.xy);
    let adaptive_scale = tensor.w;

    // ─── Smoothed ETF-Dominant Orientation (fixes jittery isotropic mesh-splat angles) ───
    let inv_s1 = max(length(p.inv_axes.xy), 1e-4);
    let splat_dir1 = p.inv_axes.xy / inv_s1;
    let theta_splat = atan2(splat_dir1.y, splat_dir1.x);

    // Fallback smooth surface-normal tangent when ETF confidence is weak on flat planes
    let view_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let n_view = view_rot * g_norm;
    let norm_tangent = vec2<f32>(-n_view.y, n_view.x);
    let theta_fallback = select(theta_splat, atan2(norm_tangent.y, norm_tangent.x), length(norm_tangent) > 0.15);

    let theta_tensor = 0.5 * atan2(tensor.y, tensor.x);
    var delta = theta_tensor - theta_fallback;
    delta = delta - PI_LOCAL * round(delta / PI_LOCAL);
    let align_w = clamp(paint_u.flow_a.z * smoothstep(0.04, 0.38, t_conf), 0.0, 1.0);
    // Subtle hand jitter (stronger on broad L0, tighter on crisp L2 details & disciplined for Anime Cel)
    let jitter_amp = select(select(0.24, 0.17, layer_id == 1u), 0.10, layer_id >= 2u) * select(1.0, 0.52, is_anime);
    let angle_jitter = (h3 - 0.5) * jitter_amp * (1.0 - t_conf * 0.55);
    let theta_final = theta_fallback + delta * align_w + angle_jitter;

    let u_dir = vec2<f32>(cos(theta_final), sin(theta_final));
    let v_dir = vec2<f32>(-u_dir.y, u_dir.x);

    // ─── Coarse-to-Fine Bounded Stroke Dimensions (100% decoupled from splat_scale blow-up!) ───
    // Layer 0 (24px tile): broad planar block-in    (len 8..22px, wid 5..13px)
    // Layer 1 (12px tile): mid-scale form strokes   (len 4.5..12.5px, wid 2.8..7.5px)
    // Layer 2 ( 6px tile): crisp detail & accents   (len 2.2..6.5px, wid 1.5..4.2px)
    var base_r = 7.0;
    var min_len = 4.2;
    var max_len = 12.5;
    var min_wid = 2.6;
    var max_wid = 7.5;
    if (layer_id == 0u) {
        base_r = 13.5;
        min_len = 8.0;
        max_len = 22.0;
        min_wid = 5.0;
        max_wid = 13.0;
    } else if (layer_id >= 2u) {
        base_r = 3.4;
        min_len = 2.2;
        max_len = 6.5;
        min_wid = 1.5;
        max_wid = 4.2;
    }

    let size_mult = paint_u.brush_a.x * adaptive_scale * zmod.x;
    let zone_cap = clamp(zmod.x, 0.5, 1.75);
    let half_len = clamp(
        base_r * size_mult * paint_u.brush_a.y * len_var * 0.78,
        min_len,
        max_len * zone_cap
    );
    let half_wid = clamp(
        base_r * size_mult / max(paint_u.brush_a.z, 0.45) * wid_var * 0.62,
        min_wid,
        max_wid * zone_cap
    );

    let bend_signed = (h2 * 2.0 - 1.0) * paint_u.brush_b.x * select(1.0, 0.65, layer_id >= 2u);
    let pad_u = 1.12;
    let pad_v = 1.12 + abs(bend_signed) * 0.55;

    let corner = QUAD_CORNERS[vid];
    let local_uv = vec2<f32>(corner.x * pad_u, corner.y * pad_v);
    let offset_px = u_dir * (local_uv.x * half_len) + v_dir * (local_uv.y * half_wid);
    let px = center_px + offset_px;

    // ─── Same-Surface Bilateral 5-Tap Color Sampling + Emissive Spike Shoulder Compression ───
    let exp_mult = max(exposure_state[0].x, 1e-4);
    let depth_tol = max(0.18, g_depth * 0.055);
    let c0 = max(textureLoad(scene_hdr, ipx, 0).rgb * exp_mult, vec3<f32>(0.0));
    var sum_c = c0;
    var sum_w = 1.0;
    let offs = array<vec2<i32>, 4>(
        vec2<i32>( 1,  0),
        vec2<i32>(-1,  0),
        vec2<i32>( 0,  1),
        vec2<i32>( 0, -1)
    );
    for (var k = 0; k < 4; k = k + 1) {
        let np = clamp(ipx + offs[k], vec2<i32>(0), dims - vec2<i32>(1));
        let nd = textureLoad(gbuf_depth, np, 0).r;
        let ni = textureLoad(gbuf_instance, np, 0).r;
        if (abs(nd - g_depth) <= depth_tol && ni == g_inst) {
            let nc = max(textureLoad(scene_hdr, np, 0).rgb * exp_mult, vec3<f32>(0.0));
            sum_c = sum_c + nc;
            sum_w = sum_w + 1.0;
        }
    }
    var lit_rgb = sum_c / sum_w;

    // Soft HDR highlight shoulder prevents bright streetlamps from turning into giant neon blobs
    let raw_lum = dot(lit_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let hdr_cap = select(select(2.2, 2.8, layer_id == 1u), 4.2, layer_id >= 2u);
    if (raw_lum > hdr_cap) {
        let comp_lum = hdr_cap + (raw_lum - hdr_cap) / (1.0 + (raw_lum - hdr_cap) * 0.65);
        lit_rgb = lit_rgb * (comp_lum / max(raw_lum, 1e-4));
    }

    var height_scale = (0.58 + h2 * 0.78) * select(1.0, 0.82, layer_id >= 2u);

    if (is_anime) {
        // ─── ANIME CEL PIGMENT: Clean Stepped Cel Value + Subtle Hand-Painted Variation ───
        let cel_res = quantize_anime_cel_splat(
            lit_rgb,
            paint_u.anime_a.x,
            paint_u.anime_a.y,
            paint_u.anime_b.xyz,
            paint_u.brush_c.w,
        );
        lit_rgb = cel_res.rgb;
        let hue_shift = (h1 - 0.5) * 2.0 * paint_u.flow_a.x * 1.1;
        if (abs(hue_shift) > 1e-4) {
            lit_rgb = rotate_hue_linear(lit_rgb, hue_shift);
        }
        let val_mult = 1.0 + (h3 - 0.5) * 2.0 * paint_u.flow_a.y * 0.65;
        lit_rgb = max(lit_rgb * val_mult, vec3<f32>(0.0));
        // Carry shadow band weight into fs_main via brush_params.w
        height_scale = cel_res.w;
    } else {
        // ─── Arcane-Inspired Chromatic Pigment Richness & Warm-Lit / Cool-Shadow Shifting ───
        let lum = dot(lit_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        lit_rgb = max(mix(vec3<f32>(lum), lit_rgb, paint_u.brush_c.w), vec3<f32>(0.0));
        let hue_shift = (h1 - 0.5) * 2.0 * paint_u.flow_a.x * 2.0;
        if (abs(hue_shift) > 1e-4) {
            lit_rgb = rotate_hue_linear(lit_rgb, hue_shift);
        }
        let val_mult = 1.0 + (h3 - 0.5) * 2.0 * paint_u.flow_a.y;
        let warm_cool = clamp((lum - 0.34) * 0.95, -1.0, 1.0) * paint_u.flow_a.y * 0.48;
        let temp_tint = vec3<f32>(1.0 + warm_cool * 0.32, 1.0 + warm_cool * 0.06, 1.0 - warm_cool * 0.44);
        if (paint_u.history_a.z > 0.001) {
            let pigment_target = mix(vec3<f32>(0.06, 0.14, 0.54), vec3<f32>(0.96, 0.80, 0.26), clamp(lum * 0.75 + 0.15, 0.0, 1.0));
            let km_col = mixbox_lerp_hdr(lit_rgb * val_mult, pigment_target, 0.28);
            lit_rgb = max(mix(lit_rgb * val_mult * temp_tint, km_col, paint_u.history_a.z), vec3<f32>(0.0));
        } else {
            lit_rgb = max(lit_rgb * val_mult * temp_tint, vec3<f32>(0.0));
        }
    }

    let layer_op_scale = select(select(0.76, 0.88, layer_id == 1u), 0.96, layer_id >= 2u);
    let wc_scale = select(1.0, 0.72, medium == 2u);
    let stroke_op = clamp(paint_u.brush_c.z * zmod.w * layer_op_scale * wc_scale * (0.88 + h0 * 0.18), 0.08, 0.98);
    let roundness = clamp(paint_u.brush_a.w + round_off, 0.0, 1.0);

    let ndc_x = (px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / vh) * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.local_uv = local_uv;
    out.stroke_rgb_op = vec4<f32>(lit_rgb, stroke_op);
    out.brush_params = vec4<f32>(bend_signed, roundness, h3 * 64.0 + h0 * 13.0, height_scale);
    out.zone_mods = zmod.yz;
    out.center_depth_layer = vec4<f32>(center_px.x, center_px.y, g_depth, f32(layer_id));
    out.stroke_norm = g_norm;
    out.stroke_inst = g_inst;
    return out;
}

fn hash11(p: f32) -> f32 {
    return fract(sin(p * 127.1 + 311.7) * 43758.5453123);
}

fn noise1d(x: f32) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(hash11(i), hash11(i + 1.0), u);
}

fn sd_rounded_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let u = in.local_uv.x;
    let bend = in.brush_params.x;
    let roundness = in.brush_params.y;
    let seed_phase = in.brush_params.z;
    let height_scale = in.brush_params.w;

    // 1. Parabolic centerline bend
    let vb = in.local_uv.y - bend * (u * u - 0.35);
    if (abs(u) > 1.12 || abs(vb) > 1.12) {
        discard;
    }

    // 2. Fragment-Level Depth, Instance & Planar-Corner Silhouette Guard
    let dims = vec2<i32>(textureDimensions(gbuf_depth));
    let fpx = clamp(vec2<i32>(floor(in.clip_pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let frag_d = textureLoad(gbuf_depth, fpx, 0).r;
    let frag_bg = frag_d <= 1e-4 || frag_d >= 900.0;
    let stroke_d = in.center_depth_layer.z;
    let depth_tol = max(0.18, min(stroke_d, max(frag_d, 0.15)) * 0.068);

    // 2a. Strict Foreground Protection: a background stroke NEVER paints over a closer foreground object!
    if (!frag_bg && frag_d < stroke_d - depth_tol) {
        discard;
    }

    // 2b. Controlled Silhouette Overhang: prevent foreground poles/leaves/lamps from painting 20px into sky/buildings
    var sil_mask = 1.0;
    let frag_inst = textureLoad(gbuf_instance, fpx, 0).r;
    let past_silhouette = frag_bg
        || (frag_d > stroke_d + depth_tol)
        || (frag_inst != in.stroke_inst && abs(frag_d - stroke_d) > depth_tol * 0.35);

    if (past_silhouette) {
        let overhang = paint_u.medium_params.y;
        if (overhang <= 0.08) {
            discard;
        }
        let to_center = in.center_depth_layer.xy - in.clip_pos.xy;
        let dist_c = length(to_center);
        if (dist_c > 1e-3) {
            let dir_c = to_center / dist_c;
            let back_full = clamp(vec2<i32>(floor(in.clip_pos.xy + dir_c * min(overhang, dist_c))), vec2<i32>(0), dims - vec2<i32>(1));
            let bd_full = textureLoad(gbuf_depth, back_full, 0).r;
            if (bd_full <= 1e-4 || abs(bd_full - stroke_d) > depth_tol) {
                discard;
            }
            let back_half = clamp(vec2<i32>(floor(in.clip_pos.xy + dir_c * min(overhang * 0.5, dist_c))), vec2<i32>(0), dims - vec2<i32>(1));
            let bd_half = textureLoad(gbuf_depth, back_half, 0).r;
            let near_edge = bd_half > 1e-4 && abs(bd_half - stroke_d) <= depth_tol;
            sil_mask = select(0.45, 0.85, near_edge);
        }
    } else {
        // 2c. Arcane Planar Corner Guard: keep 90-degree architectural corners crisp instead of smearing across planes
        let frag_n = decode_octahedral_normal(textureLoad(gbuf_normal, fpx, 0).xy);
        let ndot = dot(frag_n, in.stroke_norm);
        if (ndot < 0.20) {
            discard;
        }
        sil_mask = smoothstep(0.20, 0.62, ndot);
    }

    let medium = u32(paint_u.medium_params.x + 0.5);
    let is_watercolor = medium == 2u;
    let is_anime = medium == 3u;

    // 3. Medium-Specific Brush Silhouette SDF
    var d_sdf = 0.0;
    var softness = max(paint_u.brush_b.y, 0.02);
    if (is_anime) {
        // Tapered lenticular / crescent anime marker & G-Pen brush flick (fuller start, sharp pointed flick tail)
        let u_shift = clamp(u * 0.92 + 0.08, -1.0, 1.0);
        let taper_exp = mix(0.55, 0.92, 1.0 - roundness);
        let taper = max(0.06, pow(clamp(1.0 - u_shift * u_shift, 0.0, 1.0), taper_exp));
        let edge_wobble = (noise1d(u * 3.8 + seed_phase) - 0.5) * 0.028;
        let d_side = (abs(vb) - taper * 0.88) + edge_wobble;
        let d_ends = abs(u) - 0.98;
        d_sdf = max(d_side, d_ends);
        softness = clamp(paint_u.brush_b.y * 0.45, 0.015, 0.14);
    } else {
        // Rounded-rectangle-to-ellipse SDF with subtle organic edge wobble (Oil / Impasto / Watercolor)
        let corner_r = mix(0.22, 0.96, roundness);
        let d_box = sd_rounded_box(vec2<f32>(u, vb), vec2<f32>(0.96, 0.94), corner_r);
        let d_ell = length(vec2<f32>(u, vb)) - 0.96;
        let edge_wobble = (noise1d(u * 4.5 + seed_phase) - 0.5) * 0.055
            + (noise1d(vb * 6.0 + seed_phase * 1.7) - 0.5) * 0.035;
        d_sdf = mix(d_box, d_ell, roundness * 0.65) + edge_wobble;
    }

    let base_cov = 1.0 - smoothstep(-softness, softness, d_sdf);
    if (base_cov <= 0.005) {
        discard;
    }

    // 4. Procedural bristle / nib tracks along major stroke axis
    let bristle_dens = paint_u.brush_b.z * in.zone_mods.x * 0.42;
    let grain_str = paint_u.brush_b.w * in.zone_mods.y;
    let streak_len = max(paint_u.brush_c.x, 0.2);

    let track_coord = vb * bristle_dens + seed_phase * 3.1;
    let b1 = noise1d(track_coord + noise1d(u * (2.4 / streak_len) + seed_phase) * 0.85);
    let b2 = noise1d(track_coord * 2.35 + 19.3 + u * (1.4 / streak_len));
    let bristle = clamp(b1 * 0.62 + b2 * 0.38, 0.0, 1.0);

    // 5. Loaded-start (u = -1) to dry-feathered-end (u = +1) paint falloff
    let along01 = clamp(u * 0.5 + 0.5, 0.0, 1.0);
    let dry_tail = smoothstep(select(0.62, 0.72, is_anime), 1.02, along01);
    let dry_strength = select(0.38 + 0.42 * min(grain_str, 1.2), 0.16 + 0.32 * min(grain_str, 1.0), is_anime);
    let dry_mask = clamp(1.0 - dry_tail * (1.0 - bristle) * dry_strength, 0.0, 1.0);

    // 6. Canvas-anchored cold-press paper tooth
    let p_px = vec2<i32>(floor(in.clip_pos.xy * paint_u.impasto_a.w)) & vec2<i32>(255);
    let paper_h = textureLoad(paper_tex, p_px, 0).r;
    let paper_bite = 1.0 - (1.0 - paper_h) * paint_u.impasto_a.z * (0.28 + 0.50 * (1.0 - base_cov));

    let cov = clamp(base_cov * dry_mask * paper_bite * sil_mask, 0.0, 1.0);
    let alpha = clamp(cov * in.stroke_rgb_op.a, 0.0, 1.0);
    if (alpha < 0.025) {
        discard;
    }

    let interior = clamp(-d_sdf, 0.0, 1.0);
    let rim_dist = (d_sdf + 0.13) / 0.12;
    let rim_ridge = exp(-rim_dist * rim_dist) * paint_u.brush_c.y * (1.0 - dry_tail * 0.55);

    var out_rgb: vec3<f32>;
    var stroke_height: f32;
    var height_g: f32;

    if (is_anime) {
        // Anime Cel / Hand-Painted Marker dab: crisp flat cel body, subtle directional nib streak,
        // optional fine axial dry-pen accent in shadow bands, zero 3D oil impasto ridge!
        let shadow_w = clamp(height_scale, 0.0, 1.0);
        let nib_streak = 1.0 + (bristle - 0.5) * 0.045 * min(grain_str, 1.0);
        var anime_rgb = max(in.stroke_rgb_op.rgb * nib_streak, vec3<f32>(0.0));
        if (shadow_w > 0.35 && paint_u.anime_a.w > 0.01) {
            let pen_lines = smoothstep(0.68, 0.88, sin(vb * 22.0 + seed_phase * 2.0) * 0.5 + 0.5);
            let hatch_mix = pen_lines * paint_u.anime_a.w * smoothstep(0.35, 0.78, shadow_w) * 0.16;
            anime_rgb = mix(anime_rgb, paint_u.ink_a.rgb * 0.8 + anime_rgb * 0.2, hatch_mix);
        }
        out_rgb = max(anime_rgb, vec3<f32>(0.0));
        stroke_height = 0.02;
        height_g = shadow_w;
    } else if (is_watercolor) {
        // Watercolor dab: translucent pigment pooling (EDGE DARKENING & SATURATION), matte flat paper, granulation!
        let wc_edge_dark = paint_u.medium_params.z;
        let wc_gran = paint_u.medium_params.w;
        let edge_pool = clamp(rim_ridge * wc_edge_dark * 1.15, 0.0, 0.85);
        let base_l = dot(in.stroke_rgb_op.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        var wc_rgb = max(mix(vec3<f32>(base_l), in.stroke_rgb_op.rgb, 1.0 + edge_pool * 0.42), vec3<f32>(0.0));
        // Darken drying wash rim & settle into cold-press paper valleys
        let valley = clamp(1.0 - paper_h, 0.0, 1.0);
        wc_rgb = wc_rgb * (1.0 - edge_pool * 0.28) * (1.0 - valley * wc_gran * 0.22);
        out_rgb = max(wc_rgb, vec3<f32>(0.0));
        stroke_height = 0.02;
        height_g = clamp(edge_pool, 0.0, 1.0);
    } else {
        // Oil / Impasto dab: sculpted raised body + edge paint load rim + crisp bristle ridges
        let dome = pow(clamp(interior * 1.65, 0.0, 1.0), 0.42);
        let bristle_ridge = (bristle - 0.5) * 0.20 * min(grain_str, 1.4);
        let impasto_boost = select(0.85, 1.18, medium == 1u);
        stroke_height = clamp((dome * 0.70 + rim_ridge * 0.95 + bristle_ridge) * height_scale * impasto_boost, 0.04, 1.85);

        let bristle_pigment = 1.0 + (bristle - 0.5) * 0.07 * min(grain_str, 1.4) + rim_ridge * 0.035;
        out_rgb = max(in.stroke_rgb_op.rgb * bristle_pigment, vec3<f32>(0.0));
        height_g = clamp(cov, 0.0, 1.0);
    }

    var out: FsOut;
    out.paint_color = vec4<f32>(out_rgb, alpha);
    out.paint_height = vec4<f32>(stroke_height, height_g, 0.0, alpha);
    return out;
}
