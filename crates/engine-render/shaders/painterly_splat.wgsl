// Prepended with `common/pbr_brdf.wgsl` (provides `PI`, `decode_octahedral_normal`, `SHADING_*`).
// Painterly 4.0 Pass 3: Multi-Medium 2D Brush-Atlas 3DGS-Native Brushstrokes (`painterly_splat.wgsl`).
// Reads bounded 3D-anchored `stroke_list` emitted by `painterly_seed.wgsl` across 3 ordered indirect draws
// and dispatches into 4 medium-specialized fragment entry points (`fs_oil`, `fs_impasto`, `fs_watercolor`, `fs_anime_cel`):
//   - Oil (`fs_oil`): 3D-foreshortened chisel/filbert stamps, Fine Linen dry-brush scumbling, Mixbox micro-contrast, low relief.
//   - Impasto (`fs_impasto`): Swirling Hog-Bristle ribbons & Palette-Knife slabs, 3-point wet-on-wet pigment pickup,
//     premultiplied additive height-stacking + knife-scraping RT1 (`One / OneMinusSrcAlpha / Add`).
//   - Watercolor (`fs_watercolor`): Broad cold-press washes, Beer-Lambert optical density glazing (`Zero / Src / Add`),
//     capillary overhang, coffee-ring rims, wet granulation vs L2 dry-brush hilltop skip, `Max` RT1 state.
//   - AnimeCel (`fs_anime_cel`): Snapped decoupled cel-band gouache terminator strokes, Ghibli leaf clusters & G-Pen flicks.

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
    brush_a: vec4<f32>,       // x=brush_size, y=brush_length, z=brush_thinness, w=brush_roundness
    brush_b: vec4<f32>,       // x=brush_bend, y=brush_softness, z=bristle_density, w=grain_strength
    brush_c: vec4<f32>,       // x=streak_length, y=edge_paint_load, z=paint_opacity, w=saturation_boost
    flow_a: vec4<f32>,        // x=hue_variation, y=value_variation, z=flow_align_strength, w=depth_influence
    flow_b: vec4<f32>,        // x=detail_influence, y=min_size_mult, z=max_size_mult, w=depth_adaptive_enabled
    impasto_a: vec4<f32>,     // x=relief_strength, y=impasto_specular, z=paper_strength, w=paper_scale
    impasto_b: vec4<f32>,     // x=light_offset_x, y=light_offset_y, z=light_height, w=frame_margin_px
    ink_a: vec4<f32>,         // xyz=ink_outline_color_linear, w=ink_outline_opacity
    ink_b: vec4<f32>,         // x=ink_outline_thickness, y=ink_outline_handmade, z=flags, w=wc_paper_reserve
    frame_col: vec4<f32>,     // xyz=frame_color_linear, w=cpu_visible_override
    history_a: vec4<f32>,     // x=history_retention, y=motion_repaint_thresh, z=mixbox_blend, w=relief_light_mode
    relief_point: vec4<f32>,  // x=point_u, y=point_v, z=history_valid, w=camera_reproject
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
    medium_params: vec4<f32>, // x=medium(0=Oil,1=Impasto,2=Watercolor,3=AnimeCel), y=edge_overhang_px, z=wc_edge_darkening, w=wc_granulation
    anime_a: vec4<f32>,       // x=cel_steps, y=cel_softness, z=rim_strength, w=shadow_hatch
    anime_b: vec4<f32>,       // xyz=shadow_tint_linear, w=0
    seed_tiles: vec4<u32>,    // xyz=tile_l0, tile_l1, tile_l2, w=0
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
@group(0) @binding(12) var paper_atlas: texture_2d_array<f32>;
@group(0) @binding(13) var brush_atlas: texture_2d_array<f32>;
@group(0) @binding(14) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(15) var direct_hdr: texture_2d<f32>;
@group(0) @binding(16) var paper_repeat_sampler: sampler;
@group(0) @binding(17) var brush_clamp_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,             // normalized brush coordinates in [-pad, +pad]
    @location(1) stroke_rgb_op: vec4<f32>,        // rgb = linear pigment (or Beer-Lambert opt_density for Watercolor), a = stroke opacity
    @location(2) brush_params: vec4<f32>,         // x = bend_signed, y = roundness, z = seed_phase, w = height_scale / pigment_w / shadow_w
    @location(3) zone_mods: vec2<f32>,            // x = bristle_mult, y = grain_mult
    @location(4) center_depth_layer: vec4<f32>,   // xy = center_px, z = stroke_depth, w = layer_id
    @location(5) stroke_norm: vec3<f32>,          // world-space surface normal at stroke center
    @location(6) @interpolate(flat) stroke_inst: u32,
    @location(7) pigment_start: vec3<f32>,        // Impasto wet-on-wet c_start / Oil chisel partner / AnimeCel (term_w, is_foliage, 0)
    @location(8) pigment_side: vec3<f32>,         // Impasto wet-on-wet c_side lateral pickup
    @location(9) @interpolate(flat) stroke_variant: u32, // 0..7 deterministic brush atlas variant within medium slice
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

fn compress_hdr_shoulder(col: vec3<f32>, hdr_cap: f32) -> vec3<f32> {
    let raw_lum = luma_rec709(col);
    if (raw_lum > hdr_cap) {
        let comp_lum = hdr_cap + (raw_lum - hdr_cap) / (1.0 + (raw_lum - hdr_cap) * 0.65);
        return col * (comp_lum / max(raw_lum, 1e-4));
    }
    return col;
}

fn grade_oil_impasto_pigment(
    col_in: vec3<f32>,
    hue_shift: f32,
    val_mult: f32,
    sat_boost: f32,
) -> vec3<f32> {
    let lum = luma_rec709(col_in);
    var col = max(mix(vec3<f32>(lum), col_in, sat_boost), vec3<f32>(0.0));
    if (abs(hue_shift) > 1e-4) {
        col = rotate_hue_linear(col, hue_shift);
    }
    let warm_cool = clamp((lum - 0.34) * 0.95, -1.0, 1.0) * paint_u.flow_a.y * 0.48;
    let temp_tint = vec3<f32>(1.0 + warm_cool * 0.32, 1.0 + warm_cool * 0.06, 1.0 - warm_cool * 0.44);
    if (paint_u.history_a.z > 0.001) {
        let pigment_target = mix(
            vec3<f32>(0.06, 0.14, 0.54),
            vec3<f32>(0.96, 0.80, 0.26),
            clamp(lum * 0.75 + 0.15, 0.0, 1.0)
        );
        let km_col = mixbox_lerp_hdr(col * val_mult, pigment_target, 0.28);
        return max(mix(col * val_mult * temp_tint, km_col, paint_u.history_a.z), vec3<f32>(0.0));
    }
    return max(col * val_mult * temp_tint, vec3<f32>(0.0));
}

fn sample_surface_guarded_hdr(
    pos_px: vec2<f32>,
    dims: vec2<i32>,
    ref_depth: f32,
    ref_inst: u32,
    depth_tol: f32,
    exp_mult: f32,
    fallback: vec3<f32>,
) -> vec3<f32> {
    let sp = clamp(vec2<i32>(floor(pos_px)), vec2<i32>(0), dims - vec2<i32>(1));
    let sd = textureLoad(gbuf_depth, sp, 0).r;
    let sa = textureLoad(gbuf_albedo, sp, 0).a;
    if (sa < 0.08 || sd <= 1e-4 || sd >= 50000.0) {
        return fallback;
    }
    let si = textureLoad(gbuf_instance, sp, 0).r;
    if (abs(sd - ref_depth) > depth_tol * 1.45 && si != ref_inst) {
        return fallback;
    }
    if (abs(sd - ref_depth) > depth_tol * 2.2) {
        return fallback;
    }
    return max(textureLoad(scene_hdr, sp, 0).rgb * exp_mult, vec3<f32>(0.0));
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

    // Double-check surface visibility
    let g_depth = textureLoad(gbuf_depth, ipx, 0).r;
    let g_alb_center = textureLoad(gbuf_albedo, ipx, 0);
    if (g_alb_center.a < 0.08 || g_depth <= 1e-4 || g_depth >= 50000.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let g_inst = textureLoad(gbuf_instance, ipx, 0).r;
    let g_norm = decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy);
    let pbr_u = textureLoad(gbuf_pbr, ipx, 0);
    let shading_model = pbr_u.a & 0xFu;
    let is_foliage = shading_model == SHADING_TWOSIDED_FOLIAGE;

    // Scaled textureLoad for direct_hdr (unfilterable in VS BGL; supports half-res or full-res direct lighting)
    let d_dims = vec2<i32>(textureDimensions(direct_hdr));
    let d_px = clamp(
        vec2<i32>(floor((center_px / max(vec2<f32>(dims), vec2<f32>(1.0))) * vec2<f32>(d_dims))),
        vec2<i32>(0),
        d_dims - vec2<i32>(1)
    );
    let direct_s = textureLoad(direct_hdr, d_px, 0);
    let shadow_vis = clamp(direct_s.a, 0.0, 1.0);

    // Stable 3D-world-locked random traits per splat
    let meta_bits = bitcast<u32>(p.normal_meta.w);
    let seed_byte = (meta_bits >> 24u) & 0xFFu;
    let h0 = hash_u32(splat_idx * 1664525u + seed_byte * 1013904223u + 17u);
    let h1 = hash_u32(splat_idx * 22695477u + seed_byte * 374761393u + 53u);
    let h2 = hash_u32(splat_idx * 1103515245u + seed_byte * 668265263u + 97u);
    let h3 = hash_u32(splat_idx * 636413622u + seed_byte * 2147483647u + 131u);
    let h4 = hash_u32(splat_idx * 3266489917u + seed_byte * 668265263u + 211u);

    let medium = u32(paint_u.medium_params.x + 0.5);
    let is_oil = medium == 0u;
    let is_impasto = medium == 1u;
    let is_watercolor = medium == 2u;
    let is_anime = medium == 3u;

    // Correlated stroke profile
    var len_var = 1.0;
    var wid_var = 1.0;
    var round_off = 0.0;
    if (h0 < 0.34) {
        len_var = 1.05 + h1 * 0.22;
        wid_var = 0.96 + h2 * 0.16;
        round_off = -0.10;
    } else if (h0 < 0.72) {
        len_var = 0.84 + h1 * 0.22;
        wid_var = 0.88 + h2 * 0.18;
        round_off = 0.14;
    } else {
        len_var = 1.16 + h1 * 0.26;
        wid_var = 0.72 + h2 * 0.18;
        round_off = -0.05;
    }
    if (is_anime) {
        len_var = len_var * select(1.12, 0.96, is_foliage && layer_id == 0u);
        wid_var = wid_var * select(0.84, 1.15, is_foliage && layer_id == 0u);
    } else if (is_watercolor && layer_id < 2u) {
        // Broad organic wash blooms
        len_var = 0.92 + h1 * 0.32;
        wid_var = 0.88 + h2 * 0.32;
    }

    let zmod = eval_brush_zone_mod(max(p.color_ramp.rgb, vec3<f32>(0.0)));
    let tensor = textureLoad(paint_tensor, ipx, 0);
    let t_conf = length(tensor.xy);
    let adaptive_scale = tensor.w;

    // ─── Smoothed ETF-Dominant Orientation ───
    let inv_s1 = max(length(p.inv_axes.xy), 1e-4);
    let splat_dir1 = p.inv_axes.xy / inv_s1;
    let theta_splat = atan2(splat_dir1.y, splat_dir1.x);

    let view_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let n_view = normalize(view_rot * g_norm);
    let norm_tangent = vec2<f32>(-n_view.y, n_view.x);
    let theta_fallback = select(theta_splat, atan2(norm_tangent.y, norm_tangent.x), length(norm_tangent) > 0.15);

    let theta_tensor = 0.5 * atan2(tensor.y, tensor.x);
    var delta = theta_tensor - theta_fallback;
    delta = delta - PI * round(delta / PI);
    let align_w = clamp(paint_u.flow_a.z * smoothstep(0.04, 0.38, t_conf), 0.0, 1.0);

    var jitter_amp = select(select(0.24, 0.17, layer_id == 1u), 0.10, layer_id >= 2u);
    if (is_anime) {
        jitter_amp = jitter_amp * 0.45;
    } else if (is_watercolor && layer_id < 2u) {
        jitter_amp = jitter_amp * 1.45;
    }
    let angle_jitter = (h3 - 0.5) * jitter_amp * (1.0 - t_conf * 0.55);

    // Van Gogh swirling low-freq curl bias for Impasto on calm planes
    var curl_bias = 0.0;
    if (is_impasto) {
        let swirl = sin(center_px.x * 0.014 + center_px.y * 0.009)
            * cos(center_px.y * 0.013 - center_px.x * 0.007);
        curl_bias = swirl * 0.65 * (1.0 - smoothstep(0.05, 0.42, t_conf));
    }
    let theta_final = theta_fallback + delta * align_w + angle_jitter + curl_bias;

    let u_dir = vec2<f32>(cos(theta_final), sin(theta_final));
    let v_dir = vec2<f32>(-u_dir.y, u_dir.x);

    // ─── Per-Medium Relaxed Coarse-to-Fine Stroke Bounds ───
    var base_r = 9.5;
    var min_len = 5.0;
    var max_len = 15.0;
    var min_wid = 3.0;
    var max_wid = 8.5;

    if (is_oil) {
        // Oil: L0 10..28 x 6..15, L1 5..15 x 3..8.5, L2 2.5..8 x 1.5..4.5
        if (layer_id == 0u) {
            base_r = 17.5; min_len = 10.0; max_len = 28.0; min_wid = 6.0; max_wid = 15.0;
        } else if (layer_id == 1u) {
            base_r = 9.5;  min_len = 5.0;  max_len = 15.0; min_wid = 3.0; max_wid = 8.5;
        } else {
            base_r = 4.6;  min_len = 2.5;  max_len = 8.0;  min_wid = 1.5; max_wid = 4.5;
        }
    } else if (is_impasto) {
        // Impasto: L0 14..38 x 7..18, L1 8..22 x 3.5..9.5, L2 3.5..10 x 2.0..5.5
        if (layer_id == 0u) {
            base_r = 24.5; min_len = 14.0; max_len = 38.0; min_wid = 7.0; max_wid = 18.0;
        } else if (layer_id == 1u) {
            base_r = 14.0; min_len = 8.0;  max_len = 22.0; min_wid = 3.5; max_wid = 9.5;
        } else {
            base_r = 6.2;  min_len = 3.5;  max_len = 10.0; min_wid = 2.0; max_wid = 5.5;
        }
    } else if (is_watercolor) {
        // Watercolor: L0 26..56 x 18..42, L1 12..28 x 8..20, L2 5..13 x 2.5..6.5
        if (layer_id == 0u) {
            base_r = 42.0; min_len = 26.0; max_len = 56.0; min_wid = 18.0; max_wid = 42.0;
        } else if (layer_id == 1u) {
            base_r = 21.0; min_len = 12.0; max_len = 28.0; min_wid = 8.0;  max_wid = 20.0;
        } else {
            base_r = 8.5;  min_len = 5.0;  max_len = 13.0; min_wid = 2.5;  max_wid = 6.5;
        }
    } else {
        // AnimeCel: L0 10..24 x 7..16 (foliage), L1 6..15 x 2.5..6.5 (terminator), L2 3..9 x 1.2..3.5 (flicks)
        if (layer_id == 0u) {
            base_r = 16.5; min_len = 10.0; max_len = 24.0; min_wid = 7.0; max_wid = 16.0;
        } else if (layer_id == 1u) {
            base_r = 9.8;  min_len = 6.0;  max_len = 15.0; min_wid = 2.5; max_wid = 6.5;
        } else {
            base_r = 5.2;  min_len = 3.0;  max_len = 9.0;  min_wid = 1.2; max_wid = 3.5;
        }
    }

    let size_mult = paint_u.brush_a.x * adaptive_scale * zmod.x;
    let zone_cap = clamp(zmod.x, 0.5, 1.75);
    let len_aspect = select(paint_u.brush_a.y, max(paint_u.brush_a.y, 0.95), is_watercolor && layer_id < 2u);
    let wid_aspect = select(max(paint_u.brush_a.z, 0.45), clamp(paint_u.brush_a.z * 0.72, 0.45, 1.25), is_watercolor && layer_id < 2u);

    let half_len = clamp(
        base_r * size_mult * len_aspect * len_var * 0.86,
        min_len,
        max_len * zone_cap
    );
    var half_wid = clamp(
        base_r * size_mult / wid_aspect * wid_var * 0.68,
        min_wid,
        max_wid * zone_cap
    );

    // Oil 3D surface-plane foreshortening: flat chisel strokes wrap perspective-accurately around 3D planes!
    if (is_oil) {
        half_wid = clamp(half_wid * mix(0.42, 1.0, abs(n_view.z)), min_wid * 0.50, max_wid * zone_cap);
    }

    // Stronger swirling curl bend (1.6x) for Impasto; cleaner bend for AnimeCel
    let bend_mult = select(select(1.0, 1.6, is_impasto), 0.70, is_anime);
    let bend_signed = (h2 * 2.0 - 1.0) * paint_u.brush_b.x * bend_mult * select(1.0, 0.65, layer_id >= 2u);
    let pad_u = 1.06;
    let pad_v = 1.06 + abs(bend_signed) * 0.52;

    let corner = QUAD_CORNERS[vid];
    let local_uv = vec2<f32>(corner.x * pad_u, corner.y * pad_v);
    let offset_px = u_dir * (local_uv.x * half_len) + v_dir * (local_uv.y * half_wid);
    let px = center_px + offset_px;

    // ─── Deterministic Brush Atlas Variant Selection (0..7 within medium slice) ───
    var stroke_variant = 0u;
    let v_hash = u32(h0 * 1024.0 + h4 * 37.0);
    if (is_oil) {
        // 0..3 Flat Chisel/Filbert, 4..5 Dry Scumble, 6..7 Crisp Liner
        if (layer_id >= 2u && h4 < 0.68) {
            stroke_variant = 6u + (v_hash & 1u);
        } else if (layer_id <= 1u && h4 >= 0.72) {
            stroke_variant = 4u + (v_hash & 1u);
        } else {
            stroke_variant = v_hash & 3u;
        }
    } else if (is_impasto) {
        // 0..4 Hog-Bristle Ribbons (~65%), 5..7 Palette-Knife Slabs (~35% on L0/L1!)
        if (layer_id < 2u && h4 >= 0.65) {
            stroke_variant = 5u + (v_hash % 3u);
        } else {
            stroke_variant = v_hash % 5u;
        }
    } else if (is_watercolor) {
        // 0..3 Organic fBm+Worley blooms, 4..5 Cauliflower backruns, 6..7 Dry-Brush tails (L2)
        if (layer_id >= 2u) {
            stroke_variant = 6u + (v_hash & 1u);
        } else if (h4 >= 0.65) {
            stroke_variant = 4u + (v_hash & 1u);
        } else {
            stroke_variant = v_hash & 3u;
        }
    } else {
        // AnimeCel: 0..3 Chisel/Gouache terminator, 4..5 Ghibli leaf clusters, 6..7 Tapered G-Pen flicks
        if (is_foliage && (layer_id == 0u || h4 < 0.62)) {
            stroke_variant = 4u + (v_hash & 1u);
        } else if (layer_id >= 2u) {
            stroke_variant = 6u + (v_hash & 1u);
        } else {
            stroke_variant = v_hash & 3u;
        }
    }

    // ─── Same-Surface Bilateral 5-Tap HDR & Albedo Sampling ───
    let exp_mult = max(exposure_state[0].x, 1e-4);
    let depth_tol = max(0.18, g_depth * 0.055);
    let c0 = max(textureLoad(scene_hdr, ipx, 0).rgb * exp_mult, vec3<f32>(0.0));
    let alb0 = clamp(g_alb_center.rgb / max(g_alb_center.a, 0.12), vec3<f32>(0.02), vec3<f32>(1.0));
    var sum_c = c0;
    var sum_alb = alb0;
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
            let na_raw = textureLoad(gbuf_albedo, np, 0);
            let na = clamp(na_raw.rgb / max(na_raw.a, 0.12), vec3<f32>(0.02), vec3<f32>(1.0));
            sum_c = sum_c + nc;
            sum_alb = sum_alb + na;
            sum_w = sum_w + 1.0;
        }
    }
    let hdr_cap = select(select(2.2, 2.8, layer_id == 1u), 4.2, layer_id >= 2u);
    var lit_rgb = compress_hdr_shoulder(sum_c / sum_w, hdr_cap);
    let albedo_clean = sum_alb / sum_w;

    var height_scale = (0.58 + h2 * 0.72) * select(1.0, 0.82, layer_id >= 2u);
    var pigment_start = lit_rgb;
    var pigment_side = lit_rgb;

    if (is_oil) {
        let hue_shift = (h1 - 0.5) * 2.0 * paint_u.flow_a.x * 1.8;
        let val_mult = 1.0 + (h3 - 0.5) * 2.0 * paint_u.flow_a.y;
        lit_rgb = grade_oil_impasto_pigment(lit_rgb, hue_shift, val_mult, paint_u.brush_c.w);
        // Subtle warm/cool chisel-edge micro-contrast partner pigment for fs_oil
        let edge_sign = select(-1.0, 1.0, h4 >= 0.5);
        let chisel_tint = vec3<f32>(1.0 + 0.06 * edge_sign, 1.0 + 0.015 * edge_sign, 1.0 - 0.075 * edge_sign);
        pigment_start = max(lit_rgb * chisel_tint * (1.0 + 0.05 * edge_sign), vec3<f32>(0.0));
        pigment_side = lit_rgb;
        height_scale = (0.55 + h2 * 0.65) * select(1.0, 0.80, layer_id >= 2u);
    } else if (is_impasto) {
        let hue_shift = (h1 - 0.5) * 2.0 * paint_u.flow_a.x * 2.1;
        let val_mult = 1.0 + (h3 - 0.5) * 2.0 * paint_u.flow_a.y;

        // 3-point surface-guarded wet-on-wet pigment pickup (c_start, c_mid, c_side)
        let raw_start = compress_hdr_shoulder(
            sample_surface_guarded_hdr(
                center_px - u_dir * (0.55 * half_len),
                dims, g_depth, g_inst, depth_tol, exp_mult, lit_rgb
            ),
            hdr_cap
        );
        let raw_side = compress_hdr_shoulder(
            sample_surface_guarded_hdr(
                center_px + v_dir * (0.65 * half_wid),
                dims, g_depth, g_inst, depth_tol, exp_mult, lit_rgb
            ),
            hdr_cap
        );

        lit_rgb = grade_oil_impasto_pigment(lit_rgb, hue_shift, val_mult, paint_u.brush_c.w);
        pigment_start = grade_oil_impasto_pigment(raw_start, hue_shift * 0.75, val_mult * (0.96 + h0 * 0.08), paint_u.brush_c.w);
        // Add subtle expressive wet-on-wet lateral contrast so bristle lanes read richly even on broad planes
        let side_hue = hue_shift + (h4 - 0.5) * max(paint_u.flow_a.x * 1.4, 0.08);
        let side_val = val_mult * (0.93 + h2 * 0.16);
        pigment_side = grade_oil_impasto_pigment(raw_side, side_hue, side_val, paint_u.brush_c.w * 1.06);
        height_scale = (0.82 + h2 * 0.68) * select(select(1.18, 1.02, layer_id == 1u), 0.90, layer_id >= 2u);
    } else if (is_watercolor) {
        // High-key Beer-Lambert optical density `opt_density = -log(r_wc)` from decoupled albedo + scene_hdr + highlight reserve
        let irr = luma_rec709(lit_rgb) / max(luma_rec709(albedo_clean), 0.06);
        let key_lit = clamp(pow(irr / (irr + 0.42), 0.72), 0.16, 1.06);
        let wc_reserve = paint_u.ink_b.w;
        let reserve = smoothstep(0.60, 0.96, key_lit * (0.50 + 0.50 * luma_rec709(albedo_clean))) * wc_reserve;

        var r_wc = clamp(albedo_clean * mix(0.32, 1.08, key_lit), vec3<f32>(0.04), vec3<f32>(0.995));
        let hdr_l = max(luma_rec709(lit_rgb), 1e-4);
        let alb_l = max(luma_rec709(albedo_clean), 0.06);
        let light_tint = clamp((lit_rgb / hdr_l) / max(albedo_clean / alb_l, vec3<f32>(0.15)), vec3<f32>(0.65), vec3<f32>(1.45));
        r_wc = clamp(r_wc * mix(vec3<f32>(1.0), light_tint, 0.35), vec3<f32>(0.04), vec3<f32>(0.995));

        let r_l = luma_rec709(r_wc);
        r_wc = clamp(mix(vec3<f32>(r_l), r_wc, paint_u.brush_c.w * 1.18), vec3<f32>(0.04), vec3<f32>(0.995));
        let hue_shift = (h1 - 0.5) * 2.0 * paint_u.flow_a.x * 1.1;
        if (abs(hue_shift) > 1e-4) {
            r_wc = clamp(rotate_hue_linear(r_wc, hue_shift), vec3<f32>(0.04), vec3<f32>(0.995));
        }
        r_wc = mix(r_wc, vec3<f32>(0.995), reserve);

        // Pass Beer-Lambert optical density D = -ln(R_wc) in stroke_rgb_op.rgb!
        lit_rgb = -log(clamp(r_wc, vec3<f32>(0.04), vec3<f32>(0.995)));
        height_scale = clamp(1.0 - reserve, 0.15, 1.0); // pigment_weight for granulation
    } else {
        // AnimeCel: Decoupled Albedo x Irradiance snapped cel-band color (matching painterly_bg.wgsl fs_anime_cel!)
        let irr_rgb = lit_rgb / max(albedo_clean, vec3<f32>(0.05));
        let e_scene = luma_rec709(irr_rgb);
        let is_emissive = (shading_model == SHADING_UNLIT)
            || (e_scene > 3.6 && luma_rec709(lit_rgb) > 1.8);

        let e_norm = e_scene / (e_scene + 0.65);
        let sun_dir = normalize(style.sun_relight.xyz);
        let ndotl = dot(g_norm, sun_dir);
        let ao = f32(pbr_u.b) / 255.0;
        let sun_active = smoothstep(0.02, 0.20, style.sun_color.w);
        let sun_guide = smoothstep(-0.18, 0.72, ndotl) * mix(0.26, 1.0, shadow_vis) * mix(0.68, 1.0, ao);
        let l_cel = clamp(mix(e_norm, sun_guide, 0.52 * sun_active), 0.0, 1.0);

        let aa = clamp(paint_u.anime_a.y * 0.16, 0.010, 0.085);
        let t_lit = 0.50;
        let t_deep = 0.21;
        let w_lit = smoothstep(t_lit - aa, t_lit + aa, l_cel);
        let w_deep = 1.0 - smoothstep(t_deep - aa, t_deep + aa, l_cel);

        let irr_chroma = clamp(irr_rgb / max(e_scene, 1e-3), vec3<f32>(0.55), vec3<f32>(1.65));
        let lit_band = albedo_clean * mix(vec3<f32>(1.0), irr_chroma, 0.50) * vec3<f32>(1.04, 1.01, 0.96) * 0.92;

        let sh_tint_n = paint_u.anime_b.xyz / max(luma_rec709(paint_u.anime_b.xyz), 0.15);
        let core_sh = mix(albedo_clean * sh_tint_n, paint_u.anime_b.xyz * max(luma_rec709(albedo_clean), 0.16), 0.28) * 0.44;
        let deep_sh = core_sh * vec3<f32>(0.58, 0.62, 0.78);

        var anime_col = mix(mix(core_sh, deep_sh, w_deep), lit_band, w_lit);
        let term_sss = exp(-pow((l_cel - t_lit) / 0.052, 2.0));
        anime_col = anime_col * mix(vec3<f32>(1.0), vec3<f32>(1.16, 1.02, 0.88), term_sss * 0.55);

        let a_lum = luma_rec709(anime_col);
        anime_col = max(mix(vec3<f32>(a_lum), anime_col, mix(1.0, paint_u.brush_c.w, 0.65)), vec3<f32>(0.0));

        // Disciplined tiny jitter (hue_var <= 0.005) — zero confetti!
        let tiny_hue = (h1 - 0.5) * 2.0 * min(paint_u.flow_a.x, 0.005);
        if (abs(tiny_hue) > 1e-5) {
            anime_col = rotate_hue_linear(anime_col, tiny_hue);
        }
        let tiny_val = 1.0 + (h3 - 0.5) * 2.0 * min(paint_u.flow_a.y * 0.35, 0.03);
        anime_col = max(anime_col * tiny_val, vec3<f32>(0.0));

        lit_rgb = select(anime_col, lit_rgb, is_emissive);
        // Pass clean decoupled shadow_w in brush_params.w and term_sss in pigment_start.x
        height_scale = select(clamp(1.0 - w_lit + w_deep * 0.35, 0.0, 1.0), 0.0, is_emissive);
        pigment_start = vec3<f32>(term_sss, select(0.0, 1.0, is_foliage), 0.0);
    }

    let layer_op_scale = select(select(0.78, 0.90, layer_id == 1u), 0.96, layer_id >= 2u);
    let med_op_scale = select(select(1.0, 1.06, is_impasto), 0.82, is_watercolor);
    let stroke_op = clamp(paint_u.brush_c.z * zmod.w * layer_op_scale * med_op_scale * (0.88 + h0 * 0.18), 0.10, 0.98);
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
    out.pigment_start = pigment_start;
    out.pigment_side = pigment_side;
    out.stroke_variant = stroke_variant;
    return out;
}

// Shared fragment-level depth, instance & planar-corner silhouette guard.
// Returns sil_mask in [0, 1]; <= 0.0 means discard.
fn eval_surface_guard(in: VsOut, overhang_px: f32, relax_watercolor: bool) -> f32 {
    let dims = vec2<i32>(textureDimensions(gbuf_depth));
    let fpx = clamp(vec2<i32>(floor(in.clip_pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let frag_d = textureLoad(gbuf_depth, fpx, 0).r;
    let frag_bg = frag_d <= 1e-4 || frag_d >= 50000.0;
    let stroke_d = in.center_depth_layer.z;
    let min_d = min(stroke_d, max(frag_d, 0.15));
    let depth_tol = max(0.18, min_d * 0.068);
    let fg_tol = select(depth_tol, max(0.35, min_d * 0.10), relax_watercolor);

    // 1. Strict foreground protection: background stroke never paints over closer foreground object
    if (!frag_bg && frag_d < stroke_d - fg_tol) {
        return 0.0;
    }

    // 2. Controlled silhouette overhang
    let frag_inst = textureLoad(gbuf_instance, fpx, 0).r;
    let past_silhouette = frag_bg
        || (frag_d > stroke_d + depth_tol)
        || (frag_inst != in.stroke_inst && abs(frag_d - stroke_d) > depth_tol * select(0.35, 0.75, relax_watercolor));

    if (past_silhouette) {
        if (overhang_px <= 0.08) {
            return 0.0;
        }
        let to_center = in.center_depth_layer.xy - in.clip_pos.xy;
        let dist_c = length(to_center);
        if (dist_c > 1e-3) {
            let dir_c = to_center / dist_c;
            let back_full = clamp(
                vec2<i32>(floor(in.clip_pos.xy + dir_c * min(overhang_px, dist_c))),
                vec2<i32>(0),
                dims - vec2<i32>(1)
            );
            let bd_full = textureLoad(gbuf_depth, back_full, 0).r;
            if (bd_full <= 1e-4 || abs(bd_full - stroke_d) > depth_tol * select(1.0, 1.45, relax_watercolor)) {
                return 0.0;
            }
            let back_half = clamp(
                vec2<i32>(floor(in.clip_pos.xy + dir_c * min(overhang_px * 0.5, dist_c))),
                vec2<i32>(0),
                dims - vec2<i32>(1)
            );
            let bd_half = textureLoad(gbuf_depth, back_half, 0).r;
            let near_edge = bd_half > 1e-4 && abs(bd_half - stroke_d) <= depth_tol * select(1.0, 1.45, relax_watercolor);
            return select(0.45, 0.85, near_edge);
        }
        return 0.85;
    }

    // 3. Planar corner guard: keep crisp architectural corners instead of smearing across 90-degree planes
    let frag_n = decode_octahedral_normal(textureLoad(gbuf_normal, fpx, 0).xy);
    let ndot = dot(frag_n, in.stroke_norm);
    let min_ndot = select(0.20, 0.05, relax_watercolor);
    if (ndot < min_ndot) {
        return 0.0;
    }
    return smoothstep(min_ndot, select(0.62, 0.48, relax_watercolor), ndot);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 1. OIL PAINTING (Sculpted / Fortiche / Alla Prima)
//    - Brush Atlas Layers 0..7 + Paper Atlas Layer 0 (Fine Linen)
//    - Dry-brush scumbling over linen weave, Mixbox chisel-edge contrast, low relief
// ═══════════════════════════════════════════════════════════════════════════════
@fragment
fn fs_oil(in: VsOut) -> FsOut {
    let u = in.local_uv.x;
    let vb = in.local_uv.y - in.brush_params.x * (u * u - 0.35);
    if (abs(u) > 1.04 || abs(vb) > 1.04) {
        discard;
    }

    let sil_mask = eval_surface_guard(in, paint_u.medium_params.y, false);
    if (sil_mask <= 0.005) {
        discard;
    }

    let layer_id = u32(in.center_depth_layer.w + 0.5);
    let brush_lod = select(0.0, select(0.5, 1.2, layer_id >= 2u), layer_id >= 1u);
    let stamp_uv = clamp(vec2<f32>(u * 0.5 + 0.5, vb * 0.5 + 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let variant = i32(in.stroke_variant & 7u);
    let stamp = textureSampleLevel(brush_atlas, brush_clamp_sampler, stamp_uv, variant, brush_lod);

    let paper_uv = in.clip_pos.xy * paint_u.impasto_a.w / 256.0;
    let paper = textureSampleLevel(paper_atlas, paper_repeat_sampler, paper_uv, 0, 0.0);
    let linen_h = paper.r;

    // Dry-brush scumbling over Fine Linen weave near edges and stroke tail
    let along01 = clamp(u * 0.5 + 0.5, 0.0, 1.0);
    let dry_t = max(smoothstep(0.52, 1.0, along01), smoothstep(0.60, 0.96, abs(vb)));
    let scumble = smoothstep(dry_t * 0.72 - 0.12, dry_t * 0.72 + 0.12, stamp.b * 0.55 + linen_h * 0.60);
    let grain_amt = clamp(0.35 + 0.55 * paint_u.brush_b.w * in.zone_mods.y, 0.0, 1.0);
    let dry_mask = mix(1.0, scumble, grain_amt);

    let load_mod = mix(0.84, 1.0, stamp.a);
    let cov = clamp(stamp.r * dry_mask * load_mod * sil_mask, 0.0, 1.0);
    let alpha = clamp(cov * in.stroke_rgb_op.a, 0.0, 1.0);
    if (alpha < 0.02) {
        discard;
    }

    // Chisel-edge warm/cool micro-contrast via Kubelka-Munk Mixbox
    let edge_t = clamp((vb * 0.5 + 0.5) * 0.30 + (stamp.g - 0.25) * 0.35, 0.0, 0.48);
    var out_rgb = mixbox_lerp_hdr(in.stroke_rgb_op.rgb, in.pigment_start, edge_t);
    let bristle_mod = 1.0 + (stamp.g - 0.26) * 0.15 * min(paint_u.brush_b.w * in.zone_mods.y, 1.3);
    out_rgb = max(out_rgb * bristle_mod, vec3<f32>(0.0));

    // Low flat satin-matte oil relief in [0.08, 0.36]
    let stroke_height = clamp(
        mix(0.08, 0.36, clamp(stamp.g * 1.65 * in.brush_params.w, 0.0, 1.0)),
        0.08,
        0.36
    );

    var out: FsOut;
    out.paint_color = vec4<f32>(out_rgb, alpha);
    out.paint_height = vec4<f32>(stroke_height, cov, 0.0, alpha);
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════════
// 2. THICK IMPASTO (Heavy-Body / Van Gogh / Palette Knife)
//    - Brush Atlas Layers 8..15 (0..4 Hog-Bristle, 5..7 Palette-Knife) + Paper Layer 1 (Coarse Linen)
//    - 3-point wet-on-wet pigment streaking via Mixbox + dry-scrape voids
//    - Premultiplied height-stacking / knife-scraping RT1 (`One / OneMinusSrcAlpha / Add`)
// ═══════════════════════════════════════════════════════════════════════════════
@fragment
fn fs_impasto(in: VsOut) -> FsOut {
    let u = in.local_uv.x;
    let vb = in.local_uv.y - in.brush_params.x * (u * u - 0.35);
    if (abs(u) > 1.04 || abs(vb) > 1.04) {
        discard;
    }

    let sil_mask = eval_surface_guard(in, paint_u.medium_params.y, false);
    if (sil_mask <= 0.005) {
        discard;
    }

    let layer_id = u32(in.center_depth_layer.w + 0.5);
    let brush_lod = select(0.0, select(0.4, 1.0, layer_id >= 2u), layer_id >= 1u);
    let stamp_uv = clamp(vec2<f32>(u * 0.5 + 0.5, vb * 0.5 + 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let variant = in.stroke_variant & 7u;
    let is_knife = variant >= 5u;
    let stamp = textureSampleLevel(brush_atlas, brush_clamp_sampler, stamp_uv, i32(8u + variant), brush_lod);

    let paper_uv = in.clip_pos.xy * paint_u.impasto_a.w / 256.0;
    let paper = textureSampleLevel(paper_atlas, paper_repeat_sampler, paper_uv, 1, 0.0);
    let linen_h = paper.r;

    // Dry-scrape voids exposing coarse raw linen canvas near tail & knife blade edges
    let scrape_gate = smoothstep(0.18, 0.70, stamp.a + linen_h * 0.40 - (1.0 - stamp.r) * 0.24);
    let raw_cov = stamp.r * mix(1.0, scrape_gate, select(0.42, 0.78, is_knife)) * sil_mask;
    // Crisp viscous paste edge (hard sculptural boundary, not fuzzy airbrush)
    let cov = clamp(smoothstep(0.10, 0.42, raw_cov), 0.0, 1.0);
    if (cov < 0.025) {
        discard;
    }

    // Wet-on-wet multi-tone pigment pickup: blend c_start -> c_mid along u, streak c_side into bristle lanes
    let along01 = clamp(u * 0.5 + 0.5, 0.0, 1.0);
    var pig = mixbox_lerp_hdr(in.pigment_start, in.stroke_rgb_op.rgb, smoothstep(0.08, 0.85, along01));

    let bristle_lanes = max(paint_u.brush_b.z * in.zone_mods.x * 0.34, 3.0);
    let lane = smoothstep(0.32, 0.72, fract(vb * bristle_lanes + in.brush_params.z * 0.37));
    let side_w = select(
        lane * (0.26 + 0.44 * stamp.g),
        smoothstep(-0.18, 0.72, vb) * 0.46,
        is_knife
    );
    pig = mixbox_lerp_hdr(pig, in.pigment_side, side_w);
    pig = max(pig * (1.0 + (stamp.g - 0.5) * 0.11), vec3<f32>(0.0));

    let color_alpha = clamp(cov * max(in.stroke_rgb_op.a, 0.92), 0.0, 1.0);

    // Premultiplied height-stacking + knife-scraping RT1 encoding:
    //   dst.r' = h_deposit + dst.r * (1 - flatten) -> Hog stacks up to ~2.2; Knife shears flat!
    //   dst.gb' = (varnish_gloss, ridge_crest) * flatten + dst.gb * (1 - flatten) -> exact convex blend!
    let ridge_crest = clamp(
        stamp.b * smoothstep(0.40, 0.90, stamp.g) + select(0.0, smoothstep(0.75, 0.98, stamp.g) * 0.50, is_knife),
        0.0,
        1.0
    );
    let varnish_gloss = clamp(
        select(mix(0.18, 0.88, stamp.b), mix(0.55, 0.98, stamp.b), is_knife),
        0.0,
        1.0
    );
    let stroke_height = clamp(
        stamp.g * in.brush_params.w * select(1.18, 1.05, is_knife),
        0.05,
        1.95
    );
    let flatten = select(0.42, 0.88, is_knife) * cov;
    let h_deposit = stroke_height * cov;

    var out: FsOut;
    out.paint_color = vec4<f32>(pig, color_alpha);
    out.paint_height = vec4<f32>(h_deposit, varnish_gloss * flatten, ridge_crest * flatten, flatten);
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════════
// 3. WATERCOLOR (Physical Cold-Press Cotton-Rag Wash)
//    - Brush Atlas Layers 16..23 + Paper Atlas Layer 2 (Cold-Press Rag)
//    - Capillary overhang, wet granulation vs L2 dry-brush hilltop skip
//    - Identity-safe multiplicative Beer-Lambert glaze (`Zero / Src / Add`) + `Max` RT1 state
// ═══════════════════════════════════════════════════════════════════════════════
@fragment
fn fs_watercolor(in: VsOut) -> FsOut {
    let u = in.local_uv.x;
    let vb = in.local_uv.y - in.brush_params.x * (u * u - 0.35);
    if (abs(u) > 1.04 || abs(vb) > 1.04) {
        discard;
    }

    let paper_uv = in.clip_pos.xy * paint_u.impasto_a.w / 256.0;
    let paper = textureSampleLevel(paper_atlas, paper_repeat_sampler, paper_uv, 2, 0.0);
    let paper_h = paper.r;
    let paper_pit = paper.g;
    let paper_n = paper.ba * 2.0 - vec2<f32>(1.0);

    // Relaxed capillary overhang with turbulent cotton-fiber feathering
    let overhang = max(paint_u.medium_params.y, 4.5);
    var sil_mask = eval_surface_guard(in, overhang, true);
    if (sil_mask <= 0.005) {
        discard;
    }

    let layer_id = u32(in.center_depth_layer.w + 0.5);
    let is_dry_l2 = layer_id >= 2u;
    let brush_lod = select(0.0, select(0.4, 1.0, is_dry_l2), layer_id >= 1u);
    let raw_stamp_uv = vec2<f32>(u * 0.5 + 0.5, vb * 0.5 + 0.5);
    let cap_uv = clamp(raw_stamp_uv + paper_n * select(0.032, 0.015, is_dry_l2), vec2<f32>(0.0), vec2<f32>(1.0));
    let variant = i32(16u + (in.stroke_variant & 7u));
    let stamp = textureSampleLevel(brush_atlas, brush_clamp_sampler, cap_uv, variant, brush_lod);

    // Feather overhang boundary turbulently along capillary wash lobes
    let overhang_feather = clamp(0.35 + 0.85 * stamp.r * (0.45 + 0.70 * paper_h), 0.0, 1.0);
    sil_mask = mix(sil_mask * overhang_feather, sil_mask, smoothstep(0.78, 0.99, sil_mask));

    var cov = clamp(stamp.r * sil_mask, 0.0, 1.0);
    if (is_dry_l2) {
        // L2 dry-brush calligraphic skip: catches raised cold-press paper hilltops, skips valleys
        let dry_thresh = clamp(0.58 - stamp.a * 0.34, 0.18, 0.78);
        cov = cov * smoothstep(dry_thresh - 0.14, dry_thresh + 0.14, paper_h);
    } else {
        // L0/L1 wet wash: smooth organic cotton-fiber edge bite
        cov = cov * mix(0.84 + 0.24 * paper_h, 1.0, smoothstep(0.15, 0.65, stamp.r));
    }
    if (cov < 0.015) {
        discard;
    }

    let wc_edge_dark = paint_u.medium_params.z;
    let wc_gran = paint_u.medium_params.w;
    let pigment_w = clamp(in.brush_params.w, 0.15, 1.0);

    // Gentle wet granulation duality: smooth luminous pools with subtle valley settling & hilltop lift
    let gran_mult = select(
        clamp(1.0 + paper_pit * wc_gran * pigment_w * 0.32 - smoothstep(0.68, 0.96, paper_h) * wc_gran * 0.18, 0.70, 1.45),
        1.0 + paper_pit * wc_gran * 0.12,
        is_dry_l2
    );

    let tau_layer = select(select(0.32, 0.28, layer_id == 1u), 0.38, is_dry_l2);
    let coffee_ring = clamp(stamp.b * wc_edge_dark, 0.0, 1.5);
    let tau_local = tau_layer * (0.55 * stamp.g + coffee_ring * 1.45) * gran_mult * clamp(in.stroke_rgb_op.a * 1.25, 0.25, 1.25);

    let opt_density = max(in.stroke_rgb_op.rgb, vec3<f32>(0.0));
    let rim_density = opt_density * mix(vec3<f32>(1.0), vec3<f32>(1.04, 1.02, 0.96), clamp(stamp.b, 0.0, 1.0));
    let t_glaze = exp(-rim_density * tau_local);

    // Identity-safe multiplicative glaze: src_rgb -> (1, 1, 1) as cov -> 0 (zero seams!)
    let src_t = mix(vec3<f32>(1.0), t_glaze, cov);
    let wetness = select(cov * clamp(stamp.g, 0.2, 1.0), cov * 0.25, is_dry_l2);
    let gran_w = clamp(paper_pit * wc_gran * cov, 0.0, 1.0);

    var out: FsOut;
    out.paint_color = vec4<f32>(src_t, cov * in.stroke_rgb_op.a);
    // RT1 blended with One/One/Max: .a = 0.0 preserves bg emissive_bypass!
    out.paint_height = vec4<f32>(wetness, clamp(coffee_ring * cov, 0.0, 1.0), gran_w, 0.0);
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════════
// 4. ANIME CEL / HAND-PAINTED NPR (Ghibli / Shinkai / Guilty Gear)
//    - Brush Atlas Layers 24..31 (0..3 Gouache, 4..5 Ghibli Leaf, 6..7 G-Pen Flick) + Paper Layer 3 (Bristol)
//    - Crisp hard-edge coverage, flat matte paint_height = (0.0, shadow_w, term_w, alpha)
// ═══════════════════════════════════════════════════════════════════════════════
@fragment
fn fs_anime_cel(in: VsOut) -> FsOut {
    let u = in.local_uv.x;
    let vb = in.local_uv.y - in.brush_params.x * (u * u - 0.35);
    if (abs(u) > 1.04 || abs(vb) > 1.04) {
        discard;
    }

    let sil_mask = eval_surface_guard(in, min(paint_u.medium_params.y, 1.5), false);
    if (sil_mask <= 0.01) {
        discard;
    }

    let layer_id = u32(in.center_depth_layer.w + 0.5);
    let brush_lod = select(0.0, select(0.4, 1.0, layer_id >= 2u), layer_id >= 1u);
    let stamp_uv = clamp(vec2<f32>(u * 0.5 + 0.5, vb * 0.5 + 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let variant = in.stroke_variant & 7u;
    let is_leaf = variant == 4u || variant == 5u;
    let is_flick = variant >= 6u;
    let stamp = textureSampleLevel(brush_atlas, brush_clamp_sampler, stamp_uv, i32(24u + variant), brush_lod);

    let paper_uv = in.clip_pos.xy * paint_u.impasto_a.w / 256.0;
    let paper = textureSampleLevel(paper_atlas, paper_repeat_sampler, paper_uv, 3, 0.0);

    // Crisp hard-edge gouache / leaf-cluster / G-Pen flick coverage
    let edge_soft = clamp(paint_u.brush_b.y * 0.25, 0.02, 0.12);
    let base_alpha = smoothstep(0.32 - edge_soft, 0.32 + edge_soft, stamp.r);
    let tooth_mod = mix(
        1.0,
        smoothstep(0.18, 0.68, stamp.b * 0.65 + paper.r * 0.55),
        select(0.28, 0.12, is_leaf)
    );
    let tail_mod = select(1.0, clamp(stamp.a * 1.15 + 0.15, 0.0, 1.0), is_flick);
    let cov = clamp(base_alpha * tooth_mod * tail_mod * sil_mask, 0.0, 1.0);
    let alpha = clamp(cov * in.stroke_rgb_op.a, 0.0, 1.0);
    if (alpha < 0.03) {
        discard;
    }

    let shadow_w = clamp(in.brush_params.w, 0.0, 1.0);
    let term_w = clamp(in.pigment_start.x, 0.0, 1.0);
    let gouache_body = 1.0 + (stamp.g - 0.5) * 0.035 + (paper.r - 0.5) * 0.025;
    let out_rgb = max(in.stroke_rgb_op.rgb * gouache_body, vec3<f32>(0.0));

    var out: FsOut;
    out.paint_color = vec4<f32>(out_rgb, alpha);
    out.paint_height = vec4<f32>(0.0, shadow_w, term_w, alpha);
    return out;
}
