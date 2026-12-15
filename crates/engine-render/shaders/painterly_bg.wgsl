// Prepended with `common/pbr_brdf.wgsl` (provides `PI`, `decode_octahedral_normal`, `SHADING_UNLIT`, `SHADING_TWOSIDED_FOLIAGE`).
// Painterly Pass 2: 4 Specialized Medium Underpainting Entry Points -> (`paint_color`, `paint_height`).
//   - `fs_oil`       (medium=0): 8-Sector Polynomial-Weighted Anisotropic Kuwahara + Fortiche warm terminator & cool shadow planes + Fine Linen weave.
//   - `fs_impasto`   (medium=1): Recessed coarse 5-tap raw-linen umber imprimatura (NO Kuwahara!) + Coarse Heavy Linen weave.
//   - `fs_watercolor`(medium=2): Capillary-warped 12-tap diffusion outputting Beer-Lambert spectral transmittance `T_rgb in (0, 1]` + Highlight Paper Reserve + Cold-Press Rag granulation.
//   - `fs_anime_cel` (medium=3): Clean 5-tap unlit albedo x 3x3 decoupled irradiance `L_cel` (NO Kuwahara!) + fwidth-AA 2..5-step cel bands + warm SSS terminator glow.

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
    history_a: vec4<f32>,
    relief_point: vec4<f32>,
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
    medium_params: vec4<f32>, // x=medium(0=Oil,1=Impasto,2=Watercolor,3=AnimeCel), y=edge_overhang_px, z=wc_edge_darkening, w=wc_granulation
    anime_a: vec4<f32>,       // x=cel_steps, y=cel_softness, z=rim_strength, w=shadow_hatch
    anime_b: vec4<f32>,       // xyz=shadow_tint_linear, w=0
    seed_tiles: vec4<u32>,    // [tile_l0, tile_l1, tile_l2, 0]
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(2) var<storage, read> exposure_state: array<vec4<f32>>;
@group(0) @binding(3) var scene_hdr: texture_2d<f32>;
@group(0) @binding(4) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(5) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(6) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(7) var gbuf_instance: texture_2d<u32>;
@group(0) @binding(8) var paint_tensor: texture_2d<f32>;
@group(0) @binding(9) var paper_atlas: texture_2d_array<f32>;
@group(0) @binding(10) var<uniform> style: StyleUniform;
@group(0) @binding(11) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(12) var direct_hdr: texture_2d<f32>;
@group(0) @binding(13) var ao_bent: texture_2d<f32>;
@group(0) @binding(14) var paper_repeat_sampler: sampler;
@group(0) @binding(15) var linear_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FsOut {
    @location(0) paint_color: vec4<f32>,
    @location(1) paint_height: vec4<f32>,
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

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash12(i + vec2<f32>(0.0, 0.0)), hash12(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash12(i + vec2<f32>(0.0, 1.0)), hash12(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}

fn sample_paper_layer(px_f: vec2<f32>, layer: i32) -> vec4<f32> {
    return textureSampleLevel(
        paper_atlas,
        paper_repeat_sampler,
        px_f * paint_u.impasto_a.w / 256.0,
        layer,
        0.0
    );
}

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn get_sun_dir() -> vec3<f32> {
    let len_sq = dot(style.sun_relight.xyz, style.sun_relight.xyz);
    return select(
        vec3<f32>(0.0, 1.0, 0.0),
        style.sun_relight.xyz * inverseSqrt(max(len_sq, 1e-6)),
        len_sq > 1e-6
    );
}

fn is_outside_deckled_frame(px_f: vec2<f32>, dims_f: vec2<f32>) -> bool {
    let flags = u32(paint_u.ink_b.z + 0.5);
    if ((flags & 4u) == 0u) {
        return false;
    }
    let margin = min(paint_u.impasto_b.w, min(dims_f.x, dims_f.y) * 0.35);
    let deckle = (value_noise(px_f * 0.055) - 0.5) * 14.0
        + (value_noise(px_f * 0.16) - 0.5) * 6.0;
    let edge_dist = min(
        min(px_f.x - margin, (dims_f.x - margin) - px_f.x),
        min(px_f.y - margin, (dims_f.y - margin) - px_f.y)
    ) + deckle;
    return edge_dist < 0.0;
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

fn same_surface_weight(
    c_fg: bool,
    c_depth: f32,
    c_norm: vec3<f32>,
    c_inst: u32,
    s_px: vec2<i32>,
) -> f32 {
    let s_fg = textureLoad(gbuf_albedo, s_px, 0).a >= 0.08;
    if (s_fg != c_fg) {
        return 0.0;
    }
    if (!c_fg) {
        return 1.0;
    }
    let s_depth = textureLoad(gbuf_depth, s_px, 0).r;
    let rel_d = abs(c_depth - s_depth) / max(min(c_depth, s_depth), 0.20);
    if (rel_d > 0.14) {
        return 0.0;
    }
    let s_inst = textureLoad(gbuf_instance, s_px, 0).r;
    let inst_w = select(0.20, 1.0, s_inst == c_inst);
    let s_norm = decode_octahedral_normal(textureLoad(gbuf_normal, s_px, 0).xy);
    let ndot = max(dot(c_norm, s_norm), 0.0);
    let norm_w = smoothstep(0.45, 0.88, ndot);
    let depth_w = exp(-rel_d * 18.0);
    return inst_w * norm_w * depth_w;
}

// Relaxed capillary bleed guard for Watercolor wet-on-wet underwash (Luft & Deussen 2006)
fn same_surface_weight_wc(
    c_fg: bool,
    c_depth: f32,
    c_norm: vec3<f32>,
    c_inst: u32,
    s_px: vec2<i32>,
) -> f32 {
    let s_fg = textureLoad(gbuf_albedo, s_px, 0).a >= 0.08;
    if (s_fg != c_fg) {
        return 0.0;
    }
    if (!c_fg) {
        return 1.0;
    }
    let s_depth = textureLoad(gbuf_depth, s_px, 0).r;
    let rel_d = abs(c_depth - s_depth) / max(min(c_depth, s_depth), 0.20);
    if (rel_d > 0.28) {
        return 0.0;
    }
    let s_inst = textureLoad(gbuf_instance, s_px, 0).r;
    let inst_w = select(0.45, 1.0, s_inst == c_inst);
    let s_norm = decode_octahedral_normal(textureLoad(gbuf_normal, s_px, 0).xy);
    let ndot = max(dot(c_norm, s_norm), 0.0);
    let norm_w = smoothstep(0.22, 0.78, ndot);
    let depth_w = exp(-rel_d * 9.0);
    return inst_w * norm_w * depth_w;
}

// ═══════════════════════════════════════════════════════════════════════════════
// 1. OIL PAINTING (Sculpted / Fortiche):
//    8-Sector Polynomial-Weighted Anisotropic Kuwahara + Perceptual Plane Snapping
//    + Warm Amber Terminator Chroma Bounce + Cool Shadow Lift + Fine Linen Weave
// ═══════════════════════════════════════════════════════════════════════════════
@fragment
fn fs_oil(in: VsOut) -> FsOut {
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let dims_f = vec2<f32>(dims);
    let px_f = in.uv * dims_f;
    if (is_outside_deckled_frame(px_f, dims_f)) {
        var out_bare: FsOut;
        out_bare.paint_color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out_bare.paint_height = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out_bare;
    }

    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));
    let exp_mult = max(exposure_state[0].x, 1e-4);
    let paper_s = sample_paper_layer(px_f, 0); // Layer 0: Fine Primed Linen Weave

    let center_hdr = max(textureLoad(scene_hdr, ipx, 0).rgb * exp_mult, vec3<f32>(0.0));
    let c_fg = textureLoad(gbuf_albedo, ipx, 0).a >= 0.08;
    let c_depth = textureLoad(gbuf_depth, ipx, 0).r;
    let c_norm = select(
        vec3<f32>(0.0, 1.0, 0.0),
        decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy),
        c_fg
    );
    let c_inst = textureLoad(gbuf_instance, ipx, 0).r;
    let tensor = textureLoad(paint_tensor, ipx, 0);

    let t_conf = clamp(length(tensor.xy), 0.0, 1.0);
    let t_angle = select(0.0, 0.5 * atan2(tensor.y, tensor.x), t_conf > 1e-5);
    let flow_angle = (value_noise(px_f * 0.004) - 0.5) * 0.9 + 0.25;
    let angle = mix(flow_angle, t_angle, clamp(t_conf * 1.4, 0.0, 1.0));
    let u_dir = vec2<f32>(cos(angle), sin(angle));
    let v_dir = vec2<f32>(-u_dir.y, u_dir.x);

    let detail = tensor.z;
    let adaptive = tensor.w;

    // Kyprianidis (2010) 8-Sector Polynomial-Weighted Anisotropic Kuwahara (32 stratified elliptical taps, pure registers)
    let r = clamp(5.4 * paint_u.brush_a.x * adaptive * (1.0 - detail * 0.45), 2.4, 9.5);
    let aniso = t_conf * 0.85;
    let axis_a = r * (1.0 + aniso);
    let axis_b = max(r / (1.0 + aniso), 1.2);

    // Polynomial wedge support: zero-crossing theta0 = 0.58 rad
    let zeta = 2.0 / max(r, 2.4);
    let cos_t0 = 0.8364628;
    let sin2_t0 = 0.3003300;
    let eta = (zeta + cos_t0) / sin2_t0;
    let center_pw = max(zeta, 0.15) * max(zeta, 0.15) * 0.45;
    let c_log = log2(vec3<f32>(1.0) + center_hdr * 2.0);

    var out_col = vec3<f32>(0.0);
    var tot_w = 0.0;

    for (var s = 0; s < 8; s = s + 1) {
        let ang = f32(s) * (PI * 0.25);
        let ca = cos(ang);
        let sa = sin(ang);

        var s_mean = center_hdr * center_pw;
        var s_m1 = c_log * center_pw;
        var s_m2 = (c_log * c_log) * center_pw;
        var s_w = center_pw;

        for (var t = 0; t < 4; t = t + 1) {
            var lx = 0.36;
            var ly = 0.0;
            if (t == 1) {
                lx = 0.68;
                ly = 0.22;
            } else if (t == 2) {
                lx = 0.68;
                ly = -0.22;
            } else if (t == 3) {
                lx = 0.94;
                ly = 0.0;
            }
            let poly = max(0.0, (lx + zeta) - eta * ly * ly);
            let pw = poly * poly;
            // Rotate sector-local unit-disk tap into ellipse space
            let vx = lx * ca - ly * sa;
            let vy = lx * sa + ly * ca;
            let off = u_dir * (vx * axis_a) + v_dir * (vy * axis_b);
            let spx = clamp(vec2<i32>(floor(px_f + off)), vec2<i32>(0), dims - vec2<i32>(1));
            let sw = same_surface_weight(c_fg, c_depth, c_norm, c_inst, spx);
            let w = pw * sw;
            if (w > 1e-4) {
                let sc = max(textureLoad(scene_hdr, spx, 0).rgb * exp_mult, vec3<f32>(0.0));
                let sc_log = log2(vec3<f32>(1.0) + sc * 2.0);
                s_mean = s_mean + sc * w;
                s_m1 = s_m1 + sc_log * w;
                s_m2 = s_m2 + (sc_log * sc_log) * w;
                s_w = s_w + w;
            }
        }

        let inv_sw = 1.0 / max(s_w, 1e-4);
        let mu = s_mean * inv_sw;
        let mu_log = s_m1 * inv_sw;
        let var_log = max(s_m2 * inv_sw - mu_log * mu_log, vec3<f32>(0.0));
        let sigma2 = var_log.r + var_log.g + var_log.b;
        // Perceptual plane snapping: q = 12 -> (1 + sigma2 * 14)^(-6)
        let b1 = 1.0 / (1.0 + sigma2 * 14.0);
        let b2 = b1 * b1;
        let wk = (b2 * b2 * b2) * (s_w / (s_w + 0.35));
        out_col = out_col + mu * wk;
        tot_w = tot_w + wk;
    }

    var final_col = out_col / max(tot_w, 1e-4);

    // Keep bright emissive spikes (lamps/neon) crisp
    let c_lum = luma_rec709(center_hdr);
    let emissive_keep = smoothstep(2.2, 6.0, c_lum);
    final_col = mix(final_col, center_hdr, emissive_keep * 0.82);

    // Soft 5-plane value grouping (gentle cosine-bent ramp, NOT hard anime cel steps)
    let lum0 = luma_rec709(final_col);
    let l_norm = lum0 / (lum0 + 0.65);
    let plane_phase = l_norm * 5.0;
    let plane_bent = (plane_phase - 0.14 * sin(plane_phase * 2.0 * PI)) / 5.0;
    let target_lum = (clamp(plane_bent, 0.01, 0.98) * 0.65) / max(1.0 - clamp(plane_bent, 0.01, 0.98), 0.04);
    let plane_scale = clamp(mix(lum0, target_lum, 0.42 * (1.0 - emissive_keep)) / max(lum0, 1e-4), 0.65, 1.40);
    final_col = max(final_col * plane_scale, vec3<f32>(0.0));

    // Fortiche Value & Terminator Temperature Grading
    let shadow_vis = clamp(textureSampleLevel(direct_hdr, linear_sampler, in.uv, 0.0).a, 0.0, 1.0);
    let ao_cavity = clamp(textureSampleLevel(ao_bent, linear_sampler, in.uv, 0.0).w, 0.0, 1.0);
    let sun_dir = get_sun_dir();
    let sun_active = smoothstep(0.02, 0.20, style.sun_color.w);
    let lit = clamp(dot(c_norm, sun_dir), -1.0, 1.0) * shadow_vis;

    let lum = luma_rec709(final_col);
    final_col = max(mix(vec3<f32>(lum), final_col, mix(1.0, paint_u.brush_c.w, 0.65)), vec3<f32>(0.0));

    let term_d = (lit - 0.08) / 0.14;
    let term_band = select(0.0, exp(-(term_d * term_d)) * sun_active, c_fg);
    let shadow_lit = 1.0 - smoothstep(-0.08, 0.36, lit);
    let shadow_lum = 1.0 - smoothstep(0.05, 0.42, lum);
    let shadow_w = select(shadow_lum * 0.45, mix(shadow_lum, shadow_lit, sun_active * 0.65), c_fg);

    // Warm amber/ochre terminator chroma bounce + cool cerulean/indigo shadow lift
    let warm_term = mix(vec3<f32>(1.0), vec3<f32>(1.12, 0.98, 0.84), term_band * 0.72 * (1.0 - emissive_keep));
    let cool_shadow = mix(vec3<f32>(1.0), vec3<f32>(0.84, 0.91, 1.12), shadow_w * 0.52 * (1.0 - emissive_keep));
    let cavity_dark = select(1.0, mix(0.84, 1.0, ao_cavity), c_fg);
    var graded = max(final_col * warm_term * cool_shadow * cavity_dark, vec3<f32>(0.0));

    if (paint_u.history_a.z > 0.001) {
        let pigment_target = mix(
            vec3<f32>(0.06, 0.13, 0.52),
            vec3<f32>(0.96, 0.80, 0.26),
            clamp(lum * 0.70 + 0.15, 0.0, 1.0)
        );
        let km_col = mixbox_lerp_hdr(graded, pigment_target, 0.18);
        graded = max(mix(graded, km_col, paint_u.history_a.z * (1.0 - emissive_keep)), vec3<f32>(0.0));
    }

    // Subtle Fine Linen Weave modulation (`paper_atlas` layer 0)
    graded = max(graded * (1.0 + (paper_s.r - 0.5) * paint_u.impasto_a.z * 0.08), vec3<f32>(0.0));

    var out: FsOut;
    out.paint_color = vec4<f32>(graded, 1.0);
    // Flat primed fine linen height (0.05) — NO bumpy plastic frosting!
    out.paint_height = vec4<f32>(0.05, 0.15, 0.0, 1.0);
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════════
// 2. THICK IMPASTO (Heavy-Body / Palette Knife):
//    NO Kuwahara! Coarse 5-tap surface-guarded block-in darkened (0.84x) warm-umber
//    raw-linen imprimatura modulated strongly by Coarse Heavy Linen (`layer 1`),
//    recessed base height `vec4(0.02, 0.05, 0.0, 1.0)`.
// ═══════════════════════════════════════════════════════════════════════════════
@fragment
fn fs_impasto(in: VsOut) -> FsOut {
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let dims_f = vec2<f32>(dims);
    let px_f = in.uv * dims_f;
    if (is_outside_deckled_frame(px_f, dims_f)) {
        var out_bare: FsOut;
        out_bare.paint_color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out_bare.paint_height = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out_bare;
    }

    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));
    let exp_mult = max(exposure_state[0].x, 1e-4);
    let paper_s = sample_paper_layer(px_f, 1); // Layer 1: Coarse Heavy Raw Linen

    let center_hdr = max(textureLoad(scene_hdr, ipx, 0).rgb * exp_mult, vec3<f32>(0.0));
    let c_fg = textureLoad(gbuf_albedo, ipx, 0).a >= 0.08;
    let c_depth = textureLoad(gbuf_depth, ipx, 0).r;
    let c_norm = select(
        vec3<f32>(0.0, 1.0, 0.0),
        decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy),
        c_fg
    );
    let c_inst = textureLoad(gbuf_instance, ipx, 0).r;
    let tensor = textureLoad(paint_tensor, ipx, 0);

    let t_conf = clamp(length(tensor.xy), 0.0, 1.0);
    let t_angle = select(0.0, 0.5 * atan2(tensor.y, tensor.x), t_conf > 1e-5);
    let flow_angle = (value_noise(px_f * 0.004) - 0.5) * 0.9 + 0.25;
    let angle = mix(flow_angle, t_angle, clamp(t_conf * 1.4, 0.0, 1.0));
    let u_dir = vec2<f32>(cos(angle), sin(angle));
    let v_dir = vec2<f32>(-u_dir.y, u_dir.x);

    // Coarse 5-tap surface-guarded block-in (NO Kuwahara smoothing)
    let r_block = clamp(2.8 * paint_u.brush_a.x * tensor.w, 1.5, 4.5);
    var acc_col = center_hdr * 1.4;
    var acc_w = 1.4;

    for (var k = 0; k < 4; k = k + 1) {
        var off = vec2<f32>(0.0);
        if (k == 0) {
            off = u_dir * r_block;
        } else if (k == 1) {
            off = -u_dir * r_block;
        } else if (k == 2) {
            off = v_dir * (r_block * 0.8);
        } else {
            off = -v_dir * (r_block * 0.8);
        }
        let spx = clamp(vec2<i32>(floor(px_f + off)), vec2<i32>(0), dims - vec2<i32>(1));
        let sw = same_surface_weight(c_fg, c_depth, c_norm, c_inst, spx);
        if (sw > 0.02) {
            let sc = max(textureLoad(scene_hdr, spx, 0).rgb * exp_mult, vec3<f32>(0.0));
            acc_col = acc_col + sc * sw;
            acc_w = acc_w + sw;
        }
    }

    var base_col = acc_col / max(acc_w, 1e-4);
    let c_lum = luma_rec709(center_hdr);
    let emissive_keep = smoothstep(2.2, 6.0, c_lum);
    base_col = mix(base_col, center_hdr, emissive_keep * 0.80);

    // Darkened (0.84x) warm-umber raw-linen imprimatura on foreground; gentle atmospheric primed canvas on sky (!c_fg)
    let ao_cavity = clamp(textureSampleLevel(ao_bent, linear_sampler, in.uv, 0.0).w, 0.0, 1.0);
    let cavity_mult = select(1.0, mix(0.86, 1.0, ao_cavity), c_fg);
    let umber_tint = mix(vec3<f32>(1.05, 0.96, 0.84), vec3<f32>(1.0), emissive_keep);
    let imprimatura_scale = mix(select(0.93, 0.84, c_fg), 1.0, emissive_keep);
    let linen_amp = select(0.35, 1.0, c_fg);
    let linen_tooth = 1.0
        + ((paper_s.r - 0.5) * (0.20 + paint_u.impasto_a.z * 0.36) - paper_s.g * 0.10) * linen_amp;
    let final_col = max(base_col * imprimatura_scale * umber_tint * cavity_mult * linen_tooth, vec3<f32>(0.0));

    var out: FsOut;
    out.paint_color = vec4<f32>(final_col, 1.0);
    // Recessed heavy-linen base height so Pass 3 hog-bristle / palette-knife paint stacks dramatically
    out.paint_height = vec4<f32>(0.02, 0.05, 0.0, 1.0);
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════════
// 3. WATERCOLOR (Physical Cold-Press Wash):
//    Outputs Beer-Lambert Spectral Transmittance `T_rgb in (0, 1]` to `paint_color`!
//    Capillary-warped 12-tap diffusion along `paper_atlas` layer 2 normal (`BA`),
//    relaxed shallow-boundary bleed, Highlight Paper Reserve (留白), deposits
//    `0.34 * opt_density` underwash, packs `(wetness, contour_pool, gran_w, emissive_bypass)`.
// ═══════════════════════════════════════════════════════════════════════════════
@fragment
fn fs_watercolor(in: VsOut) -> FsOut {
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let dims_f = vec2<f32>(dims);
    let px_f = in.uv * dims_f;
    if (is_outside_deckled_frame(px_f, dims_f)) {
        // Bare paper transmittance identity (1, 1, 1) with zero painted coverage!
        var out_bare: FsOut;
        out_bare.paint_color = vec4<f32>(1.0, 1.0, 1.0, 0.0);
        out_bare.paint_height = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out_bare;
    }

    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));
    let exp_mult = max(exposure_state[0].x, 1e-4);
    let paper_s = sample_paper_layer(px_f, 2); // Layer 2: 300gsm Cold-Press Cotton Rag
    let paper_norm = (paper_s.ba - vec2<f32>(0.5)) * 2.0;

    let center_hdr = max(textureLoad(scene_hdr, ipx, 0).rgb * exp_mult, vec3<f32>(0.0));
    let alb_a = textureLoad(gbuf_albedo, ipx, 0);
    let c_fg = alb_a.a >= 0.08;
    let c_raw_alb = select(vec3<f32>(0.85), clamp(alb_a.rgb / max(alb_a.a, 0.12), vec3<f32>(0.04), vec3<f32>(1.0)), c_fg);
    let c_depth = textureLoad(gbuf_depth, ipx, 0).r;
    let c_norm = select(
        vec3<f32>(0.0, 1.0, 0.0),
        decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy),
        c_fg
    );
    let c_inst = textureLoad(gbuf_instance, ipx, 0).r;
    let tensor = textureLoad(paint_tensor, ipx, 0);

    let t_conf = clamp(length(tensor.xy), 0.0, 1.0);
    let t_angle = select(0.0, 0.5 * atan2(tensor.y, tensor.x), t_conf > 1e-5);
    let flow_angle = (value_noise(px_f * 0.004) - 0.5) * 0.9 + 0.25;
    let angle = mix(flow_angle, t_angle, clamp(t_conf * 1.4, 0.0, 1.0));
    let u_dir = vec2<f32>(cos(angle), sin(angle));
    let v_dir = vec2<f32>(-u_dir.y, u_dir.x);

    let detail = tensor.z;
    let adaptive = tensor.w;
    let wc_edge_dark = paint_u.medium_params.z;
    let wc_gran = paint_u.medium_params.w;
    let wc_reserve = paint_u.ink_b.w;

    // Capillary valley flow warp along paper normal + low-freq cotton fiber fBm (gentler on sky)
    let fiber_wobble = vec2<f32>(
        value_noise(px_f * 0.032 + vec2<f32>(7.3, 19.1)) - 0.5,
        value_noise(px_f * 0.032 + vec2<f32>(41.2, 3.8)) - 0.5
    ) * 2.4;
    let capillary_warp = (paper_norm * 4.0 + fiber_wobble) * (1.0 - detail * 0.50) * select(0.40, 1.0, c_fg);

    let wash_r = clamp(5.2 * paint_u.brush_a.x * adaptive * (1.0 - detail * 0.35), 1.8, 8.8);
    var acc_hdr = center_hdr * 1.20;
    var acc_alb = c_raw_alb * 1.20;
    var acc_w = 1.20;
    var edge_hits = 0.0;
    let total_ring = 12.0;

    for (var k = 0; k < 12; k = k + 1) {
        let a = f32(k) * (6.2831853 / 12.0);
        let ring = select(0.55, 1.0, (k & 1) == 1);
        let off = (u_dir * cos(a) * wash_r + v_dir * sin(a) * (wash_r * 0.72)) * ring + capillary_warp;
        let spx = clamp(vec2<i32>(floor(px_f + off)), vec2<i32>(0), dims - vec2<i32>(1));
        let sw = same_surface_weight_wc(c_fg, c_depth, c_norm, c_inst, spx);
        if (sw > 0.06) {
            let sc = max(textureLoad(scene_hdr, spx, 0).rgb * exp_mult, vec3<f32>(0.0));
            let sc_soft = sc / (vec3<f32>(1.0) + max(sc - vec3<f32>(1.6), vec3<f32>(0.0)) * 0.35);
            let s_alb_a = textureLoad(gbuf_albedo, spx, 0);
            let s_alb = select(
                vec3<f32>(0.85),
                clamp(s_alb_a.rgb / max(s_alb_a.a, 0.12), vec3<f32>(0.04), vec3<f32>(1.0)),
                s_alb_a.a >= 0.08
            );
            acc_hdr = acc_hdr + sc_soft * sw;
            acc_alb = acc_alb + s_alb * sw;
            acc_w = acc_w + sw;
        } else {
            edge_hits = edge_hits + 1.0;
        }
    }

    let inv_w = 1.0 / max(acc_w, 1e-4);
    let wash_hdr = acc_hdr * inv_w;
    let wash_alb = acc_alb * inv_w;

    // Convert scene into high-key bright watercolor reflectance `r_wc in [0.04, 0.995]` + Highlight Paper Reserve (留白)
    var r_wc: vec3<f32>;
    var reserve = 0.0;
    if (c_fg) {
        let irr = luma_rec709(wash_hdr) / max(luma_rec709(wash_alb), 0.06);
        let key_lit = clamp(pow(max(irr / (irr + 0.42), 1e-6), 0.72), 0.16, 1.06);
        reserve = smoothstep(0.60, 0.96, key_lit * (0.50 + 0.50 * luma_rec709(wash_alb))) * wc_reserve;
        r_wc = clamp(wash_alb * mix(0.32, 1.08, key_lit), vec3<f32>(0.04), vec3<f32>(0.995));
        let r_l = luma_rec709(r_wc);
        r_wc = clamp(mix(vec3<f32>(r_l), r_wc, paint_u.brush_c.w * 1.18), vec3<f32>(0.04), vec3<f32>(0.995));
        r_wc = mix(r_wc, vec3<f32>(0.995), reserve);
    } else {
        // Sky / background: airy luminous high-key atmospheric sky wash with smooth paper reserve (no speckles)
        let sky_lum = luma_rec709(wash_hdr);
        let sky_tone = wash_hdr / (vec3<f32>(1.0) + wash_hdr * 0.55);
        reserve = smoothstep(0.48, 1.25, sky_lum) * wc_reserve;
        let s_l = luma_rec709(sky_tone);
        r_wc = clamp(mix(vec3<f32>(s_l), sky_tone, paint_u.brush_c.w * 1.15), vec3<f32>(0.10), vec3<f32>(0.995));
        r_wc = mix(r_wc, vec3<f32>(0.995), reserve * 0.92);
    }

    // Beer-Lambert optical density D = -ln(R_wc), deposit 0.34 * D as fluid luminous underwash
    // Tone down underwash granulation & zero it out on bright reserved paper / sky so light areas stay silky warm cotton rag
    let opt_density = -log(clamp(r_wc, vec3<f32>(0.04), vec3<f32>(0.995)));
    let r_lum = luma_rec709(r_wc);
    let fg_gran_scale = select(0.15, 1.0, c_fg);
    let pigment_weight = clamp(1.0 - smoothstep(0.22, 0.84, r_lum), 0.0, 1.0) * (1.0 - reserve * 0.85) * fg_gran_scale;
    let gran_w = clamp(paper_s.g * wc_gran * pigment_weight * 0.55, 0.0, 1.0);
    let gran_mult = 1.0
        + paper_s.g * wc_gran * pigment_weight * 0.16
        - smoothstep(0.70, 0.96, paper_s.r) * wc_gran * pigment_weight * 0.09;

    let t_base = clamp(exp(-0.34 * opt_density * gran_mult), vec3<f32>(0.02), vec3<f32>(1.0));

    let ao_cavity = clamp(textureSampleLevel(ao_bent, linear_sampler, in.uv, 0.0).w, 0.0, 1.0);
    let raw_pool = clamp(
        (edge_hits / total_ring) * 1.35 + detail * 0.30 + (1.0 - ao_cavity) * 0.25,
        0.0,
        1.0
    );
    let contour_pool = select(0.0, raw_pool, c_fg) * wc_edge_dark * (1.0 - reserve * 0.55);
    let wetness = clamp((1.0 - reserve) * 0.65, 0.0, 1.0);
    let emissive_bypass = smoothstep(2.4, 5.5, luma_rec709(center_hdr));

    var out: FsOut;
    out.paint_color = vec4<f32>(t_base, clamp(1.0 - reserve * 0.72, 0.15, 1.0));
    out.paint_height = vec4<f32>(wetness, clamp(contour_pool, 0.0, 1.0), gran_w, emissive_bypass);
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════════
// 4. ANIME CEL (Hand-Painted NPR — Ghibli / Shinkai / Guilty Gear):
//    NO Kuwahara! 5-tap surface-guarded clean unlit albedo x 3x3 decoupled irradiance
//    fused with geometric `ndotl * shadow_vis * ao` (`L_cel`); clean emissive/unlit/sky
//    bypass; `fwidth`-AA stepped cel bands (2..=5 steps via `anime_a.x`) + luminous
//    cool-indigo shadow shift + warm SSS terminator glow.
// ═══════════════════════════════════════════════════════════════════════════════
@fragment
fn fs_anime_cel(in: VsOut) -> FsOut {
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let dims_f = vec2<f32>(dims);
    let px_f = in.uv * dims_f;
    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));
    let exp_mult = max(exposure_state[0].x, 1e-4);

    let center_hdr = max(textureLoad(scene_hdr, ipx, 0).rgb * exp_mult, vec3<f32>(0.0));
    let alb_a = textureLoad(gbuf_albedo, ipx, 0);
    let c_fg = alb_a.a >= 0.08;
    let raw_alb_c = select(
        vec3<f32>(0.5),
        max(alb_a.rgb / max(alb_a.a, 0.12), vec3<f32>(0.05)),
        c_fg
    );
    let c_depth = textureLoad(gbuf_depth, ipx, 0).r;
    let c_norm = select(
        vec3<f32>(0.0, 1.0, 0.0),
        decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy),
        c_fg
    );
    let c_inst = textureLoad(gbuf_instance, ipx, 0).r;
    let pbr_u = textureLoad(gbuf_pbr, ipx, 0);
    let shading_model = pbr_u.a & 0xFu;

    // 1. Clean 5-tap surface-guarded unlit albedo (NO Kuwahara smear!)
    var alb_acc = raw_alb_c * 1.5;
    var alb_w = 1.5;
    if (c_fg) {
        for (var k = 0; k < 4; k = k + 1) {
            var doff = vec2<f32>(1.6, 0.0);
            if (k == 1) {
                doff = vec2<f32>(-1.6, 0.0);
            } else if (k == 2) {
                doff = vec2<f32>(0.0, 1.6);
            } else if (k == 3) {
                doff = vec2<f32>(0.0, -1.6);
            }
            let spx = clamp(vec2<i32>(floor(px_f + doff)), vec2<i32>(0), dims - vec2<i32>(1));
            let sw = same_surface_weight(c_fg, c_depth, c_norm, c_inst, spx);
            if (sw > 0.02) {
                let s_aa = textureLoad(gbuf_albedo, spx, 0);
                let s_alb = max(s_aa.rgb / max(s_aa.a, 0.12), vec3<f32>(0.05));
                alb_acc = alb_acc + s_alb * sw;
                alb_w = alb_w + sw;
            }
        }
    }
    let albedo_clean = alb_acc / max(alb_w, 1e-4);

    // 2. 3x3 surface-guarded decoupled irradiance (smooths GI/ReSTIR noise without bleeding albedo!)
    let demod_c = center_hdr / max(raw_alb_c, vec3<f32>(0.06));
    var irr_acc = demod_c * 1.5;
    var irr_w = 1.5;
    if (c_fg) {
        for (var oy = -1; oy <= 1; oy = oy + 1) {
            for (var ox = -1; ox <= 1; ox = ox + 1) {
                if (ox == 0 && oy == 0) {
                    continue;
                }
                let spx = clamp(ipx + vec2<i32>(ox * 2, oy * 2), vec2<i32>(0), dims - vec2<i32>(1));
                let sw = same_surface_weight(c_fg, c_depth, c_norm, c_inst, spx);
                if (sw > 0.02) {
                    let s_hdr = max(textureLoad(scene_hdr, spx, 0).rgb * exp_mult, vec3<f32>(0.0));
                    let s_aa = textureLoad(gbuf_albedo, spx, 0);
                    let s_alb = max(s_aa.rgb / max(s_aa.a, 0.12), vec3<f32>(0.06));
                    let s_irr = min(s_hdr / s_alb, vec3<f32>(12.0));
                    let kw = select(0.75, 1.0, ox == 0 || oy == 0);
                    irr_acc = irr_acc + s_irr * (sw * kw);
                    irr_w = irr_w + sw * kw;
                }
            }
        }
    }
    let irr_smooth = irr_acc / max(irr_w, 1e-4);
    let e_scene = luma_rec709(irr_smooth);
    let e_norm = e_scene / (e_scene + 0.65);

    let shadow_vis = clamp(textureSampleLevel(direct_hdr, linear_sampler, in.uv, 0.0).a, 0.0, 1.0);
    let ao_bent_w = clamp(textureSampleLevel(ao_bent, linear_sampler, in.uv, 0.0).w, 0.0, 1.0);
    let ao = min(f32(pbr_u.b) / 255.0, ao_bent_w);
    let sun_dir = get_sun_dir();
    let ndotl = dot(c_norm, sun_dir);
    let sun_active = smoothstep(0.02, 0.20, style.sun_color.w);
    let sun_guide = smoothstep(-0.18, 0.72, ndotl) * mix(0.26, 1.0, shadow_vis) * mix(0.68, 1.0, ao);

    let l_cel = clamp(mix(e_norm, sun_guide, 0.52 * sun_active), 0.0, 1.0);
    // Compute fwidth(l_cel) strictly in uniform control flow BEFORE any early returns!
    let fw_l = fwidth(l_cel);

    if (is_outside_deckled_frame(px_f, dims_f)) {
        var out_bare: FsOut;
        out_bare.paint_color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out_bare.paint_height = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out_bare;
    }

    let paper_s = sample_paper_layer(px_f, 3); // Layer 3: Smooth Anime Bristol Board
    let bristol_mod = 1.0 + (paper_s.r - 0.5) * paint_u.impasto_a.z * 0.04;

    // Clean Sky bypass (preserve Shinkai sky gradients smoothly without cel stair-stepping)
    if (!c_fg) {
        let sky_l = luma_rec709(center_hdr);
        let sky_col = max(mix(vec3<f32>(sky_l), center_hdr, mix(1.0, paint_u.brush_c.w, 0.45)), vec3<f32>(0.0)) * bristol_mod;
        var out_sky: FsOut;
        out_sky.paint_color = vec4<f32>(sky_col, 1.0);
        out_sky.paint_height = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out_sky;
    }

    // Clean Emissive / Unlit bypass
    let is_emissive = (shading_model == SHADING_UNLIT)
        || (luma_rec709(demod_c) > 3.6 && luma_rec709(center_hdr) > 1.8);
    if (is_emissive) {
        var out_em: FsOut;
        out_em.paint_color = vec4<f32>(center_hdr * bristol_mod, 1.0);
        out_em.paint_height = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out_em;
    }

    let tensor = textureLoad(paint_tensor, ipx, 0);
    let t_conf = clamp(length(tensor.xy), 0.0, 1.0);
    let t_angle = select(0.0, 0.5 * atan2(tensor.y, tensor.x), t_conf > 1e-5);
    let flow_angle = (value_noise(px_f * 0.004) - 0.5) * 0.9 + 0.25;
    let angle = mix(flow_angle, t_angle, clamp(t_conf * 1.4, 0.0, 1.0));
    let u_dir = vec2<f32>(cos(angle), sin(angle));
    let v_dir = vec2<f32>(-u_dir.y, u_dir.x);

    // Subtle ETF-aligned gouache grain along terminator boundary
    let term_grain = (value_noise(vec2<f32>(dot(px_f, u_dir) * 0.06, dot(px_f, v_dir) * 0.28)) - 0.5) * 0.042;
    let l_warped = clamp(l_cel + term_grain, 0.0, 1.0);
    let aa = clamp(max(fw_l * 1.25, paint_u.anime_a.y * 0.16), 0.008, 0.085);

    // Preserve colored local MegaLights gently without breaking cel cleanliness
    let irr_chroma = clamp(irr_smooth / max(e_scene, 1e-3), vec3<f32>(0.55), vec3<f32>(1.65));
    let lit_col = albedo_clean * mix(vec3<f32>(1.0), irr_chroma, 0.50) * vec3<f32>(1.04, 1.01, 0.96) * 0.94;
    let hi_col = lit_col * vec3<f32>(1.18, 1.15, 1.08);

    // Luminous cool-indigo shadow shift (boosts chroma, never muddy grey)
    let sh_tint_n = paint_u.anime_b.xyz / max(luma_rec709(paint_u.anime_b.xyz), 0.15);
    let core_sh = mix(
        albedo_clean * sh_tint_n,
        paint_u.anime_b.xyz * max(luma_rec709(albedo_clean), 0.16),
        0.28
    ) * 0.44;
    let deep_sh = core_sh * vec3<f32>(0.58, 0.62, 0.78);

    // Support 2..=5 clean stepped cel bands via `paint_u.anime_a.x`
    let n_steps = clamp(round(paint_u.anime_a.x), 2.0, 5.0);
    var anime_col: vec3<f32>;
    var clean_shadow_mask = 0.0;
    var term_center = 0.50;

    if (n_steps < 2.5) {
        // 2-step cel: core_sh -> lit_col
        let w_lit = smoothstep(0.50 - aa, 0.50 + aa, l_warped);
        anime_col = mix(core_sh, lit_col, w_lit);
        clean_shadow_mask = 1.0 - w_lit;
    } else if (n_steps < 3.5) {
        // 3-step cel (default): deep_sh -> core_sh -> lit_col
        let w_deep = 1.0 - smoothstep(0.21 - aa, 0.21 + aa, l_warped);
        let w_lit = smoothstep(0.50 - aa, 0.50 + aa, l_warped);
        anime_col = mix(mix(core_sh, deep_sh, w_deep), lit_col, w_lit);
        clean_shadow_mask = clamp((1.0 - w_lit) * 0.74 + w_deep * 0.26, 0.0, 1.0);
    } else if (n_steps < 4.5) {
        // 4-step cel: deep_sh -> core_sh -> lit_col -> hi_col
        let w_deep = 1.0 - smoothstep(0.21 - aa, 0.21 + aa, l_warped);
        let w_lit = smoothstep(0.50 - aa, 0.50 + aa, l_warped);
        let w_hi = smoothstep(0.78 - aa, 0.78 + aa, l_warped);
        anime_col = mix(mix(mix(core_sh, deep_sh, w_deep), lit_col, w_lit), hi_col, w_hi);
        clean_shadow_mask = clamp((1.0 - w_lit) * 0.74 + w_deep * 0.26, 0.0, 1.0);
    } else {
        // 5-step cel: deep_sh -> core_sh -> mid_sh -> lit_col -> hi_col
        term_center = 0.54;
        let mid_sh = mix(core_sh, lit_col, 0.45);
        let w_deep = 1.0 - smoothstep(0.18 - aa, 0.18 + aa, l_warped);
        let w_mid = smoothstep(0.36 - aa, 0.36 + aa, l_warped);
        let w_lit = smoothstep(0.54 - aa, 0.54 + aa, l_warped);
        let w_hi = smoothstep(0.80 - aa, 0.80 + aa, l_warped);
        anime_col = mix(mix(mix(mix(core_sh, deep_sh, w_deep), mid_sh, w_mid), lit_col, w_lit), hi_col, w_hi);
        clean_shadow_mask = clamp((1.0 - w_lit) * (1.0 - w_mid * 0.35) + w_deep * 0.25, 0.0, 1.0);
    }

    // Warm SSS / chromatic edge glow right along the cel shadow terminator
    let term_d = (l_warped - term_center) / 0.052;
    let term_sss = exp(-(term_d * term_d));
    anime_col = anime_col * mix(vec3<f32>(1.0), vec3<f32>(1.16, 1.02, 0.88), term_sss * 0.55);

    // Clean anime chroma boost + subtle smooth Bristol modulation
    let a_lum = luma_rec709(anime_col);
    anime_col = max(mix(vec3<f32>(a_lum), anime_col, mix(1.0, paint_u.brush_c.w, 0.72)), vec3<f32>(0.0)) * bristol_mod;

    var out: FsOut;
    out.paint_color = vec4<f32>(anime_col, 1.0);
    out.paint_height = vec4<f32>(0.0, clamp(clean_shadow_mask, 0.0, 1.0), clamp(term_sss, 0.0, 1.0), 0.0);
    return out;
}
