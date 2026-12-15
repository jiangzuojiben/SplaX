// Prepended with `common/pbr_brdf.wgsl` (provides `decode_octahedral_normal`).
// Painterly Pass 2: Medium-Aware Depth/Instance-Guarded Underpainting -> (`paint_color`, `paint_height`).
//   - Oil / Impasto (`medium < 1.5`): Arcane/Fortiche-inspired Anisotropic Kuwahara planar color grouping
//     aligned to the smoothed ETF structure tensor, strictly guarded by depth/normal/instance boundaries.
//   - Watercolor (`medium >= 1.5`): Physical cold-press cotton-rag wet-wash base with highlight paper reserve,
//     contour pigment pooling (Edge Darkening), cold-press paper valley granulation & Kubelka-Munk mixing.

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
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
@group(0) @binding(9) var paper_tex: texture_2d<f32>;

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

fn sample_paper(px_f: vec2<f32>, scale: f32) -> f32 {
    let sp = vec2<i32>(floor(px_f * scale)) & vec2<i32>(255);
    return textureLoad(paper_tex, sp, 0).r;
}

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Perceptual log-compressed cel-band quantization + luminous anime cool shadow shift.
// Returns (quantized_rgb, shadow_band_weight in [0, 1]).
fn quantize_anime_cel(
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

    // Clean anime chroma boost + cool indigo shadow shift (avoids muddy desaturated shadows)
    let q_l = luma_rec709(q_col);
    q_col = max(mix(vec3<f32>(q_l), q_col, mix(1.0, sat_boost, 0.72)), vec3<f32>(0.0));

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

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let dims_f = vec2<f32>(dims);
    let px_f = in.uv * dims_f;
    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));
    let exp_mult = max(exposure_state[0].x, 1e-4);

    let flags = u32(paint_u.ink_b.z + 0.5);
    let frame_enabled = (flags & 4u) != 0u;
    let paper_h = sample_paper(px_f, paint_u.impasto_a.w);
    let medium = u32(paint_u.medium_params.x + 0.5);
    let is_watercolor = medium == 2u;
    let is_anime = medium == 3u;

    // Optional deckled gallery frame margin: leave bare paper (alpha = 0) outside organic ragged boundary
    if (frame_enabled) {
        let margin = min(paint_u.impasto_b.w, min(dims_f.x, dims_f.y) * 0.35);
        let deckle = (value_noise(px_f * 0.055) - 0.5) * 14.0
            + (value_noise(px_f * 0.16) - 0.5) * 6.0;
        let edge_dist = min(
            min(px_f.x - margin, (dims_f.x - margin) - px_f.x),
            min(px_f.y - margin, (dims_f.y - margin) - px_f.y)
        ) + deckle;
        if (edge_dist < 0.0) {
            var out_bare: FsOut;
            out_bare.paint_color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            out_bare.paint_height = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            return out_bare;
        }
    }

    let center_hdr = max(textureLoad(scene_hdr, ipx, 0).rgb * exp_mult, vec3<f32>(0.0));
    let c_fg = textureLoad(gbuf_albedo, ipx, 0).a >= 0.08;
    let c_depth = textureLoad(gbuf_depth, ipx, 0).r;
    let c_norm = select(vec3<f32>(0.0, 1.0, 0.0), decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy), c_fg);
    let c_inst = textureLoad(gbuf_instance, ipx, 0).r;
    let tensor = textureLoad(paint_tensor, ipx, 0);

    let t_conf = length(tensor.xy);
    let t_angle = 0.5 * atan2(tensor.y, tensor.x);
    let flow_angle = (value_noise(px_f * 0.004) - 0.5) * 0.9 + 0.25;
    let angle = mix(flow_angle, t_angle, clamp(t_conf * 1.4, 0.0, 1.0));
    let u_dir = vec2<f32>(cos(angle), sin(angle));
    let v_dir = vec2<f32>(-u_dir.y, u_dir.x);

    let detail = tensor.z;
    let adaptive = tensor.w;

    if (!is_watercolor) {
        // ─── OIL / IMPASTO: Depth- & Normal-Guarded 4-Sector Anisotropic Kuwahara Underpainting ───
        // Groups micro-noise into crisp Fortiche/Arcane-style sculpted color planes while preserving
        // razor-sharp silhouettes, window frames, lanterns & architectural creases.
        // Uses pure register accumulators per quadrant (zero mutable local arrays -> fast & driver-safe!).
        let radius_u = clamp(4.2 * paint_u.brush_a.x * adaptive * (1.0 - detail * 0.45), 1.5, 7.5);
        let radius_v = clamp(radius_u / (1.15 + t_conf * 1.05), 1.0, 4.5);
        let sharpness = select(8.0, 11.0, medium == 1u);
        let c_lim = center_hdr / (vec3<f32>(1.0) + center_hdr * 0.12);

        var out_col = vec3<f32>(0.0);
        var tot_w = 0.0;

        for (var q = 0; q < 4; q = q + 1) {
            let sx = select(-1.0, 1.0, q == 0 || q == 3);
            let sy = select(-1.0, 1.0, q == 0 || q == 1);

            var q_mean = center_hdr * 0.65;
            var q_m2 = (c_lim * c_lim) * 0.65;
            var q_w = 0.65;

            for (var t = 0; t < 4; t = t + 1) {
                var tx = 0.38;
                var ty = 0.28;
                if (t == 1) {
                    tx = 0.85;
                    ty = 0.26;
                } else if (t == 2) {
                    tx = 0.42;
                    ty = 0.82;
                } else if (t == 3) {
                    tx = 0.88;
                    ty = 0.78;
                }
                let off = u_dir * (tx * sx * radius_u) + v_dir * (ty * sy * radius_v);
                let spx = clamp(vec2<i32>(floor(px_f + off)), vec2<i32>(0), dims - vec2<i32>(1));
                let sw = same_surface_weight(c_fg, c_depth, c_norm, c_inst, spx);
                if (sw > 0.01) {
                    let sc = max(textureLoad(scene_hdr, spx, 0).rgb * exp_mult, vec3<f32>(0.0));
                    let sc_lim = sc / (vec3<f32>(1.0) + sc * 0.12);
                    q_mean = q_mean + sc * sw;
                    q_m2 = q_m2 + (sc_lim * sc_lim) * sw;
                    q_w = q_w + sw;
                }
            }

            let inv_qw = 1.0 / max(q_w, 1e-4);
            let mu = q_mean * inv_qw;
            let mu_lim = mu / (vec3<f32>(1.0) + mu * 0.12);
            let var_v = max(q_m2 * inv_qw - mu_lim * mu_lim, vec3<f32>(0.0));
            let sigma2 = var_v.r + var_v.g + var_v.b;
            let qw = exp(-sigma2 * sharpness) * (q_w / (q_w + 0.5));
            out_col = out_col + mu * qw;
            tot_w = tot_w + qw;
        }
        var final_col = out_col / max(tot_w, 1e-4);

        // Preserve tiny emissive highlights (streetlamps/neon) accurately so they stay crisp, never blurred out
        let c_lum = luma_rec709(center_hdr);
        let emissive_keep = smoothstep(2.2, 6.0, c_lum);
        final_col = mix(final_col, center_hdr, emissive_keep * 0.80);

        if (is_anime) {
            // ─── ANIME CEL: Clean Stepped Luminance Bands + Luminous Cool Shadow Shift ───
            let cel_res = quantize_anime_cel(
                final_col,
                paint_u.anime_a.x,
                paint_u.anime_a.y,
                paint_u.anime_b.xyz,
                paint_u.brush_c.w,
            );
            var anime_col = mix(cel_res.rgb, center_hdr, emissive_keep * 0.82);
            anime_col = anime_col * (1.0 + (paper_h - 0.5) * paint_u.impasto_a.z * 0.05);

            var out_anime: FsOut;
            out_anime.paint_color = vec4<f32>(max(anime_col, vec3<f32>(0.0)), 1.0);
            // Flat matte paper height (0.02); carry shadow band weight in .g and detail in .b for Resolve pass
            out_anime.paint_height = vec4<f32>(0.02, clamp(cel_res.w, 0.0, 1.0), clamp(detail, 0.0, 1.0), 1.0);
            return out_anime;
        }

        // Arcane-inspired chromatic value polish: gentle saturation lift + warm-lit / cool-indigo shadow shift
        let lum = luma_rec709(final_col);
        final_col = max(mix(vec3<f32>(lum), final_col, mix(1.0, paint_u.brush_c.w, 0.60)), vec3<f32>(0.0));
        let shadow_t = 1.0 - smoothstep(0.05, 0.42, lum);
        let lit_t = smoothstep(0.45, 1.35, lum);
        let arcane_tint = vec3<f32>(
            1.0 - shadow_t * 0.05 + lit_t * 0.04,
            1.0 - shadow_t * 0.02 + lit_t * 0.015,
            1.0 + shadow_t * 0.10 - lit_t * 0.035
        );
        if (paint_u.history_a.z > 0.001) {
            let pigment_target = mix(
                vec3<f32>(0.06, 0.13, 0.52),
                vec3<f32>(0.96, 0.80, 0.26),
                clamp(lum * 0.72 + 0.14, 0.0, 1.0)
            );
            let km_col = mixbox_lerp_hdr(final_col, pigment_target, 0.24);
            final_col = max(mix(final_col * arcane_tint, km_col, paint_u.history_a.z), vec3<f32>(0.0));
        } else {
            final_col = max(final_col * arcane_tint, vec3<f32>(0.0));
        }

        // Subtle directional canvas brush grain in the underpainting base height
        let stroke_grain = value_noise(vec2<f32>(dot(px_f, u_dir) * 0.08, dot(px_f, v_dir) * 0.42));
        let base_h = clamp(0.14 + (stroke_grain - 0.5) * 0.10 * paint_u.brush_b.w + (paper_h - 0.5) * 0.08 * paint_u.impasto_a.z, 0.02, 0.45);
        final_col = final_col * (1.0 + (paper_h - 0.5) * paint_u.impasto_a.z * 0.08);

        var out: FsOut;
        out.paint_color = vec4<f32>(final_col, 1.0);
        out.paint_height = vec4<f32>(base_h, 0.22, 0.0, 1.0);
        return out;
    }

    // ─── WATERCOLOR: Physical Cold-Press Wet-Wash Base + Highlight Reserve + Edge Pooling + Granulation ───
    let wc_edge_dark = paint_u.medium_params.z;
    let wc_gran = paint_u.medium_params.w;
    let wc_reserve = paint_u.ink_b.w;

    // Gentle paper-fiber organic coordinate wobble (simulates capillary water diffusion along cotton fibers)
    let wobble = vec2<f32>(
        value_noise(px_f * 0.035 + vec2<f32>(7.3, 19.1)) - 0.5,
        value_noise(px_f * 0.035 + vec2<f32>(41.2, 3.8)) - 0.5
    ) * 2.2 * (1.0 - detail * 0.65);

    let wash_r = clamp(4.8 * paint_u.brush_a.x * adaptive * (1.0 - detail * 0.40), 1.5, 8.0);
    var acc_col = center_hdr * 1.25;
    var acc_w = 1.25;
    var edge_hits = 0.0;
    var total_ring = 0.0;

    // 12-tap elliptical capillary diffusion kernel + contour proximity detector for pigment pooling
    for (var k = 0; k < 12; k = k + 1) {
        let a = f32(k) * (6.2831853 / 12.0);
        let ring = select(0.55, 1.0, (k & 1) == 1);
        let off = (u_dir * cos(a) * wash_r + v_dir * sin(a) * (wash_r * 0.68)) * ring + wobble;
        let spx = clamp(vec2<i32>(floor(px_f + off)), vec2<i32>(0), dims - vec2<i32>(1));
        let sw = same_surface_weight(c_fg, c_depth, c_norm, c_inst, spx);
        total_ring = total_ring + 1.0;
        if (sw > 0.08) {
            let sc = max(textureLoad(scene_hdr, spx, 0).rgb * exp_mult, vec3<f32>(0.0));
            let sc_soft = sc / (vec3<f32>(1.0) + max(sc - vec3<f32>(1.5), vec3<f32>(0.0)) * 0.35);
            acc_col = acc_col + sc_soft * sw;
            acc_w = acc_w + sw;
        } else {
            edge_hits = edge_hits + 1.0;
        }
    }

    var wash_col = acc_col / max(acc_w, 1e-4);
    let wash_lum = luma_rec709(wash_col);

    // 1. Warm cotton-rag paper ground (subtle luminous paper base)
    let paper_col = paint_u.frame_col.rgb * (0.94 + 0.11 * (paper_h - 0.5));

    // 2. Highlight Paper Reserve (留白): sunlit highlights thin pigment gracefully toward warm paper white
    let hi_reserve = smoothstep(0.68, 1.85, wash_lum) * wc_reserve;
    let pigment_density = clamp(1.0 - hi_reserve * 0.68, 0.22, 1.0);

    // 3. Watercolor Edge Darkening / Pigment Pooling (水渍边缘颜料沉积):
    //    Pigment concentrates along wash boundaries (silhouette/crease boundary fraction + color gradient)
    let contour_pool = clamp((edge_hits / max(total_ring, 1.0)) * 1.45 + detail * 0.35, 0.0, 1.0);
    let pool_noise = 0.72 + 0.56 * value_noise(px_f * 0.08 + vec2<f32>(13.7, 57.2));
    let edge_ring = smoothstep(0.18, 0.78, contour_pool) * (1.0 - smoothstep(0.92, 1.0, contour_pool) * 0.35) * pool_noise;
    let pool_strength = edge_ring * wc_edge_dark * (1.0 - hi_reserve * 0.5);

    // Saturate & subtly deepen pigment along pooled rims (never muddy black)
    let sat_boost = paint_u.brush_c.w * (1.0 + pool_strength * 0.38);
    var pigmented = max(mix(vec3<f32>(wash_lum), wash_col, sat_boost), vec3<f32>(0.0));
    pigmented = pigmented * (1.0 - pool_strength * 0.26);

    // 4. Cold-Press Paper Valley Granulation (纸纹凹谷颗粒沉淀):
    //    Darker/richer pigments settle into lower paper_h valleys, leaving paper peaks brighter & airier
    let valley = clamp(1.0 - paper_h, 0.0, 1.0);
    let pigment_weight = clamp(1.0 - smoothstep(0.15, 1.15, wash_lum), 0.15, 1.0);
    let gran_darken = 1.0 - valley * wc_gran * pigment_weight * 0.30;
    let peak_lift = 1.0 + (paper_h - 0.5) * paint_u.impasto_a.z * 0.18;
    pigmented = max(pigmented * gran_darken * peak_lift, vec3<f32>(0.0));

    // 5. Subtractive Kubelka-Munk / Mixbox glazing onto warm cotton rag paper
    let paper_glaze_t = pigment_density;
    var final_wc: vec3<f32>;
    if (paint_u.history_a.z > 0.001) {
        let km = mixbox_lerp_hdr(paper_col * max(0.85, min(wash_lum + 0.45, 1.35)), pigmented, paper_glaze_t);
        final_wc = mix(mix(paper_col, pigmented, paper_glaze_t), km, paint_u.history_a.z);
    } else {
        final_wc = mix(paper_col, pigmented, paper_glaze_t);
    }

    // Store wetness/pooling edge metric in paint_height.g for subtle watercolor resolve polish,
    // while keeping paint_height.r near 0 (matte paper, no oil impasto bumps!)
    var out: FsOut;
    out.paint_color = vec4<f32>(max(final_wc, vec3<f32>(0.0)), 1.0);
    out.paint_height = vec4<f32>(0.02, clamp(pool_strength, 0.0, 1.0), 0.0, 1.0);
    return out;
}
