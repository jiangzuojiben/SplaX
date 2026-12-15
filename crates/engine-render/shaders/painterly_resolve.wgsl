// Painterly Pass 4: Medium-Aware Resolve -> Exposure-Calibrated Impasto Relief Lighting,
// Arcane Silhouette Rim Polish, Cold-Press Watercolor Paper Granulation, Handmade Ink Outlines & Gallery Frame.
// Outputs linear HDR `stylized_virtual` (Rgba16Float), ready for FullRes Bloom + 32^3 Tonemap LUT in `final_composite.wgsl`.
// Prepended with `common/pbr_brdf.wgsl` (provides `decode_octahedral_normal`).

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
    medium_params: vec4<f32>,
    anime_a: vec4<f32>,
    anime_b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(3) var paint_color: texture_2d<f32>;
@group(0) @binding(4) var paint_height: texture_2d<f32>;
@group(0) @binding(5) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(6) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(7) var gbuf_mat_kind: texture_2d<u32>;
@group(0) @binding(8) var paper_tex: texture_2d<f32>;
@group(0) @binding(9) var<storage, read> exposure_state: array<vec4<f32>>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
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

fn sample_paper(px: vec2<i32>, scale: f32) -> f32 {
    let sp = vec2<i32>(floor(vec2<f32>(px) * scale)) & vec2<i32>(255);
    return textureLoad(paper_tex, sp, 0).r;
}

fn combined_height(px: vec2<i32>, dims: vec2<i32>) -> f32 {
    let p = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    let ph = textureLoad(paint_height, p, 0);
    let h_paint = ph.r;
    let p_tex = sample_paper(p, paint_u.impasto_a.w);
    let paper_damp = 1.0 - 0.75 * clamp(h_paint, 0.0, 1.0);
    return h_paint * paint_u.impasto_a.x + (p_tex - 0.5) * paint_u.impasto_a.z * paper_damp;
}

fn eval_handmade_ink_outline(px_f: vec2<f32>, dims: vec2<i32>) -> f32 {
    let handmade = paint_u.ink_b.y;
    let thickness = clamp(paint_u.ink_b.x, 0.15, 3.0);

    // Subtle multi-frequency screen-stable hand-wobble warp (tighter so fine architectural lines stay delicate)
    let w1 = vec2<f32>(
        value_noise(px_f * 0.036 + vec2<f32>(11.3, 4.7)) - 0.5,
        value_noise(px_f * 0.036 + vec2<f32>(27.1, 19.2)) - 0.5
    );
    let w2 = vec2<f32>(
        value_noise(px_f * 0.12 + vec2<f32>(5.2, 31.8)) - 0.5,
        value_noise(px_f * 0.12 + vec2<f32>(43.9, 8.4)) - 0.5
    );
    let warped = px_f + (w1 * 1.9 + w2 * 0.75) * handmade;
    let cpx = clamp(vec2<i32>(floor(warped)), vec2<i32>(0), dims - vec2<i32>(1));
    let step_i = max(1, i32(round(thickness * 1.35)));

    let d_c = textureLoad(gbuf_depth, cpx, 0).r;
    let n_c = decode_octahedral_normal(textureLoad(gbuf_normal, cpx, 0).xy);
    let k_c = textureLoad(gbuf_mat_kind, cpx, 0).y;

    let offs = array<vec2<i32>, 4>(
        vec2<i32>( step_i,  0),
        vec2<i32>(-step_i,  0),
        vec2<i32>( 0,  step_i),
        vec2<i32>( 0, -step_i)
    );

    var edge_strength = 0.0;
    let is_bg = d_c <= 1e-4 || d_c >= 900.0;
    for (var i = 0; i < 4; i = i + 1) {
        let np = clamp(cpx + offs[i], vec2<i32>(0), dims - vec2<i32>(1));
        let d_n = textureLoad(gbuf_depth, np, 0).r;
        let n_bg = d_n <= 1e-4 || d_n >= 900.0;
        if (is_bg != n_bg) {
            edge_strength = max(edge_strength, 0.95);
            continue;
        }
        if (is_bg) {
            continue;
        }
        let k_n = textureLoad(gbuf_mat_kind, np, 0).y;
        if (k_n != k_c && d_n < d_c + 0.05) {
            edge_strength = max(edge_strength, 0.78);
        }
        let rel_d = abs(d_c - d_n) / max(min(d_c, d_n), 0.25);
        edge_strength = max(edge_strength, smoothstep(0.08, 0.26, rel_d));

        let n_n = decode_octahedral_normal(textureLoad(gbuf_normal, np, 0).xy);
        let ndot = dot(n_c, n_n);
        // Slightly sharper crease threshold so fine textures don't turn into noisy black soot
        edge_strength = max(edge_strength, smoothstep(0.58, 0.15, ndot) * 0.62);
    }

    let pressure = mix(1.0, 0.52 + 0.68 * value_noise(px_f * 0.048 + vec2<f32>(71.0, 13.0)), handmade);
    let breakup = mix(1.0, smoothstep(0.18, 0.56, value_noise(px_f * 0.19 + vec2<f32>(3.7, 92.1))), handmade * 0.65);
    return clamp(edge_strength * pressure * breakup, 0.0, 1.0);
}

// Light-aware pressure-tapered Japanese G-Pen outline detector.
// Returns vec2(ink_alpha_mask, is_silhouette_ratio) so outer silhouettes stay deep while
// interior creases blend harmoniously with local surface color (iro-tore / colored lineart).
fn eval_anime_gpen_outline(px_f: vec2<f32>, dims: vec2<i32>) -> vec2<f32> {
    let handmade = paint_u.ink_b.y;
    let thickness = clamp(paint_u.ink_b.x, 0.15, 3.0);

    // Sleek, confident G-Pen warp (noticeably cleaner than watercolor wobble)
    let w1 = vec2<f32>(
        value_noise(px_f * 0.032 + vec2<f32>(11.3, 4.7)) - 0.5,
        value_noise(px_f * 0.032 + vec2<f32>(27.1, 19.2)) - 0.5
    );
    let warped = px_f + w1 * 1.05 * handmade;
    let cpx = clamp(vec2<i32>(floor(warped)), vec2<i32>(0), dims - vec2<i32>(1));

    let d_c = textureLoad(gbuf_depth, cpx, 0).r;
    let n_c = decode_octahedral_normal(textureLoad(gbuf_normal, cpx, 0).xy);
    let k_c = textureLoad(gbuf_mat_kind, cpx, 0).y;
    let is_bg = d_c <= 1e-4 || d_c >= 900.0;

    // Light-aware G-Pen pressure tapering: thinner on sunlit side, bolder on shadow/silhouette side
    let ndotl = select(dot(n_c, style.sun_relight.xyz), 0.0, is_bg);
    let light_pressure = mix(1.22, 0.48, smoothstep(-0.15, 0.68, ndotl));
    let dist_atten = select(1.0 / (1.0 + max(d_c - 6.0, 0.0) * 0.035), 1.0, is_bg);
    let step_i = max(1, i32(round(thickness * mix(0.85, 1.35, clamp(light_pressure * dist_atten, 0.0, 1.35)))));

    let offs = array<vec2<i32>, 4>(
        vec2<i32>( step_i,  0),
        vec2<i32>(-step_i,  0),
        vec2<i32>( 0,  step_i),
        vec2<i32>( 0, -step_i)
    );

    var sil_edge = 0.0;
    var crease_edge = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let np = clamp(cpx + offs[i], vec2<i32>(0), dims - vec2<i32>(1));
        let d_n = textureLoad(gbuf_depth, np, 0).r;
        let n_bg = d_n <= 1e-4 || d_n >= 900.0;
        if (is_bg != n_bg) {
            sil_edge = max(sil_edge, 1.0);
            continue;
        }
        if (is_bg) {
            continue;
        }
        let rel_d = abs(d_c - d_n) / max(min(d_c, d_n), 0.25);
        sil_edge = max(sil_edge, smoothstep(0.075, 0.22, rel_d));

        let k_n = textureLoad(gbuf_mat_kind, np, 0).y;
        if (k_n != k_c && d_n < d_c + 0.05) {
            crease_edge = max(crease_edge, 0.82);
        }
        let n_n = decode_octahedral_normal(textureLoad(gbuf_normal, np, 0).xy);
        let ndot = dot(n_c, n_n);
        crease_edge = max(crease_edge, smoothstep(0.62, 0.18, ndot) * 0.68);
    }

    let sil_w = sil_edge * mix(0.82, 1.15, clamp(light_pressure, 0.0, 1.25)) * mix(0.70, 1.0, dist_atten);
    let crease_w = crease_edge * light_pressure * dist_atten;
    let raw_edge = max(sil_w, crease_w);

    let nib_pressure = mix(1.0, 0.72 + 0.45 * value_noise(px_f * 0.052 + vec2<f32>(71.0, 13.0)), handmade);
    let sil_ratio = clamp(sil_w / max(raw_edge, 1e-4), 0.0, 1.0);
    return vec2<f32>(clamp(raw_edge * nib_pressure, 0.0, 1.0), sil_ratio);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(paint_color));
    let px_f = in.uv * vec2<f32>(dims);
    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));

    let pc = textureLoad(paint_color, ipx, 0);
    let ph_center = textureLoad(paint_height, ipx, 0);
    let paper_center = sample_paper(ipx, paint_u.impasto_a.w);
    let exp_mult = max(exposure_state[0].x, 1e-4);

    let flags = u32(paint_u.ink_b.z + 0.5);
    let ink_enabled = (flags & 1u) != 0u;
    let ink_over_paint = (flags & 2u) != 0u;
    let frame_enabled = (flags & 4u) != 0u;
    let medium = u32(paint_u.medium_params.x + 0.5);
    let is_watercolor = medium == 2u;
    let is_anime = medium == 3u;

    // Warm gallery rag-paper margin (unlit bare paper where no paint landed)
    let paper_bg = paint_u.frame_col.rgb * (0.965 + 0.065 * (paper_center - 0.5));
    if (frame_enabled && pc.a < 0.03) {
        return vec4<f32>(paper_bg, 1.0);
    }

    var lit_col: vec3<f32>;

    if (is_anime) {
        // ─── ANIME CEL RESOLVE: Matte Cel Flats + Stepped Backlit Rim Band + Optional Shadow Pen Hatching ───
        let paper_mod = 1.0 + (paper_center - 0.5) * paint_u.impasto_a.z * 0.10;
        lit_col = max(pc.rgb * paper_mod, vec3<f32>(0.0));

        let d_c = textureLoad(gbuf_depth, ipx, 0).r;
        if (d_c > 1e-4 && d_c < 900.0) {
            let wn = decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy);
            let view_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
            let n_view = normalize(view_rot * wn);
            let sun_ndotl = dot(wn, style.sun_relight.xyz);

            // 1. Stepped Anime Backlight Rim Highlight Band (crisp cel rim on sunlit grazing silhouettes)
            if (paint_u.anime_a.z > 0.001) {
                let d_r = textureLoad(gbuf_depth, clamp(ipx + vec2<i32>(2, 0), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
                let d_l = textureLoad(gbuf_depth, clamp(ipx + vec2<i32>(-2, 0), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
                let d_u = textureLoad(gbuf_depth, clamp(ipx + vec2<i32>(0, -2), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
                let sil_jump = max(
                    max(
                        select(0.0, 1.0, d_r <= 1e-4 || d_r > d_c * 1.16),
                        select(0.0, 1.0, d_l <= 1e-4 || d_l > d_c * 1.16)
                    ),
                    select(0.0, 1.0, d_u <= 1e-4 || d_u > d_c * 1.16)
                );
                let grazing = 1.0 - clamp(abs(n_view.z), 0.0, 1.0);
                let rim_geo = max(sil_jump * 0.90, smoothstep(0.58, 0.88, grazing));
                let rim_lit = smoothstep(-0.20, 0.45, sun_ndotl);
                let rim_step = smoothstep(0.36, 0.54, rim_geo * rim_lit);
                let rim_tint = mix(vec3<f32>(0.85, 0.92, 1.0), style.sun_color.rgb, 0.72);
                lit_col = lit_col + (lit_col * 0.42 + vec3<f32>(0.16)) * rim_tint * rim_step * paint_u.anime_a.z;
            }

            // 2. Optional Screen-Stable Diagonal Shadow Pen Hatching
            if (paint_u.anime_a.w > 0.005) {
                let normal_sh = 1.0 - smoothstep(-0.15, 0.32, sun_ndotl);
                let sh_mask = clamp(max(ph_center.g, normal_sh * 0.75), 0.0, 1.0);
                let hatch_zone = smoothstep(0.42, 0.72, sh_mask);
                if (hatch_zone > 0.01) {
                    let wobble = (value_noise(px_f * 0.045) - 0.5) * 0.60;
                    let diag1 = (px_f.x + px_f.y) * 0.24 + wobble;
                    let line1 = 1.0 - smoothstep(0.09, 0.20, abs(fract(diag1) - 0.5));
                    let pen_break = smoothstep(0.16, 0.54, value_noise(vec2<f32>((px_f.x - px_f.y) * 0.055, floor(diag1) * 3.7)));
                    var hatch = line1 * pen_break * hatch_zone;

                    // Subtle cross-hatch in deepest shadow crevices
                    let deep_sh = smoothstep(0.76, 0.94, sh_mask);
                    if (deep_sh > 0.01) {
                        let diag2 = (px_f.x - px_f.y) * 0.24 - wobble;
                        let line2 = 1.0 - smoothstep(0.09, 0.20, abs(fract(diag2) - 0.5));
                        hatch = max(hatch, line2 * pen_break * deep_sh * 0.58);
                    }

                    let hatch_ink = mix(paint_u.ink_a.rgb, lit_col * 0.30, 0.35);
                    lit_col = mix(lit_col, hatch_ink, clamp(hatch * paint_u.anime_a.w * 0.50, 0.0, 0.65));
                }
            }
        }
    } else if (is_watercolor) {
        // ─── WATERCOLOR RESOLVE: Matte Cold-Press Paper Tooth + Valley Granulation (Zero Plastic Specular!) ───
        let paper_relief = 1.0 + (paper_center - 0.5) * paint_u.impasto_a.z * 0.16;
        let wc_gran = paint_u.medium_params.w;
        let pool_m = clamp(ph_center.g, 0.0, 1.0);
        let valley = clamp(1.0 - paper_center, 0.0, 1.0);
        let gran_mod = 1.0 - valley * wc_gran * (0.08 + pool_m * 0.14);
        lit_col = max(pc.rgb * paper_relief * gran_mod, vec3<f32>(0.0));
    } else {
        // ─── OIL / IMPASTO RESOLVE: Sobel Impasto Relief + Exposure-Calibrated Varnish + Arcane Rim Polish ───
        let h00 = combined_height(ipx + vec2<i32>(-1, -1), dims);
        let h10 = combined_height(ipx + vec2<i32>( 0, -1), dims);
        let h20 = combined_height(ipx + vec2<i32>( 1, -1), dims);
        let h01 = combined_height(ipx + vec2<i32>(-1,  0), dims);
        let h21 = combined_height(ipx + vec2<i32>( 1,  0), dims);
        let h02 = combined_height(ipx + vec2<i32>(-1,  1), dims);
        let h12 = combined_height(ipx + vec2<i32>( 0,  1), dims);
        let h22 = combined_height(ipx + vec2<i32>( 1,  1), dims);

        let gx = (-h00 + h20 - 2.0 * h01 + 2.0 * h21 - h02 + h22) * 1.15;
        let gy = (-h00 - 2.0 * h10 - h20 + h02 + 2.0 * h12 + h22) * 1.15;
        let n_impasto = normalize(vec3<f32>(-gx, gy, 1.0));

        var l_dir: vec3<f32>;
        var pt_atten = 1.0;
        if (paint_u.history_a.w > 0.5) {
            let aspect = f32(dims.x) / f32(max(dims.y, 1));
            let dxy = paint_u.relief_point.xy - in.uv;
            l_dir = normalize(vec3<f32>(
                dxy.x * aspect * 2.2 + paint_u.impasto_b.x,
                -dxy.y * 2.2 + paint_u.impasto_b.y,
                max(paint_u.impasto_b.z, 0.12)
            ));
            pt_atten = 1.0 / (1.0 + dot(dxy, dxy) * 2.8);
        } else {
            let view_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
            let sun_v = view_rot * style.sun_relight.xyz;
            l_dir = normalize(vec3<f32>(
                sun_v.x + paint_u.impasto_b.x,
                sun_v.y + paint_u.impasto_b.y,
                max(paint_u.impasto_b.z, 0.12)
            ));
        }
        let v_dir = vec3<f32>(0.0, 0.0, 1.0);
        let h_dir = normalize(l_dir + v_dir);

        let ndotl = max(dot(n_impasto, l_dir), 0.0) * pt_atten;
        let relief_presence = clamp(paint_u.impasto_a.x * 1.15 + paint_u.impasto_a.z * 0.40, 0.0, 1.0);
        let diff_mod = mix(1.0, 0.72 + 0.46 * ndotl, relief_presence);

        // Exposure-calibrated normalized Blinn-Phong + Fresnel clearcoat varnish catchlights!
        let noh = max(dot(n_impasto, h_dir), 0.0);
        let voh = max(dot(v_dir, h_dir), 0.0);
        let fresnel_cc = 0.04 + 0.96 * pow(1.0 - voh, 5.0);
        let varnish_mask = clamp(paint_u.impasto_a.y, 0.0, 1.5) * clamp(ph_center.r * 1.20, 0.0, 1.0);
        let spec_norm = (32.0 + 8.0) / (8.0 * PI);
        let spec_term = spec_norm * pow(noh, 32.0) * fresnel_cc * ndotl * varnish_mask;
        let coat_atten = 1.0 - clamp(fresnel_cc * clamp(varnish_mask, 0.0, 1.0), 0.0, 0.45);
        // Scale sun varnish highlight by active EV100 exposure so physical lighting & auto-exposure match!
        let sun_spec_radiance = style.sun_color.rgb * min(style.sun_color.w * exp_mult, 4.0);

        lit_col = max(pc.rgb * diff_mod * coat_atten + sun_spec_radiance * spec_term, vec3<f32>(0.0));

        // Subtle Arcane-style lit silhouette rim lift: separates foreground props/architecture cleanly
        let d_c = textureLoad(gbuf_depth, ipx, 0).r;
        if (d_c > 1e-4 && d_c < 900.0) {
            let d_r = textureLoad(gbuf_depth, clamp(ipx + vec2<i32>(1, 0), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
            let d_u = textureLoad(gbuf_depth, clamp(ipx + vec2<i32>(0, -1), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
            let sil_jump = max(
                select(0.0, 1.0, d_r <= 1e-4 || d_r > d_c * 1.18),
                select(0.0, 1.0, d_u <= 1e-4 || d_u > d_c * 1.18)
            );
            if (sil_jump > 0.5) {
                let wn = decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy);
                let rim_lit = smoothstep(-0.15, 0.75, dot(wn, style.sun_relight.xyz));
                let rim_tint = mix(vec3<f32>(0.65, 0.78, 1.0), style.sun_color.rgb, rim_lit);
                lit_col = lit_col + lit_col * rim_tint * (0.10 + 0.14 * rim_lit);
            }
        }
    }

    // Optional Handmade Wobbly Ink Outlines / Light-Aware Tapered Anime G-Pen Outlines
    if (ink_enabled) {
        if (is_anime) {
            let gpen = eval_anime_gpen_outline(px_f, dims);
            let ink_a = clamp(gpen.x * paint_u.ink_a.w, 0.0, 1.0);
            // Colored lineart (iro-tore): deep ink on outer silhouettes, hue-harmonized darkened color on interior creases
            let crease_tint = mix(paint_u.ink_a.rgb, max(pc.rgb, vec3<f32>(0.0)) * 0.28, 0.42);
            let sil_tint = mix(paint_u.ink_a.rgb, max(pc.rgb, vec3<f32>(0.0)) * 0.22, 0.20);
            let anime_ink_col = mix(crease_tint, sil_tint, gpen.y);
            lit_col = mix(lit_col, anime_ink_col, ink_a);
        } else {
            let ink_m = eval_handmade_ink_outline(px_f, dims);
            let paint_atten = select(1.0 - clamp(ph_center.r * 0.65, 0.0, 0.75), 1.0, ink_over_paint || is_watercolor);
            let ink_a = clamp(ink_m * paint_u.ink_a.w * paint_atten, 0.0, 1.0);
            lit_col = mix(lit_col, paint_u.ink_a.rgb, ink_a);
        }
    }

    // Composite spilled strokes cleanly over gallery rag paper when frame is enabled
    if (frame_enabled) {
        lit_col = mix(paper_bg, lit_col, clamp(pc.a, 0.0, 1.0));
    }

    return vec4<f32>(lit_col, 1.0);
}
