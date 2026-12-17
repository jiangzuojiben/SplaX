// Prepended with `common/pbr_brdf.wgsl` (provides `PI`, `decode_octahedral_normal`, `d_ggx`, `vis_smith_joint_approx`, `pbr_pow5`, `SHADING_*`).
// Painterly 4.0 Pass 4: 4 Medium-Specialized Resolve Entry Points (`painterly_resolve.wgsl`).
// Outputs linear HDR `stylized_virtual` (`Rgba16Float`), ready for FullRes Bloom + 32^3 Tonemap LUT in `final_composite.wgsl`.
//   - Oil (`fs_oil`): Satin-matte oil finish (subtle relief 0.45x, broad diffuse 0.88..1.10, soft satin sheen <=0.06, Fine Linen weave, Fortiche rim).
//   - Impasto (`fs_impasto`): 3x3 Scharr multi-scale normal (2.2x) + Coarse Linen + 6-tap blue-noise raking self-shadow + crevice AO + ridge-gated split-roughness GGX wet varnish.
//   - Watercolor (`fs_watercolor`): Post-wash 8-tap Bousseau/MNPR DoG contour backrun + SoftVcao crevice pooling + Cold-Press granulation + luminous 1.55x warm cotton-rag resolve.
//   - AnimeCel (`fs_anime_cel`): Smooth Bristol matte base + hard-edged PBR specular + normal-directed depth-offset backlit rim + clean decoupled shadow hatching + subpixel Roberts/Sobel Iro-Tore G-Pen lineart.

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
    seed_tiles: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(3) var paint_color: texture_2d<f32>;
@group(0) @binding(4) var paint_height: texture_2d<f32>;
@group(0) @binding(5) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(6) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(7) var gbuf_mat_kind: texture_2d<u32>;
@group(0) @binding(8) var paper_atlas: texture_2d_array<f32>;
@group(0) @binding(9) var<storage, read> exposure_state: array<vec4<f32>>;
@group(0) @binding(10) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(11) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(12) var gbuf_instance: texture_2d<u32>;
@group(0) @binding(13) var direct_hdr: texture_2d<f32>;
@group(0) @binding(14) var ao_bent: texture_2d<f32>;
@group(0) @binding(15) var blue_noise_tex: texture_2d<f32>;
@group(0) @binding(16) var paper_repeat_sampler: sampler;
@group(0) @binding(17) var linear_sampler: sampler;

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

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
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

fn sample_paper_layer(px_f: vec2<f32>, scale: f32, layer: i32) -> vec4<f32> {
    let uv = px_f * scale / 256.0;
    return textureSampleLevel(paper_atlas, paper_repeat_sampler, uv, layer, 0.0);
}

fn reconstruct_view_pos(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
    let ndc_x = (uv.x * 2.0 - 1.0) - jit_ndc.x;
    let ndc_y = (1.0 - uv.y * 2.0) - jit_ndc.y;
    if (is_ortho) {
        return vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -linear_depth);
    }
    return vec3<f32>((ndc_x * 0.5 * vw / fx) * linear_depth, (ndc_y * 0.5 * vh / fy) * linear_depth, -linear_depth);
}

fn reconstruct_world_pos(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let view_p = reconstruct_view_pos(uv, linear_depth);
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t = cam.view[3].xyz;
    return transpose(r) * (view_p - t);
}

fn compute_view_dir(world_pos: vec3<f32>) -> vec3<f32> {
    if (cam.params.x > 0.5) {
        return normalize(vec3<f32>(cam.view[0].z, cam.view[1].z, cam.view[2].z));
    }
    return normalize(cam.eye_time.xyz - world_pos);
}

fn compute_relief_light(uv: vec2<f32>, dims: vec2<i32>, min_z: f32, max_z: f32) -> vec4<f32> {
    if (paint_u.history_a.w > 0.5) {
        let aspect = f32(dims.x) / f32(max(dims.y, 1));
        let dxy = paint_u.relief_point.xy - uv;
        let l_dir = normalize(vec3<f32>(
            dxy.x * aspect * 2.2 + paint_u.impasto_b.x,
            -dxy.y * 2.2 + paint_u.impasto_b.y,
            clamp(paint_u.impasto_b.z, min_z, max_z)
        ));
        let pt_atten = 1.0 / (1.0 + dot(dxy, dxy) * 2.8);
        return vec4<f32>(l_dir, pt_atten);
    }
    let view_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let sun_v = view_rot * style.sun_relight.xyz;
    let l_dir = normalize(vec3<f32>(
        sun_v.x + paint_u.impasto_b.x,
        sun_v.y + paint_u.impasto_b.y,
        clamp(paint_u.impasto_b.z, min_z, max_z)
    ));
    return vec4<f32>(l_dir, 1.0);
}

fn eval_handmade_ink_outline(px_f: vec2<f32>, dims: vec2<i32>) -> f32 {
    let handmade = paint_u.ink_b.y;
    let thickness = clamp(paint_u.ink_b.x, 0.15, 3.0);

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
    let inst_c = textureLoad(gbuf_instance, cpx, 0).r;

    let offs = array<vec2<i32>, 4>(
        vec2<i32>( step_i,  0),
        vec2<i32>(-step_i,  0),
        vec2<i32>( 0,  step_i),
        vec2<i32>( 0, -step_i)
    );

    var edge_strength = 0.0;
    let is_bg = d_c <= 1e-4 || d_c >= 50000.0;
    for (var i = 0; i < 4; i = i + 1) {
        let np = clamp(cpx + offs[i], vec2<i32>(0), dims - vec2<i32>(1));
        let d_n = textureLoad(gbuf_depth, np, 0).r;
        let n_bg = d_n <= 1e-4 || d_n >= 50000.0;
        if (is_bg != n_bg) {
            edge_strength = max(edge_strength, 0.95);
            continue;
        }
        if (is_bg) {
            continue;
        }
        let k_n = textureLoad(gbuf_mat_kind, np, 0).y;
        let inst_n = textureLoad(gbuf_instance, np, 0).r;
        if ((k_n != k_c || inst_n != inst_c) && d_c <= d_n + 0.05) {
            edge_strength = max(edge_strength, 0.78);
        }
        let rel_d = abs(d_c - d_n) / max(min(d_c, d_n), 0.25);
        edge_strength = max(edge_strength, smoothstep(0.08, 0.26, rel_d));

        let n_n = decode_octahedral_normal(textureLoad(gbuf_normal, np, 0).xy);
        let ndot = dot(n_c, n_n);
        edge_strength = max(edge_strength, smoothstep(0.58, 0.15, ndot) * 0.62);
    }

    let pressure = mix(1.0, 0.52 + 0.68 * value_noise(px_f * 0.048 + vec2<f32>(71.0, 13.0)), handmade);
    let breakup = mix(1.0, smoothstep(0.18, 0.56, value_noise(px_f * 0.19 + vec2<f32>(3.7, 92.1))), handmade * 0.65);
    return clamp(edge_strength * pressure * breakup, 0.0, 1.0);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 1. OIL RESOLVE (Satin-Matte Sculpted / Fortiche — ZERO Plastic Glare!)
// ═══════════════════════════════════════════════════════════════════════════════
fn combined_height_oil(px: vec2<i32>, dims: vec2<i32>, relief_scale: f32) -> f32 {
    let p = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    let h_paint = textureLoad(paint_height, p, 0).r;
    let p_tex = sample_paper_layer(vec2<f32>(p) + vec2<f32>(0.5), paint_u.impasto_a.w, 0).r;
    let paper_damp = 1.0 - 0.65 * clamp(h_paint * 2.0, 0.0, 1.0);
    return h_paint * relief_scale + (p_tex - 0.5) * paint_u.impasto_a.z * 0.35 * paper_damp;
}

@fragment
fn fs_oil(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(paint_color));
    let px_f = in.uv * vec2<f32>(dims);
    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));

    let pc = textureLoad(paint_color, ipx, 0);
    let ph_center = textureLoad(paint_height, ipx, 0);
    let paper = sample_paper_layer(px_f, paint_u.impasto_a.w, 0);
    let exp_mult = max(exposure_state[0].x, 1e-4);

    let flags = u32(paint_u.ink_b.z + 0.5);
    let ink_enabled = (flags & 1u) != 0u;
    let ink_over_paint = (flags & 2u) != 0u;
    let frame_enabled = (flags & 4u) != 0u;

    let paper_bg = paint_u.frame_col.rgb * (0.96 + 0.08 * (paper.r - 0.5));
    if (frame_enabled && pc.a < 0.03) {
        return vec4<f32>(paper_bg, 1.0);
    }

    // Subtle satin-matte oil relief (impasto_a.x * 0.45)
    let relief_scale = paint_u.impasto_a.x * 0.45;
    let h_l = combined_height_oil(ipx + vec2<i32>(-1,  0), dims, relief_scale);
    let h_r = combined_height_oil(ipx + vec2<i32>( 1,  0), dims, relief_scale);
    let h_u = combined_height_oil(ipx + vec2<i32>( 0, -1), dims, relief_scale);
    let h_d = combined_height_oil(ipx + vec2<i32>( 0,  1), dims, relief_scale);

    let weave_damp = 1.0 - clamp(ph_center.r * 1.65, 0.0, 0.65);
    let paper_n = (paper.ba * 2.0 - vec2<f32>(1.0)) * paint_u.impasto_a.z * 0.24 * weave_damp;
    let gx = (h_r - h_l) * 1.05 + paper_n.x;
    let gy = (h_d - h_u) * 1.05 + paper_n.y;
    let n_oil = normalize(vec3<f32>(-gx, gy, 1.0));

    let light_info = compute_relief_light(in.uv, dims, 0.22, 1.5);
    let l_dir = light_info.xyz;
    let pt_atten = light_info.w;
    let v_dir = vec3<f32>(0.0, 0.0, 1.0);
    let h_dir = normalize(l_dir + v_dir);

    // Gentle broad diffuse in [0.88, 1.10]
    let ndotl = max(dot(n_oil, l_dir), 0.0) * pt_atten;
    let relief_presence = clamp(paint_u.impasto_a.x * 0.85 + paint_u.impasto_a.z * 0.30, 0.0, 1.0);
    let diff_mod = mix(1.0, 0.88 + 0.22 * ndotl, relief_presence);

    // Soft satin sheen (rough = 0.60, strictly capped max spec weight = 0.06 -> ZERO plastic glare!)
    let noh = max(dot(n_oil, h_dir), 0.0);
    let voh = max(dot(v_dir, h_dir), 0.0);
    let fresnel_satin = 0.03 + 0.20 * pbr_pow5(1.0 - voh);
    let a_satin = 0.60 * 0.60;
    let d_satin = d_ggx(a_satin * a_satin, noh);
    let satin_weight = min(clamp(paint_u.impasto_a.y, 0.0, 1.0) * 0.06, 0.06);
    let sun_spec_rad = style.sun_color.rgb * min(style.sun_color.w * exp_mult, 2.5);
    let satin_spec = sun_spec_rad * min(d_satin * fresnel_satin * ndotl, 0.65) * satin_weight;

    // Tactile Fine Linen weave (+/-4.5% damped by paint thickness)
    let weave_mod = 1.0 + (paper.r - 0.5) * 0.09 * clamp(paint_u.impasto_a.z * 1.25, 0.0, 1.2) * weave_damp;
    var lit_col = max(pc.rgb * diff_mod * weave_mod + satin_spec, vec3<f32>(0.0));

    // Fortiche sunlit silhouette rim lift + subtle aerial perspective depth separation
    let d_c = textureLoad(gbuf_depth, ipx, 0).r;
    if (d_c > 1e-4 && d_c < 50000.0) {
        let d_r = textureLoad(gbuf_depth, clamp(ipx + vec2<i32>( 1,  0), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
        let d_l = textureLoad(gbuf_depth, clamp(ipx + vec2<i32>(-1,  0), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
        let d_u = textureLoad(gbuf_depth, clamp(ipx + vec2<i32>( 0, -1), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
        let sil_jump = max(
            max(
                select(0.0, 1.0, d_r <= 1e-4 || d_r > d_c * 1.18),
                select(0.0, 1.0, d_l <= 1e-4 || d_l > d_c * 1.18)
            ),
            select(0.0, 1.0, d_u <= 1e-4 || d_u > d_c * 1.18)
        );
        if (sil_jump > 0.5) {
            let wn = decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy);
            let rim_lit = smoothstep(-0.15, 0.75, dot(wn, style.sun_relight.xyz));
            let rim_tint = mix(vec3<f32>(0.66, 0.80, 1.0), style.sun_color.rgb, rim_lit);
            lit_col = lit_col + lit_col * rim_tint * (0.10 + 0.14 * rim_lit);
        }
        // Subtle cool aerial depth lift on distant background planes
        let far_t = smoothstep(28.0, 140.0, d_c) * 0.08;
        lit_col = mix(lit_col, lit_col * vec3<f32>(0.94, 0.98, 1.06) + vec3<f32>(0.012, 0.018, 0.032), far_t);
    }

    if (ink_enabled) {
        let ink_m = eval_handmade_ink_outline(px_f, dims);
        let paint_atten = select(1.0 - clamp(ph_center.r * 0.65, 0.0, 0.70), 1.0, ink_over_paint);
        let ink_a = clamp(ink_m * paint_u.ink_a.w * paint_atten, 0.0, 1.0);
        lit_col = mix(lit_col, paint_u.ink_a.rgb, ink_a);
    }

    if (frame_enabled) {
        lit_col = mix(paper_bg, lit_col, clamp(pc.a, 0.0, 1.0));
    }
    return vec4<f32>(max(lit_col, vec3<f32>(0.0)), 1.0);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 2. THICK IMPASTO RESOLVE (Heavy-Body / Palette Knife — 3D Physical Paint!)
//    - 3x3 Scharr multi-scale normal (2.2x) + Coarse Linen weave
//    - 6-tap blue-noise-jittered raking-light height-field self-shadowing
//    - Zero-cost Crevice AO + Ridge-gated split-roughness GGX wet-oil varnish
// ═══════════════════════════════════════════════════════════════════════════════
fn combined_height_impasto(px: vec2<i32>, dims: vec2<i32>, relief_scale: f32) -> f32 {
    let p = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    let h_paint = textureLoad(paint_height, p, 0).r;
    let d_p = textureLoad(gbuf_depth, p, 0).r;
    let sky_paper_damp = select(1.0, 0.28, d_p <= 1e-4 || d_p >= 50000.0);
    let p_tex = sample_paper_layer(vec2<f32>(p) + vec2<f32>(0.5), paint_u.impasto_a.w, 1).r;
    let paper_damp = (1.0 - 0.78 * clamp(h_paint, 0.0, 1.0)) * sky_paper_damp;
    return h_paint * relief_scale + (p_tex - 0.5) * paint_u.impasto_a.z * 0.65 * paper_damp;
}

@fragment
fn fs_impasto(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(paint_color));
    let px_f = in.uv * vec2<f32>(dims);
    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));

    let pc = textureLoad(paint_color, ipx, 0);
    let ph_center = textureLoad(paint_height, ipx, 0);
    let paper = sample_paper_layer(px_f, paint_u.impasto_a.w, 1);
    let exp_mult = max(exposure_state[0].x, 1e-4);

    let flags = u32(paint_u.ink_b.z + 0.5);
    let ink_enabled = (flags & 1u) != 0u;
    let ink_over_paint = (flags & 2u) != 0u;
    let frame_enabled = (flags & 4u) != 0u;

    let paper_bg = paint_u.frame_col.rgb * (0.94 + 0.12 * (paper.r - 0.5));
    if (frame_enabled && pc.a < 0.03) {
        return vec4<f32>(paper_bg, 1.0);
    }

    let relief_scale = paint_u.impasto_a.x * 2.2;
    let h_center = combined_height_impasto(ipx, dims, relief_scale);

    // 3x3 Scharr (3, 10, 3) 1-px crisp grooves/knife cliffs + 2-px macro stroke volume
    let h00 = combined_height_impasto(ipx + vec2<i32>(-1, -1), dims, relief_scale);
    let h10 = combined_height_impasto(ipx + vec2<i32>( 0, -1), dims, relief_scale);
    let h20 = combined_height_impasto(ipx + vec2<i32>( 1, -1), dims, relief_scale);
    let h01 = combined_height_impasto(ipx + vec2<i32>(-1,  0), dims, relief_scale);
    let h21 = combined_height_impasto(ipx + vec2<i32>( 1,  0), dims, relief_scale);
    let h02 = combined_height_impasto(ipx + vec2<i32>(-1,  1), dims, relief_scale);
    let h12 = combined_height_impasto(ipx + vec2<i32>( 0,  1), dims, relief_scale);
    let h22 = combined_height_impasto(ipx + vec2<i32>( 1,  1), dims, relief_scale);

    let gx1 = (-3.0 * h00 + 3.0 * h20 - 10.0 * h01 + 10.0 * h21 - 3.0 * h02 + 3.0 * h22) * (1.0 / 16.0);
    let gy1 = (-3.0 * h00 - 10.0 * h10 - 3.0 * h20 + 3.0 * h02 + 10.0 * h12 + 3.0 * h22) * (1.0 / 16.0);

    let h_l2 = combined_height_impasto(ipx + vec2<i32>(-2,  0), dims, relief_scale);
    let h_r2 = combined_height_impasto(ipx + vec2<i32>( 2,  0), dims, relief_scale);
    let h_u2 = combined_height_impasto(ipx + vec2<i32>( 0, -2), dims, relief_scale);
    let h_d2 = combined_height_impasto(ipx + vec2<i32>( 0,  2), dims, relief_scale);
    let gx2 = (h_r2 - h_l2) * 0.25;
    let gy2 = (h_d2 - h_u2) * 0.25;

    let d_c = textureLoad(gbuf_depth, ipx, 0).r;
    let sky_paper_damp = select(1.0, 0.28, d_c <= 1e-4 || d_c >= 50000.0);
    let weave_damp = (1.0 - clamp(ph_center.r * 0.95, 0.0, 0.80)) * sky_paper_damp;
    let paper_n = (paper.ba * 2.0 - vec2<f32>(1.0)) * paint_u.impasto_a.z * 0.42 * weave_damp;
    let gx = (gx1 * 0.65 + gx2 * 0.35) * 2.4 + paper_n.x;
    let gy = (gy1 * 0.65 + gy2 * 0.35) * 2.4 + paper_n.y;
    let n_impasto = normalize(vec3<f32>(-gx, gy, 1.0));

    // Zero-cost Crevice AO from Scharr 8-neighbor mean height
    let h_avg = (h00 + h10 + h20 + h01 + h21 + h02 + h12 + h22) * 0.125;
    let crevice = clamp((h_avg - h_center) * 2.2, 0.0, 0.35);
    let crown_lift = clamp((h_center - h_avg) * 1.4, 0.0, 0.12);
    let crevice_ao = (1.0 - crevice) + crown_lift;

    // Raking light direction for dramatic physical relief
    let light_info = compute_relief_light(in.uv, dims, 0.18, 0.72);
    let l_dir = light_info.xyz;
    let pt_atten = light_info.w;
    let v_dir = vec3<f32>(0.0, 0.0, 1.0);
    let h_dir = normalize(l_dir + v_dir);

    // 6-tap blue-noise-jittered raking-light height-field self-shadowing
    let bn_dims = max(vec2<u32>(textureDimensions(blue_noise_tex)), vec2<u32>(1u));
    let bn_px = vec2<i32>(vec2<u32>(ipx) % bn_dims);
    let bn = textureLoad(blue_noise_tex, bn_px, 0).r;
    let ray2d = normalize(l_dir.xy + vec2<f32>(1e-5, 0.0)) * vec2<f32>(1.0, -1.0); // screen-Y down
    let slope_z = max(l_dir.z, 0.22) * 0.16;
    var occ = 0.0;
    for (var s = 1; s <= 6; s = s + 1) {
        let step_px = (f32(s) - 0.5 + bn) * 1.45;
        let sp = clamp(ipx + vec2<i32>(round(ray2d * step_px)), vec2<i32>(0), dims - vec2<i32>(1));
        let h_sample = combined_height_impasto(sp, dims, relief_scale);
        let ray_h = h_center + step_px * slope_z;
        occ = max(occ, (h_sample - ray_h) / (0.18 + step_px * 0.22));
    }
    let imp_shadow = 1.0 - clamp(occ * 0.85, 0.0, 0.62);
    let shadow_tint = mix(vec3<f32>(0.76, 0.80, 0.90), vec3<f32>(1.0), imp_shadow);

    // Diffuse relief modulation + coarse heavy linen visible in scraped thin areas
    let ndotl = max(dot(n_impasto, l_dir), 0.0) * pt_atten;
    let relief_presence = clamp(paint_u.impasto_a.x * 1.15 + paint_u.impasto_a.z * 0.40, 0.0, 1.0);
    let diff_mod = mix(1.0, 0.68 + 0.52 * ndotl, relief_presence) * crevice_ao;
    let coarse_weave = 1.0 + (paper.r - 0.5) * 0.14 * clamp(paint_u.impasto_a.z * 1.2, 0.0, 1.3) * weave_damp;

    // Split-roughness GGX wet-oil varnish strictly gated by imp_shadow * ridge_mask!
    let noh = max(dot(n_impasto, h_dir), 0.0);
    let voh = max(dot(v_dir, h_dir), 0.0);
    let gloss = clamp(ph_center.g, 0.0, 1.0);
    let alpha_r = mix(0.42, 0.11, gloss);
    let a2 = alpha_r * alpha_r;
    let d_ndf = d_ggx(a2, noh);
    let vis_g = vis_smith_joint_approx(a2, max(n_impasto.z, 0.05), max(ndotl, 0.05));
    let fresnel_cc = 0.04 + 0.96 * pbr_pow5(1.0 - voh);

    let grad_mag = length(vec2<f32>(gx, gy));
    let ridge_mask = smoothstep(0.06, 0.34, grad_mag + ph_center.b * 0.35);
    let varnish_scale = clamp(paint_u.impasto_a.y, 0.0, 1.6) * clamp(ph_center.r * 1.25, 0.0, 1.0);
    let spec_gate = imp_shadow * ridge_mask * varnish_scale;
    let spec_term = min(d_ndf * vis_g * fresnel_cc * ndotl, 4.5) * spec_gate;
    let coat_atten = 1.0 - clamp(fresnel_cc * clamp(spec_gate, 0.0, 1.0), 0.0, 0.35);
    let sun_spec_rad = style.sun_color.rgb * min(style.sun_color.w * exp_mult, 4.0);

    // Subtle cool sky grazing catchlight on steep ridges & palette-knife lips
    let sky_bounce = vec3<f32>(0.68, 0.80, 1.0)
        * (0.14 * fresnel_cc * ridge_mask * clamp(paint_u.impasto_a.y, 0.0, 1.2) * (0.45 + 0.55 * imp_shadow));

    var lit_col = max(
        pc.rgb * diff_mod * coarse_weave * shadow_tint * coat_atten + sun_spec_rad * spec_term + sky_bounce,
        vec3<f32>(0.0)
    );

    if (ink_enabled) {
        let ink_m = eval_handmade_ink_outline(px_f, dims);
        let paint_atten = select(1.0 - clamp(ph_center.r * 0.55, 0.0, 0.78), 1.0, ink_over_paint);
        let ink_a = clamp(ink_m * paint_u.ink_a.w * paint_atten, 0.0, 1.0);
        lit_col = mix(lit_col, paint_u.ink_a.rgb, ink_a);
    }

    if (frame_enabled) {
        lit_col = mix(paper_bg, lit_col, clamp(pc.a, 0.0, 1.0));
    }
    return vec4<f32>(max(lit_col, vec3<f32>(0.0)), 1.0);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 3. WATERCOLOR RESOLVE (Cold-Press Cotton Rag + Post-Wash Bousseau/MNPR DoG Backrun)
//    - 8-tap capillary-warped DoG contour backrun (strictly positive inside darker washes)
//    - SoftVcao crevice pooling + Cold-Press valley granulation + Luminous 1.55x rag paper
// ═══════════════════════════════════════════════════════════════════════════════
@fragment
fn fs_watercolor(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(paint_color));
    let px_f = in.uv * vec2<f32>(dims);
    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));

    let pc = textureLoad(paint_color, ipx, 0);
    let ph_center = textureLoad(paint_height, ipx, 0); // r=wetness, g=coffee_ring, b=gran_w, a=emissive_bypass
    let paper = sample_paper_layer(px_f, paint_u.impasto_a.w, 2);
    let paper_tooth = paper.r;
    let paper_pit = paper.g;
    let paper_n = paper.ba * 2.0 - vec2<f32>(1.0);

    let flags = u32(paint_u.ink_b.z + 0.5);
    let ink_enabled = (flags & 1u) != 0u;
    let frame_enabled = (flags & 4u) != 0u;

    // Luminous Warm Cotton-Rag Ground: gentle clean tooth so bare/light paper reads as luminous warm ivory
    let paper_hdr = paint_u.frame_col.rgb * 1.55 * (0.965 + 0.065 * paper_tooth);
    if (frame_enabled && pc.a < 0.03) {
        return vec4<f32>(paper_hdr, 1.0);
    }

    // Post-Wash 8-Tap Bousseau/MNPR DoG Contour Backrun on accumulated transmittance T_rgb
    let T_center = max(pc.rgb, vec3<f32>(0.005));
    let T_center_dog = min(T_center, vec3<f32>(1.25));
    var T_blur = vec3<f32>(0.0);
    for (var k = 0; k < 8; k = k + 1) {
        let a = f32(k) * (2.0 * PI / 8.0);
        let off = vec2<f32>(cos(a), sin(a)) * 3.5 + paper_n * 1.4;
        let sp = clamp(vec2<i32>(floor(px_f + off)), vec2<i32>(0), dims - vec2<i32>(1));
        let ts = clamp(textureLoad(paint_color, sp, 0).rgb, vec3<f32>(0.005), vec3<f32>(1.25));
        T_blur = T_blur + ts;
    }
    T_blur = T_blur * 0.125;

    // Strictly positive ONLY inside darker washes bordering lighter washes/paper (ZERO white halo!)
    let delta_ring = max(T_blur - T_center_dog, vec3<f32>(0.0));
    let ao_val = textureSampleLevel(ao_bent, linear_sampler, in.uv, 0.0).w;
    let crevice = clamp(1.0 - ao_val, 0.0, 1.0);
    let wc_edge_dark = paint_u.medium_params.z;
    let wc_gran = paint_u.medium_params.w;

    let pool_n = 0.82 + 0.36 * paper_pit;
    let backrun_atten = exp(-(delta_ring * 2.8 + vec3<f32>(crevice * 0.22)) * wc_edge_dark * pool_n);
    let T_pooled = T_center * backrun_atten;

    // Softened Cold-Press granulation (~0.45x, gated off on bare white paper) + jewel-like Beer-Lambert shoulder (0.86)
    let wash_pigment = 1.0 - smoothstep(0.86, 0.99, luma_rec709(T_pooled));
    let gran_valley = 1.0 + paper_pit * wc_gran * wash_pigment * (0.07 + ph_center.g * 0.14 + ph_center.b * 0.12);
    let T_final = pow(max(T_pooled, vec3<f32>(0.015)), vec3<f32>(0.86 * gran_valley));

    // Matte cotton-rag resolve (ZERO specular!)
    var lit_col = max(paper_hdr * T_final, vec3<f32>(0.0));

    if (ink_enabled) {
        let ink_m = eval_handmade_ink_outline(px_f, dims);
        let ink_a = clamp(ink_m * paint_u.ink_a.w, 0.0, 1.0);
        // Delicate ink pigment tint blended over matte watercolor paper
        let wc_ink_col = mix(paint_u.ink_a.rgb, lit_col * 0.24, 0.22);
        lit_col = mix(lit_col, wc_ink_col, ink_a);
    }

    if (frame_enabled) {
        lit_col = mix(paper_hdr, lit_col, clamp(pc.a, 0.0, 1.0));
    }
    return vec4<f32>(max(lit_col, vec3<f32>(0.0)), 1.0);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 4. ANIME CEL RESOLVE (Ghibli / Shinkai / Guilty Gear / Hand-Painted NPR)
//    - Clean matte Bristol base + Stylized hard-edged PBR specular
//    - Normal-directed depth-offset backlit rim + Clean decoupled shadow hatching
//    - Subpixel AA G-Pen Ink Lineart (Roberts Cross + Sobel, grazing-angle compensation,
//      4-channel hierarchy, authentic Iro-Tore colored lineart)
// ═══════════════════════════════════════════════════════════════════════════════
struct AnimeEdgeResult {
    ink_alpha: f32,
    sil_ratio: f32,
    fg_albedo: vec3<f32>,
};

fn eval_anime_gpen_pair(
    cpx: vec2<i32>,
    np: vec2<i32>,
    d_c: f32,
    is_bg: bool,
    n_c: vec3<f32>,
    n_view_c: vec3<f32>,
    vpos_c: vec3<f32>,
    inst_c: u32,
    mk_c: vec2<u32>,
    depth_thresh: f32,
    ndotl_c: f32,
    dims: vec2<i32>,
    w_px: f32,
) -> vec2<f32> {
    let n_clamped = clamp(np, vec2<i32>(0), dims - vec2<i32>(1));
    let d_n = textureLoad(gbuf_depth, n_clamped, 0).r;
    let n_bg = d_n <= 1e-4 || d_n >= 50000.0;

    if (is_bg != n_bg) {
        // Draw strong silhouette on foreground side; soft subpixel AA fringe on adjacent sky side
        let sil = select(1.0, 0.42 * smoothstep(0.65, 1.55, w_px), is_bg);
        return vec2<f32>(sil, 0.0);
    }
    if (is_bg) {
        return vec2<f32>(0.0, 0.0);
    }

    var sil_edge = 0.0;
    var crease_edge = 0.0;

    // 1. Grazing-angle compensated depth discontinuity (closer-side-only prevents double lines!)
    let rel_d = abs(d_c - d_n) / max(min(d_c, d_n), 0.25);
    if (d_c <= d_n + 0.025) {
        sil_edge = smoothstep(depth_thresh, depth_thresh * 2.35, rel_d);
    }

    // 2. Instance / Material boundary (closer-side-only!)
    let inst_n = textureLoad(gbuf_instance, n_clamped, 0).r;
    let mk_n = textureLoad(gbuf_mat_kind, n_clamped, 0).xy;
    if ((inst_n != inst_c || mk_n.x != mk_c.x || mk_n.y != mk_c.y) && d_c <= d_n + 0.025) {
        crease_edge = max(crease_edge, 0.80);
    }

    // 3. Convexity-aware normal crease (concave crevices bold 0.75x, sunlit convex delicate 0.32x)
    let n_n = decode_octahedral_normal(textureLoad(gbuf_normal, n_clamped, 0).xy);
    let ndot = dot(n_c, n_n);
    let crease_raw = smoothstep(0.64, 0.20, ndot);
    if (crease_raw > 0.005) {
        let n_uv = (vec2<f32>(n_clamped) + vec2<f32>(0.5)) / max(vec2<f32>(dims), vec2<f32>(1.0));
        let vpos_n = reconstruct_view_pos(n_uv, d_n);
        let is_concave = dot(vpos_n - vpos_c, n_view_c) > 0.002;
        let conv_w = select(mix(0.56, 0.32, smoothstep(0.0, 0.55, ndotl_c)), 0.75, is_concave);
        crease_edge = max(crease_edge, crease_raw * conv_w);
    }

    return vec2<f32>(sil_edge, crease_edge);
}

fn eval_anime_gpen_subpixel(px_f: vec2<f32>, dims: vec2<i32>) -> AnimeEdgeResult {
    let handmade = paint_u.ink_b.y;
    let thickness = clamp(paint_u.ink_b.x, 0.15, 3.0);

    // Subtle sleek G-Pen hand wobble
    let w1 = vec2<f32>(
        value_noise(px_f * 0.032 + vec2<f32>(11.3, 4.7)) - 0.5,
        value_noise(px_f * 0.032 + vec2<f32>(27.1, 19.2)) - 0.5
    );
    let warped = px_f + w1 * 0.85 * handmade;
    let cpx = clamp(vec2<i32>(floor(warped)), vec2<i32>(0), dims - vec2<i32>(1));
    let c_uv = (vec2<f32>(cpx) + vec2<f32>(0.5)) / max(vec2<f32>(dims), vec2<f32>(1.0));

    let d_c = textureLoad(gbuf_depth, cpx, 0).r;
    let is_bg = d_c <= 1e-4 || d_c >= 50000.0;
    let n_c = select(decode_octahedral_normal(textureLoad(gbuf_normal, cpx, 0).xy), vec3<f32>(0.0, 1.0, 0.0), is_bg);
    let inst_c = textureLoad(gbuf_instance, cpx, 0).r;
    let mk_c = textureLoad(gbuf_mat_kind, cpx, 0).xy;

    let view_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let n_view_c = normalize(view_rot * n_c);
    let vpos_c = reconstruct_view_pos(c_uv, select(d_c, 10.0, is_bg));
    let view_ray = select(normalize(-vpos_c), vec3<f32>(0.0, 0.0, 1.0), cam.params.x > 0.5 || is_bg);

    // Grazing-angle depth threshold compensation (eliminates floor/roof zebra stripes!)
    let n_dot_v = max(abs(dot(n_view_c, view_ray)), 0.18);
    let depth_thresh = 0.075 / n_dot_v;

    // Continuous light-driven G-Pen width (thinner on sunlit faces, bolder on shadow/silhouette)
    let sun_dir = normalize(style.sun_relight.xyz);
    let ndotl = select(dot(n_c, sun_dir), 0.0, is_bg);
    let light_pressure = mix(1.25, 0.45, smoothstep(-0.15, 0.65, ndotl));
    let dist_atten = select(1.0 / (1.0 + max(d_c - 6.0, 0.0) * 0.032), 1.0, is_bg);
    let w_px = clamp(thickness * light_pressure * dist_atten, 0.35, 2.25);
    let w_blend = smoothstep(0.95, 1.85, w_px);

    // 1-px Roberts Cross + cardinal 1px neighborhood (crisp subpixel core)
    let r1_a = eval_anime_gpen_pair(cpx, cpx + vec2<i32>( 1,  1), d_c, is_bg, n_c, n_view_c, vpos_c, inst_c, mk_c, depth_thresh, ndotl, dims, w_px);
    let r1_b = eval_anime_gpen_pair(cpx, cpx + vec2<i32>( 1,  0), d_c, is_bg, n_c, n_view_c, vpos_c, inst_c, mk_c, depth_thresh, ndotl, dims, w_px);
    let r1_c = eval_anime_gpen_pair(cpx, cpx + vec2<i32>( 0,  1), d_c, is_bg, n_c, n_view_c, vpos_c, inst_c, mk_c, depth_thresh, ndotl, dims, w_px);
    let r1_d = eval_anime_gpen_pair(cpx, cpx + vec2<i32>(-1,  0), d_c, is_bg, n_c, n_view_c, vpos_c, inst_c, mk_c, depth_thresh, ndotl, dims, w_px);
    let r1_e = eval_anime_gpen_pair(cpx, cpx + vec2<i32>( 0, -1), d_c, is_bg, n_c, n_view_c, vpos_c, inst_c, mk_c, depth_thresh, ndotl, dims, w_px);

    // Also cross-diagonal Roberts tap (1,0)-(0,1) to catch 45-degree diagonal lines cleanly
    let p_r = clamp(cpx + vec2<i32>(1, 0), vec2<i32>(0), dims - vec2<i32>(1));
    let p_d = clamp(cpx + vec2<i32>(0, 1), vec2<i32>(0), dims - vec2<i32>(1));
    let dr = textureLoad(gbuf_depth, p_r, 0).r;
    let dd = textureLoad(gbuf_depth, p_d, 0).r;
    let r_bg = dr <= 1e-4 || dr >= 50000.0;
    let d_bg = dd <= 1e-4 || dd >= 50000.0;
    var roberts_diag_sil = 0.0;
    if (r_bg != d_bg) {
        roberts_diag_sil = 0.72;
    } else if (!r_bg) {
        roberts_diag_sil = smoothstep(depth_thresh, depth_thresh * 2.35, abs(dr - dd) / max(min(dr, dd), 0.25)) * 0.72;
    }

    let r1_sil = max(max(max(r1_a.x, r1_b.x), max(r1_c.x, max(r1_d.x, r1_e.x))), roberts_diag_sil * select(1.0, 0.35, is_bg));
    let r1_cr  = max(max(r1_a.y, r1_b.y), max(r1_c.y, max(r1_d.y, r1_e.y)));

    // 2-px Sobel wide ring (blended smoothly by w_blend -> ZERO integer stair-stepping!)
    var r2_sil = r1_sil;
    var r2_cr = r1_cr;
    if (w_blend > 0.01) {
        let s2_r = eval_anime_gpen_pair(cpx, cpx + vec2<i32>( 2,  0), d_c, is_bg, n_c, n_view_c, vpos_c, inst_c, mk_c, depth_thresh * 1.15, ndotl, dims, w_px);
        let s2_l = eval_anime_gpen_pair(cpx, cpx + vec2<i32>(-2,  0), d_c, is_bg, n_c, n_view_c, vpos_c, inst_c, mk_c, depth_thresh * 1.15, ndotl, dims, w_px);
        let s2_d = eval_anime_gpen_pair(cpx, cpx + vec2<i32>( 0,  2), d_c, is_bg, n_c, n_view_c, vpos_c, inst_c, mk_c, depth_thresh * 1.15, ndotl, dims, w_px);
        let s2_u = eval_anime_gpen_pair(cpx, cpx + vec2<i32>( 0, -2), d_c, is_bg, n_c, n_view_c, vpos_c, inst_c, mk_c, depth_thresh * 1.15, ndotl, dims, w_px);
        r2_sil = max(r2_sil, max(max(s2_r.x, s2_l.x), max(s2_d.x, s2_u.x)));
        r2_cr  = max(r2_cr,  max(max(s2_r.y, s2_l.y), max(s2_d.y, s2_u.y)));
    }

    let sil_edge = mix(r1_sil, r2_sil, w_blend);
    let crease_edge = mix(r1_cr, r2_cr, w_blend);

    let subpx_cov = clamp(w_px * 1.05, 0.35, 1.0);
    let sil_w = sil_edge * mix(0.84, 1.15, clamp(light_pressure, 0.0, 1.25)) * mix(0.72, 1.0, dist_atten) * subpx_cov;
    let crease_w = crease_edge * light_pressure * dist_atten * subpx_cov;
    let raw_edge = max(sil_w, crease_w);

    let nib_pressure = mix(1.0, 0.74 + 0.42 * value_noise(px_f * 0.052 + vec2<f32>(71.0, 13.0)), handmade);
    let sil_ratio = clamp(sil_w / max(raw_edge, 1e-4), 0.0, 1.0);

    // Fetch true foreground gbuf_albedo for authentic Iro-Tore (colored lineart)
    var fg_alb = vec3<f32>(0.25, 0.25, 0.30);
    if (!is_bg) {
        let a_c = textureLoad(gbuf_albedo, cpx, 0);
        fg_alb = clamp(a_c.rgb / max(a_c.a, 0.12), vec3<f32>(0.02), vec3<f32>(1.0));
    } else if (raw_edge > 0.02) {
        // Sky-side AA fringe inherits adjacent foreground object albedo
        let n_offs = array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1));
        for (var i = 0; i < 4; i = i + 1) {
            let sp = clamp(cpx + n_offs[i], vec2<i32>(0), dims - vec2<i32>(1));
            let sd = textureLoad(gbuf_depth, sp, 0).r;
            if (sd > 1e-4 && sd < 50000.0) {
                let a_n = textureLoad(gbuf_albedo, sp, 0);
                fg_alb = clamp(a_n.rgb / max(a_n.a, 0.12), vec3<f32>(0.02), vec3<f32>(1.0));
                break;
            }
        }
    }

    var res: AnimeEdgeResult;
    res.ink_alpha = clamp(raw_edge * nib_pressure, 0.0, 1.0);
    res.sil_ratio = sil_ratio;
    res.fg_albedo = fg_alb;
    return res;
}

@fragment
fn fs_anime_cel(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(paint_color));
    let px_f = in.uv * vec2<f32>(dims);
    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));

    let pc = textureLoad(paint_color, ipx, 0);
    let ph_center = textureLoad(paint_height, ipx, 0); // r=0.0, g=clean_shadow_w, b=term_w, a=alpha/spec
    let paper = sample_paper_layer(px_f, paint_u.impasto_a.w, 3);
    let exp_mult = max(exposure_state[0].x, 1e-4);

    let flags = u32(paint_u.ink_b.z + 0.5);
    let ink_enabled = (flags & 1u) != 0u;
    let frame_enabled = (flags & 4u) != 0u;

    let paper_bg = paint_u.frame_col.rgb * (0.98 + 0.04 * (paper.r - 0.5));
    if (frame_enabled && pc.a < 0.03) {
        return vec4<f32>(paper_bg, 1.0);
    }

    // Clean matte Smooth Anime Bristol base
    let paper_mod = 1.0 + (paper.r - 0.5) * paint_u.impasto_a.z * 0.06;
    var lit_col = max(pc.rgb * paper_mod, vec3<f32>(0.0));

    let d_c = textureLoad(gbuf_depth, ipx, 0).r;
    if (d_c > 1e-4 && d_c < 50000.0) {
        let wn = decode_octahedral_normal(textureLoad(gbuf_normal, ipx, 0).xy);
        let view_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
        let n_view = normalize(view_rot * wn);
        let sun_dir = normalize(style.sun_relight.xyz);
        let sun_view = normalize(view_rot * sun_dir);
        let sun_ndotl = dot(wn, sun_dir);
        let shadow_vis = clamp(textureSampleLevel(direct_hdr, linear_sampler, in.uv, 0.0).a, 0.0, 1.0);

        let pbr_u = textureLoad(gbuf_pbr, ipx, 0);
        let shading_model = pbr_u.a & 0xFu;
        let alb_a = textureLoad(gbuf_albedo, ipx, 0);
        let albedo_clean = clamp(alb_a.rgb / max(alb_a.a, 0.12), vec3<f32>(0.02), vec3<f32>(1.0));

        // 1. Stylized Hard-Edged Anime Specular from gbuf_pbr + direct_hdr.a + gbuf_albedo
        if (shading_model != SHADING_UNLIT) {
            let world_pos = reconstruct_world_pos(in.uv, d_c);
            let view_dir = compute_view_dir(world_pos);
            let rough = f32(pbr_u.r) / 255.0;
            let metal = f32(pbr_u.g) / 255.0;
            let smooth_f = 1.0 - rough;
            let ndoth = max(dot(wn, normalize(sun_dir + view_dir)), 0.0);
            let spec_t = mix(0.992, 0.87, smooth_f * smooth_f);
            let spec_band = smoothstep(spec_t - 0.008, spec_t + 0.008, ndoth)
                * smoothstep(0.25, 0.72, smooth_f)
                * shadow_vis
                * smoothstep(0.02, 0.18, style.sun_color.w);
            let spec_col = mix(style.sun_color.rgb, albedo_clean * 1.4, metal * 0.65);
            let spec_scale = min(style.sun_color.w * exp_mult, 3.0) * 0.35 + 0.45;
            lit_col = lit_col + spec_col * spec_band * (0.45 + 0.55 * metal) * min(spec_scale, 1.35);
        }

        // 2. Normal-Directed Depth-Offset Backlit Rim (Genshin / Guilty Gear)
        if (paint_u.anime_a.z > 0.001) {
            let rim_v = mix(n_view.xy, sun_view.xy, 0.35);
            let rim_len = length(rim_v);
            // View +Y is up, screen pixel +Y is down -> flip Y for pixel offset!
            let rim_dir_px = select(vec2<f32>(0.0, -1.0), vec2<f32>(rim_v.x, -rim_v.y) / rim_len, rim_len > 1e-4);
            let rim_step_px = clamp(3.2 / (1.0 + d_c * 0.04), 1.5, 4.0);
            let off_px = clamp(
                vec2<i32>(round(vec2<f32>(ipx) + rim_dir_px * rim_step_px)),
                vec2<i32>(0),
                dims - vec2<i32>(1)
            );
            let d_off = textureLoad(gbuf_depth, off_px, 0).r;
            let rim_depth_hit = d_off <= 1e-4 || d_off >= 50000.0 || d_off > d_c * 1.12;
            let grazing = 1.0 - clamp(abs(n_view.z), 0.0, 1.0);
            let rim_geo = select(smoothstep(0.74, 0.90, grazing) * 0.65, 1.0, rim_depth_hit);
            let rim_lit = smoothstep(-0.25, 0.35, sun_ndotl) * mix(0.35, 1.0, shadow_vis);
            let rim_step = smoothstep(0.38, 0.52, rim_geo * rim_lit);
            let rim_tint = mix(vec3<f32>(0.85, 0.92, 1.0), style.sun_color.rgb, 0.72);
            lit_col = lit_col + (lit_col * 0.38 + vec3<f32>(0.15)) * rim_tint * rim_step * paint_u.anime_a.z;
        }

        // 3. Clean Decoupled Shadow Hatching driven strictly by ph_center.g (ZERO speckles!)
        if (paint_u.anime_a.w > 0.005) {
            let sh_mask = clamp(ph_center.g, 0.0, 1.0);
            let hatch_zone = smoothstep(0.42, 0.74, sh_mask);
            if (hatch_zone > 0.01) {
                let wobble = (value_noise(px_f * 0.045) - 0.5) * 0.55;
                let diag1 = (px_f.x + px_f.y) * 0.24 + wobble;
                let line1 = 1.0 - smoothstep(0.09, 0.20, abs(fract(diag1) - 0.5));
                let pen_break = smoothstep(0.16, 0.52, value_noise(vec2<f32>((px_f.x - px_f.y) * 0.055, floor(diag1) * 3.7)));
                var hatch = line1 * pen_break * hatch_zone;

                let deep_sh = smoothstep(0.78, 0.95, sh_mask);
                if (deep_sh > 0.01) {
                    let diag2 = (px_f.x - px_f.y) * 0.24 - wobble;
                    let line2 = 1.0 - smoothstep(0.09, 0.20, abs(fract(diag2) - 0.5));
                    hatch = max(hatch, line2 * pen_break * deep_sh * 0.58);
                }

                let hatch_ink = mix(paint_u.ink_a.rgb, lit_col * 0.28, 0.35);
                lit_col = mix(lit_col, hatch_ink, clamp(hatch * paint_u.anime_a.w * 0.48, 0.0, 0.62));
            }
        }
    }

    // 4. Subpixel Anti-Aliased G-Pen Ink Lineart with Authentic Iro-Tore (Colored Lineart)
    if (ink_enabled) {
        let gpen = eval_anime_gpen_subpixel(px_f, dims);
        let ink_a = clamp(gpen.ink_alpha * paint_u.ink_a.w, 0.0, 1.0);
        let sh_tint_n = paint_u.anime_b.xyz / max(luma_rec709(paint_u.anime_b.xyz), 0.15);
        let iro_col = pow(max(gpen.fg_albedo, vec3<f32>(0.02)), vec3<f32>(1.35)) * 0.24 * sh_tint_n;
        let anime_ink_col = mix(iro_col, paint_u.ink_a.rgb, gpen.sil_ratio * 0.55);
        lit_col = mix(lit_col, anime_ink_col, ink_a);
    }

    if (frame_enabled) {
        lit_col = mix(paper_bg, lit_col, clamp(pc.a, 0.0, 1.0));
    }
    return vec4<f32>(max(lit_col, vec3<f32>(0.0)), 1.0);
}
