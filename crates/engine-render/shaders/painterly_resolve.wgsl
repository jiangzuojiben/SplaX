// Painterly Pass 4: Impasto Height-Field Relief Lighting + Cold-Press Paper + Handmade Ink Outlines + Gallery Frame.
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
    brush_a: vec4<f32>,   // x=brush_size, y=brush_length, z=brush_thinness, w=brush_roundness
    brush_b: vec4<f32>,   // x=brush_bend, y=brush_softness, z=bristle_density, w=grain_strength
    brush_c: vec4<f32>,   // x=streak_length, y=edge_paint_load, z=paint_opacity, w=saturation_boost
    flow_a: vec4<f32>,    // x=hue_variation, y=value_variation, z=flow_align_strength, w=depth_influence
    flow_b: vec4<f32>,    // x=detail_influence, y=min_size_mult, z=max_size_mult, w=depth_adaptive_enabled
    impasto_a: vec4<f32>, // x=relief_strength, y=impasto_specular, z=paper_strength, w=paper_scale
    impasto_b: vec4<f32>, // x=light_offset_x, y=light_offset_y, z=light_height, w=frame_margin_px
    ink_a: vec4<f32>,     // xyz=ink_outline_color_linear, w=ink_outline_opacity
    ink_b: vec4<f32>,     // x=ink_outline_thickness, y=ink_outline_handmade, z=flags, w=0.0
    frame_col: vec4<f32>, // xyz=frame_color_linear, w=0.0
    history_a: vec4<f32>, // x=history_retention, y=motion_repaint_thresh, z=mixbox_blend, w=relief_light_mode
    relief_point: vec4<f32>, // x=point_u, y=point_v, z=history_valid, w=camera_reproject
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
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

// Combined paint + canvas-paper height field (paper tooth damped up to 75% under thick paint, matching painting9!)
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

    // Multi-frequency screen-stable hand-wobble coordinate warp
    let w1 = vec2<f32>(
        value_noise(px_f * 0.032 + vec2<f32>(11.3, 4.7)) - 0.5,
        value_noise(px_f * 0.032 + vec2<f32>(27.1, 19.2)) - 0.5
    );
    let w2 = vec2<f32>(
        value_noise(px_f * 0.11 + vec2<f32>(5.2, 31.8)) - 0.5,
        value_noise(px_f * 0.11 + vec2<f32>(43.9, 8.4)) - 0.5
    );
    let warped = px_f + (w1 * 3.0 + w2 * 1.1) * handmade;
    let cpx = clamp(vec2<i32>(floor(warped)), vec2<i32>(0), dims - vec2<i32>(1));
    let step_i = max(1, i32(round(thickness * 1.45)));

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
            edge_strength = max(edge_strength, 1.0);
            continue;
        }
        if (is_bg) {
            continue;
        }
        let k_n = textureLoad(gbuf_mat_kind, np, 0).y;
        if (k_n != k_c && d_n < d_c + 0.05) {
            edge_strength = max(edge_strength, 0.85);
        }
        let rel_d = abs(d_c - d_n) / max(min(d_c, d_n), 0.2);
        edge_strength = max(edge_strength, smoothstep(0.06, 0.22, rel_d));

        let n_n = decode_octahedral_normal(textureLoad(gbuf_normal, np, 0).xy);
        let ndot = dot(n_c, n_n);
        edge_strength = max(edge_strength, smoothstep(0.65, 0.20, ndot) * 0.72);
    }

    // Hand pressure modulation & natural dry-ink breakup
    let pressure = mix(1.0, 0.55 + 0.65 * value_noise(px_f * 0.045 + vec2<f32>(71.0, 13.0)), handmade);
    let breakup = mix(1.0, smoothstep(0.18, 0.55, value_noise(px_f * 0.18 + vec2<f32>(3.7, 92.1))), handmade * 0.65);
    return clamp(edge_strength * pressure * breakup, 0.0, 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(paint_color));
    let px_f = in.uv * vec2<f32>(dims);
    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));

    let pc = textureLoad(paint_color, ipx, 0);
    let ph_center = textureLoad(paint_height, ipx, 0);
    let paper_center = sample_paper(ipx, paint_u.impasto_a.w);

    let flags = u32(paint_u.ink_b.z + 0.5);
    let ink_enabled = (flags & 1u) != 0u;
    let ink_over_paint = (flags & 2u) != 0u;
    let frame_enabled = (flags & 4u) != 0u;

    // Warm gallery rag-paper margin (unlit bare paper where no paint landed)
    let paper_bg = paint_u.frame_col.rgb * (0.965 + 0.065 * (paper_center - 0.5));
    if (frame_enabled && pc.a < 0.03) {
        return vec4<f32>(paper_bg, 1.0);
    }

    // 1. 3x3 Sobel Height-Field Normal for Impasto Relief Lighting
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

    // 2. View-space relief light linked to scene Sun OR movable 2D Point Relief Light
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
    let relief_presence = clamp(paint_u.impasto_a.x * 1.15 + paint_u.impasto_a.z * 0.45, 0.0, 1.0);
    // Centered near 0.96 so PBR midtones stay saturated while paint ridges pop with subtle light & micro-shadow
    let diff_mod = mix(1.0, 0.68 + 0.52 * ndotl, relief_presence);
    // Physical normalized Blinn-Phong + Fresnel (F0=0.04) clearcoat varnish specular
    let noh = max(dot(n_impasto, h_dir), 0.0);
    let voh = max(dot(v_dir, h_dir), 0.0);
    let fresnel_cc = 0.04 + 0.96 * pow(1.0 - voh, 5.0);
    let varnish_mask = clamp(paint_u.impasto_a.y, 0.0, 2.0) * clamp(ph_center.r * 1.25, 0.0, 1.0);
    let spec_norm = (28.0 + 8.0) / (8.0 * PI);
    let spec_term = spec_norm * pow(noh, 28.0) * fresnel_cc * ndotl * varnish_mask;
    let coat_atten = 1.0 - clamp(fresnel_cc * clamp(varnish_mask, 0.0, 1.0), 0.0, 0.5);

    var lit_col = max(pc.rgb * diff_mod * coat_atten + style.sun_color.rgb * style.sun_color.w * spec_term, vec3<f32>(0.0));

    // 3. Optional Handmade Wobbly Ink Outlines
    if (ink_enabled) {
        let ink_m = eval_handmade_ink_outline(px_f, dims);
        let paint_atten = select(1.0 - clamp(ph_center.r * 0.65, 0.0, 0.75), 1.0, ink_over_paint);
        let ink_a = clamp(ink_m * paint_u.ink_a.w * paint_atten, 0.0, 1.0);
        lit_col = mix(lit_col, paint_u.ink_a.rgb, ink_a);
    }

    // 4. Composite spilled strokes cleanly over gallery rag paper when frame is enabled
    if (frame_enabled) {
        lit_col = mix(paper_bg, lit_col, clamp(pc.a, 0.0, 1.0));
    }

    return vec4<f32>(lit_col, 1.0);
}
