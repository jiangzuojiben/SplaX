// Prepended with `common/pbr_brdf.wgsl`.
// Unified Lighting / GI / Exposure / Split-Screen / 2x2 Quad Overview DebugView Resolve Pass.

struct StyleUniform {
    splat_params: vec4<f32>,
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
};

struct LightingUniform {
    dir_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
    shadow_flags: vec4<u32>,
    shadow_tint_voxel: vec4<f32>,
    ao_gi_params: vec4<f32>,
    gi_weights: vec4<f32>,
    gi_flags: vec4<u32>,
    cluster_dims: vec4<u32>,
    surfel_bounds: vec4<f32>,
    sky_sh: array<vec4<f32>, 7>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    debug_flags: vec4<u32>,  // x=show_flags, y=override_flags, z=compare_mode, w=quad_preset
    debug_params: vec4<f32>, // x=split_x, y=override_rough, z=override_metal, w=ev_bias
    pcss_params: vec4<f32>,
    dir_cookie_right: vec4<f32>,
    dir_cookie_up: vec4<f32>,
    dir_cookie_offset: vec4<f32>,
    dir_shadow_depth_scale: vec4<f32>,
    surfel_cascades: array<vec4<f32>, 4>,
    surfel_prev_cascades: array<vec4<f32>, 4>,
    surfel_meta: vec4<u32>,
    rc_gi_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> style: StyleUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(5) var src_tex: texture_2d<f32>;
@group(0) @binding(6) var final_tex: texture_2d<f32>;
@group(0) @binding(7) var aux_direct_tex: texture_2d<f32>;
@group(0) @binding(8) var aux_ao_tex: texture_2d<f32>;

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

fn tonemap_reinhard(hdr: vec3<f32>) -> vec3<f32> {
    let c = max(hdr, vec3<f32>(0.0));
    return c / (vec3<f32>(1.0) + c);
}

fn false_color_ev(hdr: vec3<f32>, ev_bias: f32) -> vec3<f32> {
    let lum = max(dot(max(hdr, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5);
    let ev = log2(lum / 0.18) + ev_bias;
    // 6-stop studio false-color exposure meter: -4 -> -2 -> 0 (18% mid-grey) -> +2 -> +4 -> +6
    if (ev <= -4.0) {
        return vec3<f32>(0.14, 0.10, 0.47);
    }
    if (ev <= -2.0) {
        return mix(vec3<f32>(0.14, 0.10, 0.47), vec3<f32>(0.16, 0.57, 0.92), (ev + 4.0) * 0.5);
    }
    if (ev <= 0.0) {
        return mix(vec3<f32>(0.16, 0.57, 0.92), vec3<f32>(0.25, 0.82, 0.41), (ev + 2.0) * 0.5);
    }
    if (ev <= 2.0) {
        return mix(vec3<f32>(0.25, 0.82, 0.41), vec3<f32>(0.96, 0.84, 0.22), ev * 0.5);
    }
    if (ev <= 4.0) {
        return mix(vec3<f32>(0.96, 0.84, 0.22), vec3<f32>(0.96, 0.33, 0.14), (ev - 2.0) * 0.5);
    }
    return mix(vec3<f32>(0.96, 0.33, 0.14), vec3<f32>(1.0, 1.0, 1.0), clamp((ev - 4.0) * 0.5, 0.0, 1.0));
}

fn shading_model_color_ld(sm: u32) -> vec3<f32> {
    if (sm == 0u) { return vec3<f32>(0.72, 0.76, 0.82); }
    if (sm == 1u) { return vec3<f32>(1.00, 0.59, 0.51); }
    if (sm == 2u) { return vec3<f32>(0.33, 0.84, 0.39); }
    if (sm == 3u) { return vec3<f32>(0.33, 0.76, 1.00); }
    if (sm == 4u) { return vec3<f32>(0.86, 0.59, 1.00); }
    if (sm == 5u) { return vec3<f32>(1.00, 0.90, 0.35); }
    return vec3<f32>(0.43, 0.94, 0.86);
}

fn sample_tex_nearest(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(tex, 0));
    let px = clamp(vec2<i32>(floor(uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(tex, px, 0);
}

fn eval_single_debug(uv: vec2<f32>, mode: u32) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_albedo, 0));
    let px = clamp(vec2<i32>(floor(uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    let alb = textureLoad(gbuf_albedo, px, 0);
    let is_fg = alb.a >= 0.08;
    let val = sample_tex_nearest(src_tex, uv);

    // 11..=16 = Smolder & Volumetric Gaussian Diagnostics (render over sky background too!)
    if (mode >= 11u && mode <= 16u) {
        return clamp(val.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    // 39 = Bloom Contribution (renders full-frame over black)
    if (mode == 39u) {
        return tonemap_reinhard(val.rgb * 1.5);
    }
    // 41 = NaN / Inf Detector (inspects full frame!)
    if (mode == 41u) {
        let bad = !(val.r == val.r && val.g == val.g && val.b == val.b)
            || abs(val.r) > 65000.0 || abs(val.g) > 65000.0 || abs(val.b) > 65000.0;
        if (bad) {
            return vec3<f32>(1.0, 0.0, 1.0);
        }
        let lum = dot(tonemap_reinhard(val.rgb), vec3<f32>(0.299, 0.587, 0.114));
        return vec3<f32>(lum * 0.42 + 0.06);
    }
    // 40 = False Color Exposure (EV)
    if (mode == 40u) {
        return false_color_ev(val.rgb, light_u.debug_params.w);
    }
    // 38 = Pre-Tonemap HDR (clamped linear display)
    if (mode == 38u) {
        return clamp(val.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // G-Buffer modes (needed when Split-Screen compares Final vs a G-Buffer view)
    if (mode == 1u || mode == 5u || mode == 6u) {
        return mix(style.bg_ambient.rgb, alb.rgb, clamp(alb.a, 0.0, 1.0));
    }
    if (!is_fg) {
        return vec3<f32>(0.02, 0.02, 0.04);
    }
    if (mode == 2u) {
        let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
        return n * 0.5 + 0.5;
    }
    let pbr = textureLoad(gbuf_pbr, px, 0);
    if (mode == 31u) {
        return clamp(alb.rgb / max(alb.a, 0.12), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (mode == 32u) {
        return vec3<f32>(f32(pbr.r) / 255.0);
    }
    if (mode == 33u) {
        return vec3<f32>(f32(pbr.g) / 255.0);
    }
    if (mode == 34u) {
        return vec3<f32>(f32(pbr.b) / 255.0);
    }
    if (mode == 36u) {
        return shading_model_color_ld(pbr.a & 0xFu);
    }
    if (mode == 37u) {
        let base = alb.rgb / max(alb.a, 0.12);
        let metal = f32(pbr.g) / 255.0;
        let lum = dot(base, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (metal < 0.5) {
            if (lum < 0.02) { return vec3<f32>(0.18, 0.42, 1.0); }
            if (lum > 0.90) { return vec3<f32>(1.0, 0.18, 0.18); }
        }
        return vec3<f32>(clamp(lum * 0.65 + 0.18, 0.12, 0.85));
    }

    // 7 = Shadows (`direct_hdr.a` = sun_shadow_vis)
    if (mode == 7u) {
        return vec3<f32>(clamp(val.a, 0.0, 1.0));
    }
    // 8 = AO (`ao_bent.w` = CombinedAO)
    if (mode == 8u) {
        return vec3<f32>(clamp(val.w, 0.0, 1.0));
    }
    // 28 = Bent Normals (`ao_bent.xyz`)
    if (mode == 28u) {
        let bn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(val.xyz), dot(val.xyz, val.xyz) > 1e-4);
        return bn * 0.5 + 0.5;
    }
    // 21 = CSM Cascades & 22 = Light Complexity (already SDR RGB encoded in `direct_hdr.rgb`)
    if (mode == 21u || mode == 22u) {
        return clamp(val.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 23 = Total Indirect Lighting in Split-Screen: derive directly from (scene_hdr - direct_hdr)
    if (mode == 23u && light_u.debug_flags.z == 1u) {
        let dir_s = sample_tex_nearest(aux_direct_tex, uv);
        return tonemap_reinhard(max(val.rgb - dir_s.rgb, vec3<f32>(0.0)));
    }

    // Direct / Indirect / Sky / VCT / World 3D RC / SSR / LightingOnly / DetailLighting / Emissive -> HDR Reinhard
    return tonemap_reinhard(val.rgb);
}

fn eval_quad_overview(uv: vec2<f32>, preset: u32) -> vec3<f32> {
    // Crisp >=2px center crosshair border (works at both virtual pixel-art and 4K resolutions)
    let fdims = max(vec2<f32>(textureDimensions(final_tex, 0)), vec2<f32>(1.0));
    let half_w = max(0.0025, 1.0 / fdims.x);
    let half_h = max(0.0035, 1.0 / fdims.y);
    if (abs(uv.x - 0.5) <= half_w || abs(uv.y - 0.5) <= half_h) {
        return vec3<f32>(0.85, 0.88, 0.95);
    }
    let right_half = uv.x >= 0.5;
    let bottom_half = uv.y >= 0.5;
    let q_uv = vec2<f32>(
        select(uv.x * 2.0, (uv.x - 0.5) * 2.0, right_half),
        select(uv.y * 2.0, (uv.y - 0.5) * 2.0, bottom_half)
    );
    let dims = vec2<i32>(textureDimensions(gbuf_albedo, 0));
    let px = clamp(vec2<i32>(floor(q_uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    let alb = textureLoad(gbuf_albedo, px, 0);
    let is_fg = alb.a >= 0.08;

    // Preset 1: Material (TL=BaseColor, TR=Normals, BL=Roughness, BR=Metallic)
    if (preset == 1u) {
        if (!is_fg) { return vec3<f32>(0.02, 0.02, 0.04); }
        let pbr = textureLoad(gbuf_pbr, px, 0);
        if (!bottom_half && !right_half) {
            return clamp(alb.rgb / max(alb.a, 0.12), vec3<f32>(0.0), vec3<f32>(1.0));
        }
        if (!bottom_half && right_half) {
            let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
            return n * 0.5 + 0.5;
        }
        if (bottom_half && !right_half) {
            return vec3<f32>(f32(pbr.r) / 255.0);
        }
        return vec3<f32>(f32(pbr.g) / 255.0);
    }

    // TL = Final Composite for Lighting (0) & GI Breakdown (2)
    if (!bottom_half && !right_half) {
        return sample_tex_nearest(final_tex, q_uv).rgb;
    }

    if (!is_fg) {
        return vec3<f32>(0.02, 0.02, 0.04);
    }
    let dir_s = sample_tex_nearest(aux_direct_tex, q_uv);
    let hdr_s = sample_tex_nearest(src_tex, q_uv);
    let ao_s = sample_tex_nearest(aux_ao_tex, q_uv);

    if (preset == 0u) {
        // Lighting: TR = Direct, BL = Indirect (scene_hdr - direct_hdr), BR = Hybrid AO
        if (!bottom_half && right_half) {
            return tonemap_reinhard(dir_s.rgb);
        }
        if (bottom_half && !right_half) {
            return tonemap_reinhard(max(hdr_s.rgb - dir_s.rgb, vec3<f32>(0.0)));
        }
        return vec3<f32>(clamp(ao_s.w, 0.0, 1.0));
    }

    // Preset 2: GI Breakdown (TR = Shadows, BL = Indirect, BR = Bent Normals)
    if (!bottom_half && right_half) {
        return vec3<f32>(clamp(dir_s.a, 0.0, 1.0));
    }
    if (bottom_half && !right_half) {
        return tonemap_reinhard(max(hdr_s.rgb - dir_s.rgb, vec3<f32>(0.0)));
    }
    let bn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(ao_s.xyz), dot(ao_s.xyz, ao_s.xyz) > 1e-4);
    return bn * 0.5 + 0.5;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let compare_mode = light_u.debug_flags.z;
    if (compare_mode == 2u) {
        return vec4<f32>(eval_quad_overview(in.uv, light_u.debug_flags.w), 1.0);
    }

    let mode = style.counts_debug.z;
    if (compare_mode == 1u) {
        let split_x = clamp(light_u.debug_params.x, 0.05, 0.95);
        let fdims = max(vec2<f32>(textureDimensions(final_tex, 0)), vec2<f32>(1.0));
        let half_w = max(0.002, 1.0 / fdims.x);
        if (abs(in.uv.x - split_x) <= half_w) {
            return vec4<f32>(0.95, 0.97, 1.0, 1.0);
        }
        if (in.uv.x < split_x) {
            return vec4<f32>(sample_tex_nearest(final_tex, in.uv).rgb, 1.0);
        }
        return vec4<f32>(eval_single_debug(in.uv, mode), 1.0);
    }

    return vec4<f32>(eval_single_debug(in.uv, mode), 1.0);
}
