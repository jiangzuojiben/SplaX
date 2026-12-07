// Prepended with `common/pbr_brdf.wgsl`.
// Multi-Tier Indirect GI & Reflections Composite -> `scene_hdr` (Rgba16Float).
// Implements:
// - Tier 1: UE 5.9 Sky L2 SH Diffuse + Roughness-Blurred Procedural Sky Specular IBL
// - Tier 2 (D2): 3DGS Surfel Radiance Volume 5-Cone Deterministic Voxel Cone Tracing (Diffuse + Glossy Specular)
// - Tier 3: Virtual Hi-Z SSGI (4 static blue-noise rays, Karis luminance clamp, outline_group edge-stopped)
//           + Virtual Hi-Z SSR (fallback chain: SSR -> VCT Specular -> Sky Specular IBL)
// - Multi-Bounce AO (`ao_multi_bounce`) + BentNormal diffuse lookup + artistic `shadow_tint`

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

struct LightingUniform {
    dir_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
    shadow_flags: vec4<u32>,
    shadow_tint_voxel: vec4<f32>,
    ao_gi_params: vec4<f32>,
    gi_weights: vec4<f32>, // x = surfel_gi, y = ssgi, z = ssr, w = sky_intensity
    gi_flags: vec4<u32>,   // x = ao_enabled, y = gi_tier (0=Sky,1=SurfelVct,2=Full)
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
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> light_u: LightingUniform;
@group(0) @binding(3) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(4) var direct_hdr: texture_2d<f32>;
@group(0) @binding(5) var ao_bent_tex: texture_2d<f32>;
@group(0) @binding(6) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(7) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(8) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(9) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(10) var gbuf_mat_kind: texture_2d<u32>;
@group(0) @binding(11) var hiz_depth: texture_2d<f32>;
@group(0) @binding(12) var surfel_vol: texture_3d<f32>;
@group(0) @binding(13) var linear_sampler: sampler;
@group(0) @binding(14) var blue_noise: texture_2d<f32>;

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

fn reconstruct_world_pos_gi(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let is_ortho = cam.params.x > 0.5;
    var view_p: vec3<f32>;
    if (is_ortho) {
        view_p = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -linear_depth);
    } else {
        view_p = vec3<f32>((ndc_x * 0.5 * vw / fx) * linear_depth, (ndc_y * 0.5 * vh / fy) * linear_depth, -linear_depth);
    }
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t = cam.view[3].xyz;
    return transpose(r) * (view_p - t);
}

fn compute_view_dir_gi(world_pos: vec3<f32>) -> vec3<f32> {
    if (cam.params.x > 0.5) {
        return normalize(vec3<f32>(cam.view[0].z, cam.view[1].z, cam.view[2].z));
    }
    return normalize(cam.eye_time.xyz - world_pos);
}

fn build_onb_gi(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

// UE 5.9 Sloan L2 SH Sky Diffuse Irradiance (SHCommon.ush)
fn eval_sky_sh_diffuse(n: vec3<f32>) -> vec3<f32> {
    let n4 = vec4<f32>(n, 1.0);
    var rgb = vec3<f32>(
        dot(light_u.sky_sh[0], n4),
        dot(light_u.sky_sh[1], n4),
        dot(light_u.sky_sh[2], n4)
    );
    let vb = n.xyzz * n.yzzx;
    rgb = rgb + vec3<f32>(
        dot(light_u.sky_sh[3], vb),
        dot(light_u.sky_sh[4], vb),
        dot(light_u.sky_sh[5], vb)
    );
    let vc = n.x * n.x - n.y * n.y;
    rgb = rgb + light_u.sky_sh[6].rgb * vc;
    return max(rgb, vec3<f32>(0.0));
}

// Procedural Split-Sum Sky Specular Radiance (roughness-convolved zenith/horizon/ground + sun lobe)
fn eval_sky_specular(r_dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky_i = light_u.sky_zenith.w;
    if (sky_i <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let y = clamp(r_dir.y, -1.0, 1.0);
    let blur = clamp(roughness * roughness, 0.0, 1.0);
    let y_blur = mix(y, y * 0.5, blur);

    var col: vec3<f32>;
    if (y_blur >= 0.0) {
        col = mix(light_u.sky_horizon.rgb, light_u.sky_zenith.rgb, pow(y_blur, mix(0.55, 0.9, blur)));
    } else {
        col = mix(light_u.sky_horizon.rgb, light_u.sky_ground.rgb, pow(-y_blur, mix(0.65, 0.9, blur)));
    }

    if (light_u.sky_horizon.w > 0.5) {
        let sun_dir = normalize(style.sun_relight.xyz);
        let cos_s = max(dot(r_dir, sun_dir), 0.0);
        let sun_exp = mix(48.0, 4.0, roughness);
        let sun_gain = mix(0.55, 0.08, roughness);
        col = col + style.sun_color.rgb * (pow(cos_s, sun_exp) * sun_gain);
    }
    return col * sky_i;
}

// D2: Single Voxel Cone Trace step on 4-mip 32^3 Surfel Radiance Volume
fn trace_surfel_cone(origin: vec3<f32>, dir: vec3<f32>, aperture: f32, max_steps: i32) -> vec4<f32> {
    let grid_min = light_u.surfel_bounds.xyz;
    let grid_size = max(light_u.surfel_bounds.w, 1.0);
    let voxel_sz = grid_size / 32.0;

    var accum_rad = vec3<f32>(0.0);
    var accum_alpha = 0.0;
    var dist = voxel_sz * 1.45;

    for (var s = 0; s < max_steps; s = s + 1) {
        if (accum_alpha > 0.92) {
            break;
        }
        let sp = origin + dir * dist;
        let uvw = (sp - grid_min) / grid_size;
        if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) {
            break;
        }
        let diam = max(2.0 * dist * aperture, voxel_sz);
        let mip = clamp(log2(diam / voxel_sz), 0.0, 3.0);
        let sample_v = textureSampleLevel(surfel_vol, linear_sampler, uvw, mip);
        let a = clamp(sample_v.a, 0.0, 1.0);
        let w = (1.0 - accum_alpha) * a;
        accum_rad = accum_rad + sample_v.rgb * w;
        accum_alpha = accum_alpha + w;
        dist = dist + max(diam * 0.65, voxel_sz * 0.9);
    }
    return vec4<f32>(accum_rad, accum_alpha);
}

// Karis luminance energy clamp (UE 5.9 SSRTRayCast.ush) to prevent single-pixel fireflies
fn karis_clamp(rad: vec3<f32>, max_lum: f32) -> vec3<f32> {
    let lum = dot(rad, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (lum <= max_lum) {
        return rad;
    }
    return rad * (max_lum / max(lum, 1e-4));
}

// Tier 3 Virtual Hi-Z Raymarch (works in BOTH Orthographic & Perspective!)
fn trace_virtual_hiz_ray(
    world_origin: vec3<f32>,
    world_dir: vec3<f32>,
    max_dist: f32,
    steps: i32,
    jitter: f32,
    dims: vec2<i32>,
    start_px: vec2<i32>
) -> vec4<f32> {
    let step_len = max_dist / f32(steps);
    let thickness = max(step_len * 1.45, 0.14);

    for (var i = 1; i <= steps; i = i + 1) {
        let t = (f32(i) - 0.4 + jitter * 0.5) * step_len;
        let sp_w = world_origin + world_dir * t;
        let sp_v = cam.view * vec4<f32>(sp_w, 1.0);
        let ray_d = -sp_v.z;
        if (ray_d <= cam.params.y || ray_d >= cam.params.z) {
            break;
        }
        let clip = cam.proj * sp_v;
        if (abs(clip.w) < 1e-5) {
            break;
        }
        let ndc = clip.xyz / clip.w;
        let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (suv.x < 0.01 || suv.x > 0.99 || suv.y < 0.01 || suv.y > 0.99) {
            break;
        }
        let spx = clamp(vec2<i32>(floor(suv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
        if (abs(spx.x - start_px.x) <= 1 && abs(spx.y - start_px.y) <= 1) {
            continue;
        }
        let hiz = textureLoad(hiz_depth, spx, 0).rg;
        let scene_d = hiz.x;
        if (scene_d >= 900.0) {
            continue;
        }
        let diff = ray_d - scene_d;
        if (diff > 0.02 && diff < thickness) {
            let hit_rad = textureLoad(direct_hdr, spx, 0).rgb;
            let edge_fade = clamp(min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)) * 10.0, 0.0, 1.0);
            let dist_fade = clamp(1.0 - (t / max_dist), 0.0, 1.0);
            return vec4<f32>(karis_clamp(hit_rad, 4.0), edge_fade * dist_fade);
        }
    }
    return vec4<f32>(0.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_albedo));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));

    let alb_a = textureLoad(gbuf_albedo, px, 0);
    let direct_s = textureLoad(direct_hdr, px, 0);
    let debug_mode = style.counts_debug.z;

    let is_indirect_subview = (debug_mode == 9u || debug_mode == 10u
        || (debug_mode >= 23u && debug_mode <= 27u));
    if (alb_a.a < 0.08) {
        if (is_indirect_subview) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        return vec4<f32>(direct_s.rgb, 0.0);
    }

    let show_mask = light_u.debug_flags.x;
    let ovr_mask = light_u.debug_flags.y;
    let show_sky = (show_mask & 4u) != 0u;
    let show_vct = (show_mask & 8u) != 0u;
    let show_ssgi = (show_mask & 16u) != 0u;
    let show_ssr = (show_mask & 32u) != 0u;
    let show_ao = (show_mask & 64u) != 0u;
    let show_emissive = (show_mask & 128u) != 0u;

    let is_clay = debug_mode == 17u;
    let is_lighting_only = debug_mode == 29u;
    let is_detail_lighting = debug_mode == 30u;
    let force_neutral_albedo = is_detail_lighting || ((ovr_mask & 1u) != 0u);

    let pbr_u = textureLoad(gbuf_pbr, px, 0);
    let mat_kind = textureLoad(gbuf_mat_kind, px, 0).xy;
    let raw_shading_model = pbr_u.a & 0xFu;
    let shading_model = select(raw_shading_model, SHADING_DEFAULT_LIT, is_clay || is_lighting_only || is_detail_lighting);

    let mat_len = arrayLength(&materials);
    let mat_id = select(0u, mat_kind.x, mat_kind.x < mat_len);
    var mat = materials[mat_id];
    if (mat_kind.x == MAT_ID_NEUTRAL_SURFACE) {
        mat = neutral_default_material();
    }
    let raw_emissive = select(vec3<f32>(0.0), mat.emissive_sss.xyz, show_emissive);
    let emissive = select(raw_emissive, raw_emissive * 0.35, is_clay);

    if (!is_clay && !is_lighting_only && !is_detail_lighting && shading_model == SHADING_UNLIT) {
        if (is_indirect_subview) {
            return vec4<f32>(0.0, 0.0, 0.0, alb_a.a);
        }
        return vec4<f32>(direct_s.rgb, alb_a.a);
    }

    let raw_albedo = alb_a.rgb / max(alb_a.a, 0.12);
    var albedo = raw_albedo;
    if (is_clay) {
        albedo = vec3<f32>(0.55, 0.55, 0.55);
    } else if (is_lighting_only) {
        albedo = vec3<f32>(0.50, 0.50, 0.50);
    } else if (force_neutral_albedo) {
        albedo = vec3<f32>(0.18, 0.18, 0.18);
    }

    let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
    let depth = textureLoad(gbuf_depth, px, 0).r;
    var rough = select(f32(pbr_u.r) / 255.0, 0.72, is_clay || is_lighting_only);
    var metal = select(f32(pbr_u.g) / 255.0, 0.0, is_clay || is_lighting_only);
    if ((ovr_mask & 2u) != 0u) {
        rough = light_u.debug_params.y;
    }
    if ((ovr_mask & 4u) != 0u) {
        metal = light_u.debug_params.z;
    }
    let mat_ao = f32(pbr_u.b) / 255.0;

    let ao_bent = textureLoad(ao_bent_tex, px, 0);
    let combined_ao = select(1.0, clamp(mat_ao * ao_bent.w, 0.05, 1.0), show_ao);
    let bent_n = select(n, normalize(ao_bent.xyz), show_ao && dot(ao_bent.xyz, ao_bent.xyz) > 1e-4);

    let px_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let world_pos = reconstruct_world_pos_gi(px_uv, depth);
    let v = compute_view_dir_gi(world_pos);
    let surf = build_surface_pbr(albedo, rough, metal, combined_ao, shading_model, mat);
    let NoV = clamp(abs(dot(n, v)) + 1e-5, 1e-5, 1.0);
    let r_vec = reflect(-v, n);

    let gi_tier = light_u.gi_flags.y; // 0 = SkyOnly, 1 = SurfelVct, 2 = Full (SurfelVct + SSGI + SSR)

    // ─── Tier 1: Sky L2 SH Diffuse + Roughness-Blurred Sky Specular IBL ────────
    // Both `sky_sh` and `eval_sky_specular` already scale once by `sky_zenith.w` (`eff_sky_intensity`).
    let sky_diff = select(vec3<f32>(0.0), eval_sky_sh_diffuse(bent_n), show_sky);
    let sky_spec = select(vec3<f32>(0.0), eval_sky_specular(r_vec, surf.roughness), show_sky);

    var indirect_diff = sky_diff;
    var indirect_spec = sky_spec;
    var vct_only_col = vec3<f32>(0.0);
    var ssgi_only_col = vec3<f32>(0.0);
    var ssr_only_col = vec3<f32>(0.0);

    // ─── Tier 2 (D2): 3DGS Surfel-Injected 5-Cone Deterministic Voxel Cone Tracing ──
    if (show_vct && gi_tier >= 1u && light_u.gi_weights.x > 0.001) {
        let onb = build_onb_gi(n);
        let voxel_sz = max(light_u.surfel_bounds.w, 1.0) / 32.0;
        let cone_origin = world_pos + n * (voxel_sz * 0.95);

        let d0 = n;
        let d1 = normalize(n * 0.5 + onb[0] * 0.866);
        let d2 = normalize(n * 0.5 - onb[0] * 0.866);
        let d3 = normalize(n * 0.5 + onb[1] * 0.866);
        let d4 = normalize(n * 0.5 - onb[1] * 0.866);

        let c0 = trace_surfel_cone(cone_origin, d0, 0.577, 5);
        let c1 = trace_surfel_cone(cone_origin, d1, 0.577, 4);
        let c2 = trace_surfel_cone(cone_origin, d2, 0.577, 4);
        let c3 = trace_surfel_cone(cone_origin, d3, 0.577, 4);
        let c4 = trace_surfel_cone(cone_origin, d4, 0.577, 4);

        let vct_diff = (c0.rgb * 0.28 + (c1.rgb + c2.rgb + c3.rgb + c4.rgb) * 0.18) * light_u.gi_weights.x;
        let vct_occ = clamp(c0.a * 0.28 + (c1.a + c2.a + c3.a + c4.a) * 0.18, 0.0, 1.0);
        indirect_diff = sky_diff * (1.0 - vct_occ * 0.65) + vct_diff;

        // Glossy VCT Specular Cone
        let spec_aperture = clamp(mix(0.08, 0.65, surf.roughness * surf.roughness), 0.08, 0.65);
        let vct_spec_c = trace_surfel_cone(cone_origin, r_vec, spec_aperture, 6);
        let vct_spec = vct_spec_c.rgb * light_u.gi_weights.x;
        indirect_spec = mix(sky_spec, vct_spec, clamp(vct_spec_c.a, 0.0, 0.92));
        vct_only_col = vct_diff + vct_spec * clamp(vct_spec_c.a, 0.0, 0.92) * 0.35;
    }

    // ─── Tier 3: Virtual Hi-Z SSGI + Hi-Z SSR (Fallback: SSR -> VCT Spec -> Sky IBL) ──
    if (gi_tier >= 2u) {
        let bn = textureLoad(blue_noise, px & vec2<i32>(63), 0).r;
        let onb = build_onb_gi(n);

        // SSGI: 4 deterministic blue-noise cosine-weighted hemisphere rays (short-range color bleed)
        if (show_ssgi && light_u.gi_weights.y > 0.001) {
            var ssgi_sum = vec3<f32>(0.0);
            var ssgi_w = 0.0;
            let ssgi_max_dist = clamp(light_u.surfel_bounds.w * 0.22, 1.2, 4.5);
            for (var r_i = 0; r_i < 4; r_i = r_i + 1) {
                let phi = (bn + f32(r_i) * 0.25) * 6.2831853;
                let ray_d = normalize(n * 0.62 + (onb[0] * cos(phi) + onb[1] * sin(phi)) * 0.785);
                let hit = trace_virtual_hiz_ray(world_pos + n * 0.03, ray_d, ssgi_max_dist, 6, bn, dims, px);
                ssgi_sum = ssgi_sum + hit.rgb * hit.a;
                ssgi_w = ssgi_w + hit.a;
            }
            let ssgi_rad = (ssgi_sum * 0.25) * light_u.gi_weights.y;
            let ssgi_conf = clamp(ssgi_w * 0.25, 0.0, 0.65);
            indirect_diff = mix(indirect_diff, indirect_diff * 0.6 + ssgi_rad, ssgi_conf);
            ssgi_only_col = ssgi_rad;
        }

        // SSR: Virtual Hi-Z reflection raymarch for smooth/metallic/clearcoat surfaces
        let eff_rough = select(surf.roughness, min(surf.roughness, surf.clear_coat_roughness), surf.shading_model == SHADING_CLEAR_COAT);
        if (show_ssr && light_u.gi_weights.z > 0.001 && eff_rough < 0.72) {
            let ssr_max_dist = clamp(light_u.surfel_bounds.w * 0.45, 2.5, 10.0);
            let ssr_hit = trace_virtual_hiz_ray(world_pos + n * 0.03, r_vec, ssr_max_dist, 12, bn, dims, px);
            let rough_fade = clamp(1.0 - (eff_rough / 0.72), 0.0, 1.0);
            let ssr_blend = clamp(ssr_hit.a * rough_fade * light_u.gi_weights.z, 0.0, 0.95);
            indirect_spec = mix(indirect_spec, ssr_hit.rgb, ssr_blend);
            ssr_only_col = ssr_hit.rgb * ssr_blend;
        }
    }

    // UE 5.9 Multi-Bounce AO & Split-Sum Specular EnvBRDF with Turquin multiscatter energy conservation
    let env_brdf = env_brdf_approx(surf.f0, surf.roughness, NoV);
    let energy = compute_energy_conservation(surf.f0, surf.f90, surf.roughness, NoV);
    let ao_mb = ao_multi_bounce(surf.base_color, combined_ao);
    let spec_occ = clamp(pow(NoV + combined_ao, surf.roughness * surf.roughness) - 1.0 + combined_ao, 0.0, 1.0);

    // Subtle artistic shadow-tint modulation in shadowed areas (preserves pixel-art warmth/coolness!)
    let shadow_tint = mix(light_u.shadow_tint_voxel.rgb, vec3<f32>(1.0), clamp(direct_s.a * 0.55 + 0.45, 0.0, 1.0));
    let final_ind_diff = indirect_diff * surf.diffuse_color * energy.diffuse_preserve * ao_mb * shadow_tint;

    var final_ind_spec = indirect_spec * env_brdf * energy.w_multiscatter * spec_occ;
    if (surf.shading_model == SHADING_CLEAR_COAT && surf.clear_coat > 0.01) {
        let cc_brdf = env_brdf_approx(vec3<f32>(0.04), surf.clear_coat_roughness, NoV);
        final_ind_spec = final_ind_spec + indirect_spec * cc_brdf * (surf.clear_coat * spec_occ);
    }

    if (debug_mode == 9u) {
        return vec4<f32>(max(indirect_diff * ao_mb, vec3<f32>(0.0)), alb_a.a);
    }
    if (debug_mode == 10u) {
        return vec4<f32>(max(indirect_spec * spec_occ, vec3<f32>(0.0)), alb_a.a);
    }
    if (debug_mode == 23u) {
        return vec4<f32>(max(final_ind_diff + final_ind_spec, vec3<f32>(0.0)), alb_a.a);
    }
    if (debug_mode == 24u) {
        return vec4<f32>(max(sky_diff * ao_mb + sky_spec * env_brdf * spec_occ, vec3<f32>(0.0)), alb_a.a);
    }
    if (debug_mode == 25u) {
        return vec4<f32>(max(vct_only_col, vec3<f32>(0.0)), alb_a.a);
    }
    if (debug_mode == 26u) {
        return vec4<f32>(max(ssgi_only_col, vec3<f32>(0.0)), alb_a.a);
    }
    if (debug_mode == 27u) {
        return vec4<f32>(max(ssr_only_col, vec3<f32>(0.0)), alb_a.a);
    }

    let direct_only = max(direct_s.rgb - emissive, vec3<f32>(0.0));
    let pbr_lit = direct_only + final_ind_diff + final_ind_spec;
    if (is_lighting_only || is_detail_lighting) {
        return vec4<f32>(max(pbr_lit, vec3<f32>(0.0)), alb_a.a);
    }
    let relight_w = select(style.sun_relight.w, 1.0, is_clay);
    let final_hdr = mix(albedo, pbr_lit, relight_w) + emissive;
    return vec4<f32>(max(final_hdr, vec3<f32>(0.0)), alb_a.a);
}
