// Prepended with `common/pbr_brdf.wgsl` + ... + `common/world_rc.wgsl`.
// Option 2B Multi-Tier Indirect GI & Reflections Composite -> `scene_hdr` (Rgba16Float).
// Implements:
// - Tier 0: 2DGS Deterministic Screen-Space Contact AO/GI (`ssilvb_contact.wgsl`, `< 1.5 m`)
// - Tier 1: 4-Level Camera-Centered Sparse Rolling Clipmap World RC (Geomerics L1 SH + Chebyshev depth moments)
// - Tier 2: Far-Field `mac64` World RC (`256 m ~ 3 km+`) + UE 5.9 Sky L2 SH / HDRI Octahedral PMREM
// - Reflections: Hi-Z SSR -> Cluster-BVH RT Glossy -> Directional World RC / HDRI PMREM
// Strictly 14/16 Sampled Textures (retired `surfel_vol` + dead 5-cone VCT for full VGPR occupancy).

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
    gi_weights: vec4<f32>, // x = surfel_gi, y = reserved, z = ssr, w = sky_intensity
    gi_flags: vec4<u32>,   // x = ao_enabled, y = gi_tier (0=Sky,1=SurfelVct,2=WorldRcVctSsr)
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
@group(0) @binding(13) var linear_sampler: sampler;
@group(0) @binding(14) var blue_noise: texture_2d<f32>;
@group(0) @binding(15) var wrc_clipmap_sh: texture_3d<f32>;
@group(0) @binding(16) var<storage, read> wrc_indirection: array<u32>;
@group(0) @binding(17) var<storage, read> wrc_probe_sh: array<vec4<f32>>;
@group(0) @binding(18) var<uniform> wrc_u: WorldRcUniform;
@group(0) @binding(20) var gbuf_shade_normal: texture_2d<f32>;
@group(0) @binding(21) var env_pmrem_tex: texture_2d<f32>;
@group(0) @binding(22) var rt_glossy_tex: texture_2d<f32>;
@group(0) @binding(23) var ssil_rad_tex: texture_2d<f32>; // 14/16 Sampled Textures!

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
    let is_ortho = cam.params.x > 0.5;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
    let ndc_x = (uv.x * 2.0 - 1.0) - jit_ndc.x;
    let ndc_y = (1.0 - uv.y * 2.0) - jit_ndc.y;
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

fn oct_encode_env_uv(n_in: vec3<f32>) -> vec2<f32> {
    let n = normalize(n_in);
    var p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.z <= 0.0) {
        let s = vec2<f32>(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
        p = (vec2<f32>(1.0) - abs(p.yx)) * s;
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

// Split-Sum Sky / HDRI Octahedral PMREM Specular Radiance
fn eval_sky_specular(r_dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky_i = light_u.sky_zenith.w;
    if (sky_i <= 1e-4) {
        return vec3<f32>(0.0);
    }
    // P0: Active HDRI Octahedral PMREM IBL (`gi_weights.y = env_hdri_active_intensity > 0`)
    if (light_u.gi_weights.y > 1e-4) {
        let yaw = light_u.rc_gi_params.w;
        let cy = cos(yaw);
        let sy = sin(yaw);
        let env_d = vec3<f32>(
            r_dir.x * cy - r_dir.z * sy,
            r_dir.y,
            r_dir.x * sy + r_dir.z * cy
        );
        let oct_uv = oct_encode_env_uv(env_d);
        let mip = clamp(roughness, 0.0, 1.0) * 5.0;
        let hdri_col = textureSampleLevel(env_pmrem_tex, linear_sampler, oct_uv, mip).rgb;
        return max(hdri_col, vec3<f32>(0.0)) * (sky_i * light_u.gi_weights.y);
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

// Karis luminance energy clamp (UE 5.9 SSRTRayCast.ush) to prevent single-pixel fireflies
fn karis_clamp(rad: vec3<f32>, max_lum: f32) -> vec3<f32> {
    let lum = dot(rad, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (lum <= max_lum) {
        return rad;
    }
    return rad * (max_lum / max(lum, 1e-4));
}

struct WorldRcSample {
    sh: GeomericsL1,
    diff_rad: vec3<f32>,
    sky_t: f32,
    cov: f32,
};

// Sample a single sparse rolling clipmap level `lvl` (0..3) with front-hemisphere normal weighting
// AND Chebyshev depth-moment visibility weighting (`mean_d = sh1.w`, `mean_d^2 = sh2.w`) for thin-wall anti-leak.
fn sample_sparse_clipmap_level(
    lvl: u32,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>
) -> GeomericsL1 {
    let bounds = wrc_u.clip_bounds[lvl];
    let orig = wrc_u.clip_origin[lvl].xyz;
    let s = max(bounds.w / f32(WRC_CLIPMAP_DIM), 1e-4);
    let p_q = world_pos + 0.35 * s * n + 0.10 * s * v;
    let grid_f = (p_q - bounds.xyz) / s - vec3<f32>(0.5);
    let base = vec3<i32>(floor(grid_f));
    let frac = clamp(grid_f - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
    let max_i = i32(WRC_CLIPMAP_DIM) - 1i;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var w_sum = 0.0;

    if (all(grid_f >= vec3<f32>(-0.5)) && all(grid_f <= vec3<f32>(f32(WRC_CLIPMAP_DIM) - 0.5))) {
        let max_pool = min(wrc_u.trace_meta.z, WRC_MAX_PROBES);
        for (var dz = 0i; dz < 2i; dz = dz + 1i) {
            let wz = select(1.0 - frac.z, frac.z, dz != 0i);
            for (var dy = 0i; dy < 2i; dy = dy + 1i) {
                let wy = select(1.0 - frac.y, frac.y, dy != 0i);
                for (var dx = 0i; dx < 2i; dx = dx + 1i) {
                    let wx = select(1.0 - frac.x, frac.x, dx != 0i);
                    let trilin_w = wx * wy * wz;
                    if (trilin_w <= 1e-5) {
                        continue;
                    }
                    let lc = clamp(base + vec3<i32>(dx, dy, dz), vec3<i32>(0i), vec3<i32>(max_i));
                    let ic = orig + lc;
                    let cell_id = wrc_toroidal_cell_id(lvl, ic);
                    let slot = wrc_indirection[cell_id];
                    if (slot >= max_pool) {
                        continue;
                    }
                    let b = slot * 4u;
                    let s3 = wrc_probe_sh[b + 3u];
                    if (s3.w <= 0.001) {
                        continue;
                    }
                    let corner_pos = (vec3<f32>(ic) + vec3<f32>(0.5)) * s;
                    let delta = corner_pos - world_pos;
                    let dist = length(delta);

                    // 1. Front-hemisphere normal gate (rejects probes strictly behind thin walls)
                    let w_front = smoothstep(-0.02 * s, 0.22 * s, dot(delta, n));
                    if (w_front <= 1e-5) {
                        continue;
                    }

                    // 2. Chebyshev depth-moment anti-leak weight (DDGI cubic crush when `dist > mean_d`)
                    let s0 = wrc_probe_sh[b + 0u];
                    let s1 = wrc_probe_sh[b + 1u];
                    let s2 = wrc_probe_sh[b + 2u];
                    let mean_d = s1.w;
                    let mean_d2 = s2.w;
                    var w_cheb = 1.0;
                    if (dist > mean_d) {
                        let var_d = max(mean_d2 - mean_d * mean_d, 1e-4 * s * s);
                        let diff = dist - mean_d;
                        let p_cheb = var_d / (var_d + diff * diff);
                        w_cheb = p_cheb * p_cheb * p_cheb;
                    }

                    let pw = trilin_w * w_front * max(w_cheb, 0.02);
                    if (pw > 1e-5) {
                        acc0 = acc0 + s0 * pw;
                        acc1 = acc1 + s1 * pw;
                        acc2 = acc2 + s2 * pw;
                        acc3 = acc3 + s3 * pw;
                        w_sum = w_sum + pw;
                    }
                }
            }
        }
    }

    if (w_sum > 1e-5) {
        let inv_w = 1.0 / w_sum;
        return GeomericsL1(acc0 * inv_w, acc1 * inv_w, acc2 * inv_w, acc3 * inv_w);
    }
    let fallback_sh = sample_wrc_clipmap_atlas_level(wrc_clipmap_sh, linear_sampler, p_q, bounds, lvl);
    if (fallback_sh.sh3.w > 0.05) {
        let inv_c = 1.0 / fallback_sh.sh3.w;
        return GeomericsL1(
            vec4<f32>(fallback_sh.sh0.rgb * inv_c, clamp(fallback_sh.sh0.w * inv_c, 0.0, 1.0)),
            fallback_sh.sh1 * inv_c,
            fallback_sh.sh2 * inv_c,
            vec4<f32>(fallback_sh.sh3.xyz * inv_c, 1.0),
        );
    }
    return GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
}

// Gather 4-Level Sparse Rolling Clipmap World RC Geomerics L1 SH with smooth 10% cross-clipmap blending
// and validity-aware coarser-atlas fallback (zero dark transition seams, zero pitch-black unpopulated holes!).
fn gather_world_rc_gi(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    bent_n: vec3<f32>,
    v: vec3<f32>,
    sky_diff_fallback: vec3<f32>
) -> WorldRcSample {
    var out: WorldRcSample;
    out.diff_rad = vec3<f32>(0.0);
    out.sky_t = 1.0;
    out.cov = 0.0;

    if ((wrc_u.screen_meta.w & 1u) == 0u || wrc_u.clip_bounds[0].w <= 1e-4) {
        return out;
    }

    var sh_blend = GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var total_cov = 0.0;

    let cov0 = wrc_level_coverage(world_pos, wrc_u.clip_bounds[0]);
    if (cov0 >= 0.999) {
        sh_blend = sample_sparse_clipmap_level(0u, world_pos, n, v);
        total_cov = 1.0;
    } else if (cov0 > 1e-4) {
        let s0 = sample_sparse_clipmap_level(0u, world_pos, n, v);
        let s1 = sample_sparse_clipmap_level(1u, world_pos, n, v);
        sh_blend = blend_valid_geomerics_l1(s0, s1, cov0, 0.001);
        total_cov = max(cov0, wrc_level_coverage(world_pos, wrc_u.clip_bounds[1]));
    } else {
        let cov1 = wrc_level_coverage(world_pos, wrc_u.clip_bounds[1]);
        if (cov1 >= 0.999) {
            sh_blend = sample_sparse_clipmap_level(1u, world_pos, n, v);
            total_cov = 1.0;
        } else if (cov1 > 1e-4) {
            let s1 = sample_sparse_clipmap_level(1u, world_pos, n, v);
            let s2 = sample_sparse_clipmap_level(2u, world_pos, n, v);
            sh_blend = blend_valid_geomerics_l1(s1, s2, cov1, 0.001);
            total_cov = max(cov1, wrc_level_coverage(world_pos, wrc_u.clip_bounds[2]));
        } else {
            let cov2 = wrc_level_coverage(world_pos, wrc_u.clip_bounds[2]);
            if (cov2 >= 0.999) {
                sh_blend = sample_sparse_clipmap_level(2u, world_pos, n, v);
                total_cov = 1.0;
            } else if (cov2 > 1e-4) {
                let s2 = sample_sparse_clipmap_level(2u, world_pos, n, v);
                let s3 = sample_sparse_clipmap_level(3u, world_pos, n, v);
                sh_blend = blend_valid_geomerics_l1(s2, s3, cov2, 0.001);
                total_cov = max(cov2, wrc_bounds_coverage_margin(world_pos, wrc_u.clip_bounds[3], 0.06));
            } else {
                let cov3 = wrc_bounds_coverage_margin(world_pos, wrc_u.clip_bounds[3], 0.06);
                if (cov3 <= 1e-4) {
                    return out;
                }
                sh_blend = sample_sparse_clipmap_level(3u, world_pos, n, v);
                total_cov = cov3;
            }
        }
    }

    // If neither sparse probes nor coarser atlas fallback had valid radiance at this point (e.g. first-frame
    // budget warmup or 1-pixel grazing foliage miss inside C0..C3), fall back cleanly to Sky SH diffuse
    // while keeping `out.cov = total_cov` (zero pitch-black holes AND zero 5-cone VCT warp divergence!).
    if (sh_blend.sh3.w <= 0.001) {
        out.diff_rad = sky_diff_fallback;
        out.sky_t = 1.0;
        out.cov = total_cov;
        return out;
    }

    let eval_res = eval_geomerics_l1(sh_blend, bent_n);
    out.sh = sh_blend;
    out.diff_rad = eval_res.rgb;
    out.sky_t = eval_res.w;
    out.cov = total_cov;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_albedo));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    let ldims = vec2<i32>(textureDimensions(direct_hdr));
    let lpx = clamp(vec2<i32>(floor(in.uv * vec2<f32>(ldims))), vec2<i32>(0), ldims - vec2<i32>(1));

    let alb_a = textureLoad(gbuf_albedo, px, 0);
    // P0: Compute high-frequency ShadingNormal + Kaplanyan screen-space derivative in uniform control flow
    let depth_raw = textureLoad(gbuf_depth, px, 0).r;
    let n_shade_raw = decode_octahedral_normal(textureLoad(gbuf_shade_normal, px, 0).xy);
    let dndx = dpdx(n_shade_raw);
    let dndy = dpdy(n_shade_raw);
    let dalpha = max(abs(dpdx(alb_a.a)), abs(dpdy(alb_a.a)));
    let ddepth_rel = max(abs(dpdx(depth_raw)), abs(dpdy(depth_raw))) / max(depth_raw, 0.25);
    let spec_aa_edge_guard = select(1.0, 0.0, dalpha > 0.25 || ddepth_rel > 0.08);
    let spec_aa_kernel_var = min(dot(dndx, dndx) + dot(dndy, dndy), 0.18) * spec_aa_edge_guard;

    let direct_s = textureLoad(direct_hdr, lpx, 0);
    let debug_mode = style.counts_debug.z;

    let is_indirect_subview = (debug_mode == 9u || debug_mode == 10u
        || debug_mode == 23u
        || debug_mode == 24u
        || debug_mode == 25u
        || debug_mode == 27u
        || debug_mode == 42u);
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
    let show_ssr = (show_mask & 32u) != 0u;
    let show_ao = (show_mask & 64u) != 0u;
    let show_emissive = (show_mask & 128u) != 0u;
    let show_world_rc = (show_mask & 1024u) != 0u;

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
    let n_shade = n_shade_raw;
    let depth = depth_raw;
    var rough = select(f32(pbr_u.r) / 255.0, 0.72, is_clay || is_lighting_only);
    var metal = select(f32(pbr_u.g) / 255.0, 0.0, is_clay || is_lighting_only);
    if ((ovr_mask & 2u) != 0u) {
        rough = light_u.debug_params.y;
    }
    if ((ovr_mask & 4u) != 0u) {
        metal = light_u.debug_params.z;
    }
    let mat_ao = f32(pbr_u.b) / 255.0;

    let ao_dims = vec2<i32>(textureDimensions(ao_bent_tex));
    var ao_bent: vec4<f32>;
    var ssil_sample: vec4<f32>;
    if (ao_dims.x == dims.x && ao_dims.y == dims.y) {
        ao_bent = textureLoad(ao_bent_tex, px, 0);
        ssil_sample = textureLoad(ssil_rad_tex, px, 0);
    } else {
        // Joint depth + normal-aware 2x2 bilateral upsample for half-resolution SSILVB (`ao_bent` + `ssil_rad`)
        // (uses `textureLoad` to stay 100% compatible with unfilterable bindings while keeping razor-sharp corners!)
        let fcoord = in.uv * vec2<f32>(ao_dims) - vec2<f32>(0.5);
        let base = vec2<i32>(floor(fcoord));
        let frac = clamp(fcoord - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
        let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
        let dims_f = vec2<f32>(dims);
        let depth_sigma = max(depth * 0.08, 0.12);
        var sum_ao = vec4<f32>(0.0);
        var sum_ssil = vec4<f32>(0.0);
        var sum_w = 0.0;
        for (var dy = 0; dy < 2; dy = dy + 1) {
            let wy = select(1.0 - frac.y, frac.y, dy != 0);
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let wx = select(1.0 - frac.x, frac.x, dx != 0);
                let np = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), ao_dims - vec2<i32>(1));
                let sample_uv = (vec2<f32>(np) + vec2<f32>(0.5)) * inv_ao_dims;
                let gpx = clamp(vec2<i32>(floor(sample_uv * dims_f)), vec2<i32>(0), dims - vec2<i32>(1));
                let nd = textureLoad(gbuf_depth, gpx, 0).r;
                let nn = decode_octahedral_normal(textureLoad(gbuf_normal, gpx, 0).xy);
                let d_diff = abs(nd - depth) / depth_sigma;
                let dw = exp(-d_diff * d_diff);
                let nw = max(dot(n, nn), 0.0);
                let w = wx * wy * max(dw * (nw * nw), 1e-4);
                sum_ao = sum_ao + textureLoad(ao_bent_tex, np, 0) * w;
                sum_ssil = sum_ssil + textureLoad(ssil_rad_tex, np, 0) * w;
                sum_w = sum_w + w;
            }
        }
        let inv_sum_w = 1.0 / max(sum_w, 1e-4);
        ao_bent = sum_ao * inv_sum_w;
        ssil_sample = sum_ssil * inv_sum_w;
    }
    let combined_ao = select(1.0, clamp(mat_ao * ao_bent.w, 0.05, 1.0), show_ao);
    let bent_n = select(n, normalize(ao_bent.xyz), show_ao && dot(ao_bent.xyz, ao_bent.xyz) > 1e-4);

    let px_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let world_pos = reconstruct_world_pos_gi(px_uv, depth);
    let v = compute_view_dir_gi(world_pos);

    // Dynamic Wet Shoreline Modulation matching `deferred_pbr.wgsl` -> glossy wet shoreline rocks get real Hi-Z SSR!
    let wet_band_h = light_u.dir_shadow_depth_scale.w;
    if (wet_band_h > 1e-4 && !is_clay && !is_lighting_only) {
        let water_y = light_u.dir_shadow_depth_scale.z;
        let shore_wave = sin(world_pos.x * 1.4 + cam.eye_time.w * 1.6) * cos(world_pos.z * 1.2 - cam.eye_time.w * 1.3) * 0.05;
        let dy = world_pos.y - (water_y + shore_wave);
        let wet = smoothstep(wet_band_h, -0.04, dy) * smoothstep(-3.0, -0.15, dy);
        albedo = albedo * mix(1.0, 0.44, wet);
        rough = mix(rough, min(rough, 0.08), wet);
    }

    // P0: Kaplanyan & Hill (SIGGRAPH 2016) screen-space Geometric Specular AA in GGX alpha^2 space
    let spec_aa_k = clamp(light_u.rc_gi_params.z, 0.0, 2.0);
    if (spec_aa_k > 1e-4 && !is_clay && !is_lighting_only && (ovr_mask & 2u) == 0u) {
        let alpha = rough * rough;
        let alpha2_filt = clamp(
            alpha * alpha + min(spec_aa_kernel_var * (0.35 * spec_aa_k), 0.18),
            0.000016,
            1.0
        );
        rough = sqrt(sqrt(alpha2_filt));
    }

    let surf = build_surface_pbr(albedo, rough, metal, combined_ao, shading_model, mat);
    let NoV = clamp(abs(dot(n_shade, v)) + 1e-5, 1e-5, 1.0);
    var r_vec = reflect(-v, n_shade);
    let r_dot_g = dot(r_vec, n);
    if (r_dot_g < 0.02) {
        r_vec = normalize(r_vec + n * (0.02 - r_dot_g));
    }

    let gi_tier = light_u.gi_flags.y; // 0 = SkyOnly, 1 = Near+WorldRC (legacy SurfelVct), 2 = Full Option 2B (SSILVB + WorldRC + SSR)

    // ─── Sky L2 SH Diffuse + Roughness-Blurred Sky/HDRI Specular IBL ───────────
    // Both `sky_sh` and `eval_sky_specular` already scale once by `sky_zenith.w` (`eff_sky_intensity`).
    let sky_diff = select(vec3<f32>(0.0), eval_sky_sh_diffuse(bent_n), show_sky);
    let sky_spec = select(vec3<f32>(0.0), eval_sky_specular(r_vec, surf.roughness), show_sky);

    var indirect_diff = sky_diff;
    var indirect_spec = sky_spec;
    var wrc_only_col = vec3<f32>(0.0);
    var ssr_only_col = vec3<f32>(0.0);

    // ─── Diffuse GI Gather (Tier 1+2: 4-Level Sparse Rolling Clipmap World RC; fallback: Sky L2 SH) ─
    var wrc_sample = WorldRcSample(
        GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)),
        vec3<f32>(0.0),
        1.0,
        0.0
    );
    var wrc_valid = false;
    var wrc_cov = 0.0;
    let use_world_rc = show_world_rc && (gi_tier >= 2u || (gi_tier == 1u && show_vct));
    if (use_world_rc) {
        wrc_sample = gather_world_rc_gi(world_pos, n, bent_n, v, sky_diff);
        wrc_cov = wrc_sample.cov;
        if (wrc_cov > 1e-4) {
            wrc_valid = true;
            wrc_only_col = wrc_sample.diff_rad;
            indirect_diff = mix(sky_diff, wrc_sample.diff_rad, wrc_cov);
        }
    }

    // ─── 3-Band Specular Reflections: Hi-Z SSR -> Cluster-BVH RT Glossy -> World RC / HDRI PMREM ─
    let eff_rough = select(surf.roughness, min(surf.roughness, surf.clear_coat_roughness), surf.shading_model == SHADING_CLEAR_COAT);
    let ssr_max_rough = clamp(light_u.rc_gi_params.x, 0.05, 0.75);
    let rt_glossy_on = (light_u.gi_flags.w & 2u) != 0u && show_ssr;
    let rt_glossy_max_rough = clamp(f32((light_u.gi_flags.w >> 8u) & 0xFFu) / 255.0, 0.05, 0.75);
    let wrc_sky_occ = select(0.0, (1.0 - wrc_sample.sky_t) * wrc_cov, wrc_valid);

    var rt_glossy_rad = vec3<f32>(0.0);
    var rt_glossy_blend = 0.0;
    if (rt_glossy_on && eff_rough < rt_glossy_max_rough) {
        let gs = textureSampleLevel(rt_glossy_tex, linear_sampler, in.uv, 0.0);
        if (gs.a > 0.01) {
            let rough_fade_rt = clamp((rt_glossy_max_rough - eff_rough) / max(min(0.10, rt_glossy_max_rough * 0.35), 1e-4), 0.0, 1.0);
            rt_glossy_rad = karis_clamp(max(gs.rgb, vec3<f32>(0.0)), 10.0);
            rt_glossy_blend = clamp(gs.a * rough_fade_rt, 0.0, 1.0);
        }
    }

    var ssr_hit_rad = vec3<f32>(0.0);
    var ssr_blend = 0.0;
    if (gi_tier >= 2u && show_ssr && light_u.gi_weights.z > 0.001 && eff_rough < ssr_max_rough) {
        let px_w = hiz_px_world_size(cam.viewport_focal, cam.params, depth, dims);
        let ssr_max_dist = clamp(light_u.surfel_bounds.w * 0.55, 3.0, 16.0);
        let ssr_hit = trace_hiz_specular_ray(
            cam.view,
            cam.proj,
            cam.params,
            hiz_depth,
            world_pos + n * max(px_w * 1.4, 0.03),
            r_vec,
            ssr_max_dist,
            px_w,
            dims,
            px
        );
        if (ssr_hit.w > 0.001) {
            let hpx = clamp(vec2<i32>(floor(ssr_hit.xy * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
            let hlpx = clamp(vec2<i32>(floor(ssr_hit.xy * vec2<f32>(ldims))), vec2<i32>(0), ldims - vec2<i32>(1));
            let hit_n = decode_octahedral_normal(textureLoad(gbuf_normal, hpx, 0).xy);
            let back_w = smoothstep(-0.35, 0.15, -dot(hit_n, r_vec));
            ssr_hit_rad = karis_clamp(textureLoad(direct_hdr, hlpx, 0).rgb, 6.0);
            let rough_fade = clamp((ssr_max_rough - eff_rough) / max(min(0.12, ssr_max_rough * 0.45), 1e-4), 0.0, 1.0);
            let grazing_fade = clamp(0.65 + 0.35 * (1.0 - NoV), 0.0, 1.0);
            ssr_blend = clamp(ssr_hit.w * rough_fade * grazing_fade * mix(0.35, 1.0, back_w) * light_u.gi_weights.z, 0.0, 1.0);
            ssr_only_col = ssr_hit_rad * ssr_blend;
        }
    }

    if (ssr_blend >= 0.90) {
        let base_spec = select(sky_spec * (1.0 - wrc_sky_occ), mix(sky_spec * (1.0 - wrc_sky_occ), rt_glossy_rad, rt_glossy_blend), rt_glossy_blend > 0.0);
        indirect_spec = mix(base_spec, ssr_hit_rad, ssr_blend);
    } else if (rt_glossy_blend >= 0.95) {
        indirect_spec = mix(rt_glossy_rad, ssr_hit_rad, ssr_blend);
    } else {
        var base_spec = sky_spec * (1.0 - wrc_sky_occ);
        if (wrc_valid && wrc_sample.sh.sh3.w > 0.001) {
            let wrc_spec = eval_geomerics_l1(wrc_sample.sh, r_vec).rgb;
            let rough_rc_w = smoothstep(0.32, 0.65, eff_rough) * wrc_cov;
            let occ_fill = wrc_spec * (wrc_sky_occ * 0.65);
            base_spec = mix(base_spec + occ_fill, wrc_spec, rough_rc_w);
        }
        indirect_spec = base_spec;
        if (rt_glossy_blend > 0.0) {
            indirect_spec = mix(indirect_spec, rt_glossy_rad, rt_glossy_blend);
        }
        if (ssr_blend > 0.0) {
            indirect_spec = mix(indirect_spec, ssr_hit_rad, ssr_blend);
        }
    }

    // UE 5.9 Multi-Bounce AO & Split-Sum Specular EnvBRDF + Lagarde Specular Occlusion + Clearcoat Conservation
    let env_brdf = env_brdf_approx(surf.f0, surf.roughness, NoV);
    let energy = compute_energy_conservation(surf.f0, surf.f90, surf.roughness, NoV);
    let ao_mb = ao_multi_bounce(surf.base_color, combined_ao);
    let spec_occ = clamp(pow(NoV + combined_ao, exp2(-16.0 * surf.roughness - 1.0)) - 1.0 + combined_ao, 0.0, 1.0);

    // Tier 0 SSILVB Near-Field Contact Bounce & Emissive Color Bleed (< 1.5 m)
    // Partition-of-unity diffuse indirect: far-field GI is strictly bounded by `1.0 - ssil_cov`
    // (as well as `ao_mb` when AO is active), guaranteeing exact White Furnace energy conservation
    // at every `ao_intensity` and albedo while preserving crisp near-field emissive color bleed.
    let ssil_enabled = ((light_u.gi_flags.w & 8u) != 0u)
        && (gi_tier >= 1u)
        && (show_vct || show_world_rc)
        && (light_u.gi_weights.x > 0.001);
    var ssil_col = vec3<f32>(0.0);
    var ssil_cov = 0.0;
    if (ssil_enabled) {
        let ssil_raw = karis_clamp(max(ssil_sample.rgb, vec3<f32>(0.0)), 8.0);
        let ssil_lum = dot(ssil_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
        let ssil_sat = max(mix(vec3<f32>(ssil_lum), ssil_raw, clamp(light_u.ao_gi_params.w, 0.0, 2.0)), vec3<f32>(0.0));
        ssil_col = ssil_sat * light_u.gi_weights.x;
        ssil_cov = clamp(ssil_sample.w, 0.0, 0.95);
    }
    let ao_active = show_ao && (light_u.gi_flags.x != 0u);
    let far_occ_w = select(
        vec3<f32>(1.0 - ssil_cov),
        min(ao_mb, vec3<f32>(1.0 - ssil_cov)),
        ao_active
    );
    let combined_ind_diff = indirect_diff * far_occ_w + ssil_col;

    // Subtle artistic shadow-tint modulation in shadowed areas (preserves pixel-art warmth/coolness!)
    let shadow_tint = mix(light_u.shadow_tint_voxel.rgb, vec3<f32>(1.0), clamp(direct_s.a * 0.55 + 0.45, 0.0, 1.0));
    var final_ind_diff = combined_ind_diff * surf.diffuse_color * energy.diffuse_preserve * shadow_tint;
    var final_ind_spec = indirect_spec * env_brdf * energy.w_multiscatter * spec_occ;
    var final_cc_spec = vec3<f32>(0.0);

    if (surf.shading_model == SHADING_CLEAR_COAT && surf.clear_coat > 0.01) {
        let cc_brdf = env_brdf_approx(vec3<f32>(0.04), surf.clear_coat_roughness, NoV);
        let cc_occ = clamp(pow(NoV + combined_ao, exp2(-16.0 * surf.clear_coat_roughness - 1.0)) - 1.0 + combined_ao, 0.0, 1.0);
        let cc_w = clamp(surf.clear_coat, 0.0, 1.0);
        let cc_atten = clamp(1.0 - cc_w * clamp(cc_brdf.x, 0.0, 1.0), 0.0, 1.0);
        final_ind_diff = final_ind_diff * cc_atten;
        final_ind_spec = final_ind_spec * cc_atten;
        final_cc_spec = indirect_spec * cc_brdf * (cc_w * cc_occ);
    }
    final_ind_spec = final_ind_spec + final_cc_spec;

    if (debug_mode == 9u) {
        return vec4<f32>(max(combined_ind_diff, vec3<f32>(0.0)), alb_a.a);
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
        return vec4<f32>(max(ssil_col, vec3<f32>(0.0)), alb_a.a);
    }
    if (debug_mode == 27u) {
        return vec4<f32>(max(ssr_only_col, vec3<f32>(0.0)), alb_a.a);
    }
    if (debug_mode == 42u) {
        return vec4<f32>(max(wrc_only_col, vec3<f32>(0.0)), alb_a.a);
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
