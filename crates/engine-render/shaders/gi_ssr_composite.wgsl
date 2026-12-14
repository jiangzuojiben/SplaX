// Prepended with `common/pbr_brdf.wgsl` + ... + `common/world_rc.wgsl`.
// Multi-Tier Indirect GI & Reflections Composite -> `scene_hdr` (Rgba16Float).
// Implements:
// - Tier 1: UE 5.9 Sky L2 SH Diffuse + Roughness-Blurred Procedural Sky Specular IBL
// - Tier 2 (D2): 3DGS Surfel Radiance Volume 5-Cone Deterministic Voxel Cone Tracing (Diffuse + Glossy Specular)
// - Tier 3: World-Space 3D Radiance Cascades (Sparse C0 + Dense C1-C3 over Surfel Clipmap VCT, Geomerics L1 SH)
//           + 3-Band Roughness-Matched Specular (Hi-Z SSR -> Aniso VCT Specular -> Rough RC Directional)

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
@group(0) @binding(12) var surfel_vol: texture_3d<f32>;
@group(0) @binding(13) var linear_sampler: sampler;
@group(0) @binding(14) var blue_noise: texture_2d<f32>;
@group(0) @binding(15) var wrc_c1_sh: texture_3d<f32>;
@group(0) @binding(16) var<storage, read> wrc_c0_indirection: array<u32>;
@group(0) @binding(17) var<storage, read> wrc_c0_sh: array<vec4<f32>>;
@group(0) @binding(18) var<uniform> wrc_u: WorldRcUniform;
@group(0) @binding(19) var wrc_far_sh: texture_3d<f32>;
@group(0) @binding(20) var gbuf_shade_normal: texture_2d<f32>;
@group(0) @binding(21) var env_pmrem_tex: texture_2d<f32>;
@group(0) @binding(22) var rt_glossy_tex: texture_2d<f32>;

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

// D2: 4-Cascade 6-Face Anisotropic Surfel Cone Trace
fn trace_surfel_cone(origin: vec3<f32>, dir: vec3<f32>, local_vox: f32, aperture: f32, max_steps: i32) -> vec4<f32> {
    let max_d = max(light_u.surfel_cascades[3].w * 0.75, 24.0);
    return trace_aniso_surfel_cone(
        surfel_vol,
        linear_sampler,
        origin,
        dir,
        local_vox * 0.85,
        max_d,
        aperture,
        max_steps,
        light_u.surfel_cascades
    );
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

// Gather Near Sparse C0/Dense C1 World RC Geomerics L1 SH blended seamlessly into Full-Scene Far World RC SH.
fn gather_world_rc_gi(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    bent_n: vec3<f32>,
    v: vec3<f32>
) -> WorldRcSample {
    var out: WorldRcSample;
    out.diff_rad = vec3<f32>(0.0);
    out.sky_t = 1.0;
    out.cov = 0.0;

    if ((wrc_u.screen_meta.w & 1u) == 0u || wrc_u.bounds.w <= 1e-4) {
        return out;
    }
    let near_cov = wrc_bounds_coverage(world_pos, wrc_u.bounds);
    let far_valid = (wrc_u.screen_meta.w & 2u) != 0u && wrc_u.far_bounds.w > 1e-4;
    let far_cov = select(0.0, wrc_bounds_coverage_margin(world_pos, wrc_u.far_bounds, 0.04), far_valid);
    let total_cov = max(near_cov, far_cov);
    if (total_cov <= 1e-4) {
        return out;
    }

    var near_sh = GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    if (near_cov > 1e-4) {
        let s0 = max(wrc_u.bounds.w / f32(WRC_C0_DIM), 1e-4);
        let p_q = world_pos + 0.30 * s0 * n + 0.10 * s0 * v;
        let grid_f = (p_q - wrc_u.bounds.xyz) / s0 - vec3<f32>(0.5);
        let base = vec3<i32>(floor(grid_f));
        let frac = clamp(grid_f - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));

        var c0_sh0 = vec4<f32>(0.0);
        var c0_sh1 = vec4<f32>(0.0);
        var c0_sh2 = vec4<f32>(0.0);
        var c0_sh3 = vec4<f32>(0.0);
        var c0_w = 0.0;

        if (all(grid_f >= vec3<f32>(-0.5)) && all(grid_f <= vec3<f32>(f32(WRC_C0_DIM) - 0.5))) {
            let max_c0_probes = min(wrc_u.screen_meta.z, WRC_MAX_C0_PROBES);
            for (var dz = 0; dz < 2; dz = dz + 1) {
                let wz = select(1.0 - frac.z, frac.z, dz != 0);
                for (var dy = 0; dy < 2; dy = dy + 1) {
                    let wy = select(1.0 - frac.y, frac.y, dy != 0);
                    for (var dx = 0; dx < 2; dx = dx + 1) {
                        let wx = select(1.0 - frac.x, frac.x, dx != 0);
                        let trilin_w = wx * wy * wz;
                        if (trilin_w <= 1e-5) {
                            continue;
                        }
                        let c = clamp(base + vec3<i32>(dx, dy, dz), vec3<i32>(0), vec3<i32>(i32(WRC_C0_DIM) - 1));
                        let corner_pos = wrc_u.bounds.xyz + (vec3<f32>(c) + vec3<f32>(0.5)) * s0;
                        let w_front = smoothstep(0.02 * s0, 0.25 * s0, dot(corner_pos - world_pos, n));
                        let pw = trilin_w * w_front;
                        if (pw <= 1e-5) {
                            continue;
                        }
                        let cell_id = (u32(c.z) * WRC_C0_DIM + u32(c.y)) * WRC_C0_DIM + u32(c.x);
                        let slot = wrc_c0_indirection[cell_id];
                        if (slot < max_c0_probes) {
                            let b = slot * 4u;
                            c0_sh0 = c0_sh0 + wrc_c0_sh[b + 0u] * pw;
                            c0_sh1 = c0_sh1 + wrc_c0_sh[b + 1u] * pw;
                            c0_sh2 = c0_sh2 + wrc_c0_sh[b + 2u] * pw;
                            c0_sh3 = c0_sh3 + wrc_c0_sh[b + 3u] * pw;
                            c0_w = c0_w + pw;
                        }
                    }
                }
            }
        }

        if (c0_w > 1e-4) {
            let inv_c0 = 1.0 / c0_w;
            near_sh.sh0 = c0_sh0 * inv_c0;
            near_sh.sh1 = c0_sh1 * inv_c0;
            near_sh.sh2 = c0_sh2 * inv_c0;
            near_sh.sh3 = c0_sh3 * inv_c0;
        } else {
            near_sh = sample_wrc_c1_sh(wrc_c1_sh, linear_sampler, p_q, wrc_u.bounds);
        }
    }

    var sh_blend = near_sh;
    if (near_cov < 0.999 && far_cov > 1e-4) {
        let far_sh = sample_wrc_sh_front_hemisphere(
            wrc_far_sh,
            linear_sampler,
            world_pos,
            n,
            wrc_u.far_bounds,
            WRC_FAR_DIM
        );
        if (near_cov > 1e-4) {
            sh_blend = mix_geomerics_l1(far_sh, near_sh, near_cov);
        } else {
            sh_blend = far_sh;
        }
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
    if (ao_dims.x == dims.x && ao_dims.y == dims.y) {
        ao_bent = textureLoad(ao_bent_tex, px, 0);
    } else {
        // Joint depth-aware 2x2 bilateral upsample for half-resolution `hybrid_ao_bent`
        // (uses `textureLoad` to stay 100% compatible with unfilterable BGL binding 5 while keeping razor-sharp silhouettes!)
        let fcoord = in.uv * vec2<f32>(ao_dims) - vec2<f32>(0.5);
        let base = vec2<i32>(floor(fcoord));
        let frac = clamp(fcoord - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
        let inv_ao_dims = vec2<f32>(1.0) / vec2<f32>(ao_dims);
        let dims_f = vec2<f32>(dims);
        let depth_sigma = max(depth * 0.08, 0.12);
        var sum_val = vec4<f32>(0.0);
        var sum_w = 0.0;
        for (var dy = 0; dy < 2; dy = dy + 1) {
            let wy = select(1.0 - frac.y, frac.y, dy != 0);
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let wx = select(1.0 - frac.x, frac.x, dx != 0);
                let np = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), ao_dims - vec2<i32>(1));
                let sample_uv = (vec2<f32>(np) + vec2<f32>(0.5)) * inv_ao_dims;
                let gpx = clamp(vec2<i32>(floor(sample_uv * dims_f)), vec2<i32>(0), dims - vec2<i32>(1));
                let nd = textureLoad(gbuf_depth, gpx, 0).r;
                let d_diff = abs(nd - depth) / depth_sigma;
                let dw = exp(-d_diff * d_diff);
                let w = wx * wy * max(dw, 1e-3);
                sum_val = sum_val + textureLoad(ao_bent_tex, np, 0) * w;
                sum_w = sum_w + w;
            }
        }
        ao_bent = sum_val / max(sum_w, 1e-4);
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

    let gi_tier = light_u.gi_flags.y; // 0 = SkyOnly, 1 = SurfelVct, 2 = WorldRcVctSsr (World 3D RC + VCT + SSR)

    // ─── Tier 1: Sky L2 SH Diffuse + Roughness-Blurred Sky Specular IBL ────────
    // Both `sky_sh` and `eval_sky_specular` already scale once by `sky_zenith.w` (`eff_sky_intensity`).
    let sky_diff = select(vec3<f32>(0.0), eval_sky_sh_diffuse(bent_n), show_sky);
    let sky_spec = select(vec3<f32>(0.0), eval_sky_specular(r_vec, surf.roughness), show_sky);

    var indirect_diff = sky_diff;
    var indirect_spec = sky_spec;
    var vct_only_col = vec3<f32>(0.0);
    var wrc_only_col = vec3<f32>(0.0);
    var ssr_only_col = vec3<f32>(0.0);

    let c0_vox = surfel_voxel_size(0u, light_u.surfel_cascades);
    let local_vox = surfel_local_voxel_size(world_pos, light_u.surfel_cascades);
    let coarse_t = clamp((local_vox / max(c0_vox, 1e-4) - 1.0) * 0.5, 0.0, 1.0);
    let cone_origin = world_pos + n * (local_vox * mix(0.65, 0.95, coarse_t));

    // ─── Diffuse GI Gather (Tier 3: World-Space 3D RC C0/C1; Tier 2 / Border Fallback: 5-Cone Aniso Clipmap VCT) ─
    var wrc_sample = WorldRcSample(
        GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)),
        vec3<f32>(0.0),
        1.0,
        0.0
    );
    var wrc_valid = false;
    var wrc_cov = 0.0;
    if (gi_tier >= 2u && show_world_rc) {
        wrc_sample = gather_world_rc_gi(world_pos, n, bent_n, v);
        wrc_cov = wrc_sample.cov;
        if (wrc_cov > 1e-4) {
            wrc_valid = true;
            wrc_only_col = wrc_sample.diff_rad;
        }
    }

    // Run 5-cone Anisotropic Clipmap VCT when Tier == 2, outside World RC bounds, or `SurfelVct` (25u) debug view
    let need_vct_diff = (gi_tier == 1u) || (gi_tier >= 2u && wrc_cov < 0.99) || (debug_mode == 25u);
    var vct_sky_occ = 0.0;
    var vct_combined_diff = sky_diff;
    if (show_vct && gi_tier >= 1u && light_u.gi_weights.x > 0.001 && need_vct_diff) {
        let onb = build_onb_gi(n);
        let d0 = n;
        let d1 = normalize(n * 0.5 + onb[0] * 0.866);
        let d2 = normalize(n * 0.5 - onb[0] * 0.866);
        let d3 = normalize(n * 0.5 + onb[1] * 0.866);
        let d4 = normalize(n * 0.5 - onb[1] * 0.866);

        let c0 = trace_surfel_cone(cone_origin, d0, local_vox, 0.577, 10);
        let c1 = trace_surfel_cone(cone_origin, d1, local_vox, 0.577, 9);
        let c2 = trace_surfel_cone(cone_origin, d2, local_vox, 0.577, 9);
        let c3 = trace_surfel_cone(cone_origin, d3, local_vox, 0.577, 9);
        let c4 = trace_surfel_cone(cone_origin, d4, local_vox, 0.577, 9);

        let vct_diff = (c0.rgb * 0.28 + (c1.rgb + c2.rgb + c3.rgb + c4.rgb) * 0.18) * light_u.gi_weights.x;
        let vct_occ = clamp(c0.a * 0.28 + (c1.a + c2.a + c3.a + c4.a) * 0.18, 0.0, 1.0);
        vct_sky_occ = clamp(vct_occ / 0.90, 0.0, 1.0);
        vct_combined_diff = sky_diff * (1.0 - vct_sky_occ) + vct_diff;
        vct_only_col = vct_diff;
    }
    if (wrc_valid) {
        indirect_diff = mix(vct_combined_diff, wrc_sample.diff_rad, wrc_cov);
    } else if (gi_tier >= 1u) {
        indirect_diff = vct_combined_diff;
    }

    // ─── 4-Band Specular Reflections: Hi-Z SSR -> Cluster-BVH RT Glossy -> Aniso VCT -> World RC / HDRI PMREM ─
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

    if (ssr_blend >= 0.90 && debug_mode != 25u) {
        let base_spec = select(sky_spec * (1.0 - wrc_sky_occ), mix(sky_spec * (1.0 - wrc_sky_occ), rt_glossy_rad, rt_glossy_blend), rt_glossy_blend > 0.0);
        indirect_spec = mix(base_spec, ssr_hit_rad, ssr_blend);
    } else if (rt_glossy_blend >= 0.95 && debug_mode != 25u) {
        indirect_spec = mix(rt_glossy_rad, ssr_hit_rad, ssr_blend);
    } else {
        let use_rough_rc_spec = eff_rough >= 0.60 || (eff_rough >= 0.48 && surf.metallic < 0.15);
        if (wrc_valid && wrc_cov > 0.98 && use_rough_rc_spec) {
            // Rough / matte dielectric specular: direct World RC directional Geomerics lookup skips VCT specular cone
            let rough_rc_spec = eval_geomerics_l1(wrc_sample.sh, r_vec).rgb;
            indirect_spec = mix(sky_spec * (1.0 - wrc_sky_occ), rough_rc_spec, wrc_cov);
        } else if (show_vct && gi_tier >= 1u && light_u.gi_weights.x > 0.001) {
            let spec_aperture = clamp(mix(0.08, 0.65, eff_rough * eff_rough), 0.08, 0.65);
            let vct_spec_c = trace_surfel_cone(cone_origin, r_vec, local_vox, spec_aperture, 9);
            let vct_spec = vct_spec_c.rgb * light_u.gi_weights.x;
            let spec_sky_occ = max(max(vct_sky_occ, wrc_sky_occ), clamp(vct_spec_c.a / 0.90, 0.0, 1.0));
            let vct_or_sky = mix(sky_spec * (1.0 - spec_sky_occ), vct_spec, clamp(vct_spec_c.a, 0.0, 1.0));
            if (wrc_valid && use_rough_rc_spec) {
                let rough_rc_spec = eval_geomerics_l1(wrc_sample.sh, r_vec).rgb;
                indirect_spec = mix(vct_or_sky, rough_rc_spec, wrc_cov);
            } else {
                indirect_spec = vct_or_sky;
            }
            vct_only_col = vct_only_col + vct_spec * clamp(vct_spec_c.a, 0.0, 1.0) * 0.35;
        } else if (wrc_valid) {
            indirect_spec = sky_spec * (1.0 - wrc_sky_occ);
        }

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

    // Subtle artistic shadow-tint modulation in shadowed areas (preserves pixel-art warmth/coolness!)
    let shadow_tint = mix(light_u.shadow_tint_voxel.rgb, vec3<f32>(1.0), clamp(direct_s.a * 0.55 + 0.45, 0.0, 1.0));
    var final_ind_diff = indirect_diff * surf.diffuse_color * energy.diffuse_preserve * ao_mb * shadow_tint;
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
