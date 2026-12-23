// Prepended with `common/pbr_brdf.wgsl` + `common/octahedral.wgsl` + `common/world_rc.wgsl` + `common/surface_cache.wgsl`.
// Phase 2 + Phase 4: Unified Half-Resolution Near-Field Surface Cache + Far-Field World RC SH Lookup
//        + Edge-Avoiding À-Trous Wavelet Denoiser + Geometry-Aware Bilateral Upsample & Per-Pixel BentNormal SH Eval.
//
// Strictly within WebGPU Core `Limits::default()`:
//   - `cs_wrc_reconstruct`:    6/8 SB, 5/16 Sampled Tex, 4/4 Storage Tex
//   - `cs_wrc_atrous`:         0/8 SB, 6/16 Sampled Tex, 4/4 Storage Tex
//   - `cs_wrc_upsample_eval`:  0/8 SB, 7/16 Sampled Tex, 1/4 Storage Tex

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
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
    debug_flags: vec4<u32>,
    debug_params: vec4<f32>,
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

struct WrcReconstructUniform {
    dims: vec4<u32>,   // [half_w, half_h, out_w, out_h]
    params: vec4<u32>, // [atrous_step, debug_mode, flags (bit0=ao_on, bit1=show_sky, bit2=enable_jitter), reserved]
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var<uniform> wrc_u: WorldRcUniform;
@group(0) @binding(3) var<uniform> rec_u: WrcReconstructUniform;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(6) var wrc_clipmap_sh: texture_3d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@group(0) @binding(8) var blue_noise: texture_2d<f32>;
@group(0) @binding(9) var<storage, read> wrc_indirection: array<u32>;
@group(0) @binding(10) var<storage, read> wrc_probe_sh: array<vec4<f32>>;
@group(0) @binding(11) var out_sh_r: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var out_sh_g: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var out_sh_b: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var out_sh_meta: texture_storage_2d<rgba16float, write>;
@group(0) @binding(15) var in_sh_r: texture_2d<f32>;
@group(0) @binding(16) var in_sh_g: texture_2d<f32>;
@group(0) @binding(17) var in_sh_b: texture_2d<f32>;
@group(0) @binding(18) var in_sh_meta: texture_2d<f32>;
@group(0) @binding(19) var ao_bent_tex: texture_2d<f32>;
@group(0) @binding(20) var out_diffuse: texture_storage_2d<rgba16float, write>;
struct GpuInstance {
    model: mat4x4<f32>,
    entity_id_flags: vec4<u32>,
    tint_material: vec4<f32>,
};

@group(0) @binding(21) var<uniform> sc_u: SurfaceCacheUniform;
@group(0) @binding(22) var<storage, read> sc_indir: array<u32>;
@group(0) @binding(23) var<storage, read> sc_geom: array<ScPatchGeom>;
@group(0) @binding(24) var<storage, read> sc_irrad: array<vec4<f32>>;
@group(0) @binding(25) var gbuf_instance: texture_2d<u32>;
@group(0) @binding(26) var<storage, read> instances: array<GpuInstance>;

fn reconstruct_world_pos_rec(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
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

fn compute_view_dir_rec(world_pos: vec3<f32>) -> vec3<f32> {
    if (cam.params.x > 0.5) {
        return normalize(vec3<f32>(cam.view[0].z, cam.view[1].z, cam.view[2].z));
    }
    return normalize(cam.eye_time.xyz - world_pos);
}

fn eval_sky_sh_diffuse_rec(n: vec3<f32>) -> vec3<f32> {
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

struct WrcLevelGather {
    sh: GeomericsL1,
    diag_scalar: f32, // selected diagnostic scalar (variance / bvh_exh / bounce_miss / conf_kind)
    conf_kind: f32,   // 0=fallback, 1=atlas, 2=sparse_active, 3=sparse_converged
};

fn sample_sparse_clipmap_level_rec(
    lvl: u32,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    debug_mode: u32
) -> WrcLevelGather {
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
    var diag_acc = 0.0;
    var conv_acc = 0.0;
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
                    let b = slot * WRC_PROBE_VEC4_STRIDE;
                    let s3 = wrc_probe_sh[b + 3u];
                    if (s3.w <= 0.001) {
                        continue;
                    }
                    let corner_pos = (vec3<f32>(ic) + vec3<f32>(0.5)) * s;
                    let delta = corner_pos - world_pos;
                    let dist = length(delta);

                    // 1. Front-hemisphere normal gate
                    let w_front = smoothstep(-0.02 * s, 0.22 * s, dot(delta, n));
                    if (w_front <= 1e-5) {
                        continue;
                    }

                    // 2. Chebyshev depth-moment anti-leak weight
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
                        let hist = wrc_probe_sh[b + 4u];
                        let diag_bits = bitcast<u32>(hist.w);
                        var d_val = wrc_probe_rel_std(hist);
                        if (debug_mode == 53u) {
                            d_val = f32(diag_bits & 0xFFu) * (1.0 / 255.0);
                        } else if (debug_mode == 54u) {
                            d_val = f32((diag_bits >> 8u) & 0xFFu) * (1.0 / 255.0);
                        }
                        diag_acc = diag_acc + d_val * pw;
                        conv_acc = conv_acc + select(0.0, 1.0, (diag_bits & WRC_DIAG_FLAG_CONVERGED) != 0u) * pw;
                        w_sum = w_sum + pw;
                    }
                }
            }
        }
    }

    if (w_sum > 1e-5) {
        let inv_w = 1.0 / w_sum;
        let conv_frac = conv_acc * inv_w;
        return WrcLevelGather(
            GeomericsL1(acc0 * inv_w, acc1 * inv_w, acc2 * inv_w, acc3 * inv_w),
            diag_acc * inv_w,
            select(2.0, 3.0, conv_frac >= 0.5),
        );
    }

    let fallback_sh = sample_wrc_clipmap_atlas_level(wrc_clipmap_sh, linear_sampler, p_q, bounds, lvl);
    if (fallback_sh.sh3.w > 0.05) {
        let inv_c = 1.0 / fallback_sh.sh3.w;
        return WrcLevelGather(
            GeomericsL1(
                vec4<f32>(fallback_sh.sh0.rgb * inv_c, clamp(fallback_sh.sh0.w * inv_c, 0.0, 1.0)),
                fallback_sh.sh1 * inv_c,
                fallback_sh.sh2 * inv_c,
                vec4<f32>(fallback_sh.sh3.xyz * inv_c, 1.0),
            ),
            0.0,
            1.0,
        );
    }
    return WrcLevelGather(
        GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)),
        0.0,
        0.0,
    );
}

// Phase 4: Query Near-Field Surface Cache level (`SC0` 12 m or `SC1` 24 m) with strict normal-binning
// and plane-distance weighting for 100% opposite-side thin-wall isolation!
fn sample_surface_cache_level_rec(
    lvl: u32,
    query_pos: vec3<f32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    debug_mode: u32
) -> WrcLevelGather {
    let bounds = sc_u.clip_bounds[lvl];
    if (bounds.w <= 1e-4) {
        return WrcLevelGather(
            GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)),
            0.0,
            0.0,
        );
    }
    let orig = sc_u.clip_origin[lvl].xyz;
    let s_sc = max(bounds.w / f32(SC_GRID_DIM), 1e-4);
    let grid_f = (query_pos - bounds.xyz) / s_sc - vec3<f32>(0.5);
    if (any(grid_f < vec3<f32>(-0.5)) || any(grid_f > vec3<f32>(f32(SC_GRID_DIM) - 0.5))) {
        return WrcLevelGather(
            GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)),
            0.0,
            0.0,
        );
    }

    let base = vec3<i32>(floor(grid_f));
    let frac = clamp(grid_f - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
    let max_i = i32(SC_GRID_DIM) - 1i;
    let max_pool = min(sc_u.trace_meta.z, SC_MAX_PATCHES);
    let plane_sigma = max(0.45 * s_sc, 0.08);
    let nbin_center = sc_normal_to_oct4_bin(n);
    let bx0 = i32(nbin_center & 3u);
    let by0 = i32((nbin_center >> 2u) & 3u);

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var diag_acc = 0.0;
    var conv_acc = 0.0;
    var w_sum = 0.0;
    var best_w = 0.0;
    var best_slot = SC_INVALID_SLOT;

    // Pass 1: primary octahedral bin; Pass 2 (only if primary missed): 4-connected neighbor oct4 bins
    for (var pass_i = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
        if (pass_i == 1u && w_sum > 1e-5) {
            break;
        }
        let n_start = select(1u, 0u, pass_i == 0u);
        let n_end = select(5u, 1u, pass_i == 0u);
        for (var ni = n_start; ni < n_end; ni = ni + 1u) {
            var bx = bx0;
            var by = by0;
            if (ni == 1u) { bx = bx0 - 1i; }
            else if (ni == 2u) { bx = bx0 + 1i; }
            else if (ni == 3u) { by = by0 - 1i; }
            else if (ni == 4u) { by = by0 + 1i; }
            if (bx < 0i || bx > 3i || by < 0i || by > 3i) {
                continue;
            }
            let nbin = u32(by) * 4u + u32(bx);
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
                        let cid = sc_toroidal_cell_id(lvl, ic, nbin);
                        let slot = sc_indir[cid];
                        if (slot >= max_pool) {
                            continue;
                        }
                        let b = slot * SC_PATCH_VEC4_STRIDE;
                        let s3 = sc_irrad[b + 3u];
                        if (s3.w <= 0.001) {
                            continue;
                        }
                        let geom = sc_geom[slot];
                        let anchor_n = geom.anchor_n_cell.xyz;
                        let ndot = dot(n, anchor_n);
                        // Strict front-facing hemisphere gate -> 100% opposite-side thin-wall isolation!
                        if (ndot <= 0.12) {
                            continue;
                        }
                        let anchor_p = geom.anchor_pos_flags.xyz;
                        let plane_d = abs(dot(world_pos - anchor_p, anchor_n));
                        let w_plane = exp(-plane_d / plane_sigma);
                        let w_n = pow(ndot, 4.0);
                        let pw = trilin_w * w_n * w_plane;
                        if (pw > 1e-5) {
                            acc0 = acc0 + sc_irrad[b + 0u] * pw;
                            acc1 = acc1 + sc_irrad[b + 1u] * pw;
                            acc2 = acc2 + sc_irrad[b + 2u] * pw;
                            acc3 = acc3 + s3 * pw;
                            let hist = sc_irrad[b + 4u];
                            let diag_bits = bitcast<u32>(hist.w);
                            var d_val = wrc_probe_rel_std(hist);
                            if (debug_mode == 53u) {
                                d_val = f32(diag_bits & 0xFFu) * (1.0 / 255.0);
                            } else if (debug_mode == 54u) {
                                d_val = f32((diag_bits >> 8u) & 0xFFu) * (1.0 / 255.0);
                            }
                            diag_acc = diag_acc + d_val * pw;
                            conv_acc = conv_acc + select(0.0, 1.0, (diag_bits & SC_DIAG_FLAG_CONVERGED) != 0u) * pw;
                            w_sum = w_sum + pw;
                            if (pw > best_w) {
                                best_w = pw;
                                best_slot = slot;
                            }
                        }
                    }
                }
            }
        }
    }

    if (w_sum > 1e-5) {
        let inv_w = 1.0 / w_sum;
        let conv_frac = conv_acc * inv_w;
        var out_diag = diag_acc * inv_w;
        if (debug_mode == 55u && best_slot != SC_INVALID_SLOT) {
            // Deterministic non-zero patch hash id (1..4093) encoded cleanly in f16-safe integer range!
            let h = wrc_hash_u32(best_slot ^ (lvl * 0x9E3779B9u) ^ 0x27D4EB2Du);
            out_diag = f32((h % 2047u) + 1u);
        }
        return WrcLevelGather(
            GeomericsL1(acc0 * inv_w, acc1 * inv_w, acc2 * inv_w, acc3 * inv_w),
            out_diag,
            select(2.0, 3.0, conv_frac >= 0.5),
        );
    }

    return WrcLevelGather(
        GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)),
        0.0,
        0.0,
    );
}

fn blend_level_gather(fine: WrcLevelGather, coarse: WrcLevelGather, fine_w: f32) -> WrcLevelGather {
    let fine_ok = fine.sh.sh3.w > 0.001;
    let coarse_ok = coarse.sh.sh3.w > 0.001;
    if (fine_ok && coarse_ok) {
        return WrcLevelGather(
            mix_geomerics_l1(coarse.sh, fine.sh, fine_w),
            mix(coarse.diag_scalar, fine.diag_scalar, fine_w),
            select(coarse.conf_kind, fine.conf_kind, fine_w >= 0.5),
        );
    }
    if (fine_ok) {
        return fine;
    }
    if (coarse_ok) {
        return coarse;
    }
    return WrcLevelGather(
        GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)),
        0.0,
        0.0,
    );
}

// ─── Pass 2A: Half-Res Spatially-Deterministic Jittered SH Lookup (2/8 SB, 4/16 Tex, 4/4 Storage Tex) ─
@compute @workgroup_size(8, 8, 1)
fn cs_wrc_reconstruct(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(rec_u.dims.x), i32(rec_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }

    let gdims = vec2<i32>(textureDimensions(gbuf_depth));
    let uv = (vec2<f32>(hpx) + vec2<f32>(0.5)) / vec2<f32>(half_dims);
    let gpx = clamp(vec2<i32>(floor(uv * vec2<f32>(gdims))), vec2<i32>(0), gdims - vec2<i32>(1));
    let depth = textureLoad(gbuf_depth, gpx, 0).r;

    if (depth >= 50000.0 || (wrc_u.screen_meta.w & 1u) == 0u || wrc_u.clip_bounds[0].w <= 1e-4) {
        textureStore(out_sh_r, hpx, vec4<f32>(0.0));
        textureStore(out_sh_g, hpx, vec4<f32>(0.0));
        textureStore(out_sh_b, hpx, vec4<f32>(0.0));
        textureStore(out_sh_meta, hpx, vec4<f32>(1.0, 0.0, 0.0, 61440.0));
        return;
    }

    let px_uv = (vec2<f32>(gpx) + vec2<f32>(0.5)) / vec2<f32>(gdims);
    let world_pos = reconstruct_world_pos_rec(px_uv, depth);
    let n = decode_octahedral_normal(textureLoad(gbuf_normal, gpx, 0).xy);
    let v = compute_view_dir_rec(world_pos);
    let debug_mode = rec_u.params.y;
    let enable_jitter = (rec_u.params.z & 4u) != 0u && debug_mode < 50u;

    // Determine covering clipmap level for tangent-plane jitter scale
    var jitter_pos = world_pos;
    if (enable_jitter) {
        var s_local = wrc_u.clip_bounds[3].w / f32(WRC_CLIPMAP_DIM);
        if (wrc_level_coverage(world_pos, wrc_u.clip_bounds[0]) > 1e-4) {
            s_local = wrc_u.clip_bounds[0].w / f32(WRC_CLIPMAP_DIM);
        } else if (wrc_level_coverage(world_pos, wrc_u.clip_bounds[1]) > 1e-4) {
            s_local = wrc_u.clip_bounds[1].w / f32(WRC_CLIPMAP_DIM);
        } else if (wrc_level_coverage(world_pos, wrc_u.clip_bounds[2]) > 1e-4) {
            s_local = wrc_u.clip_bounds[2].w / f32(WRC_CLIPMAP_DIM);
        }
        // Strictly pixel-deterministic blue noise (ZERO temporal jitter -> 100% bit-exact static frames!)
        let bn_dims = max(vec2<i32>(textureDimensions(blue_noise)), vec2<i32>(1));
        let bn_px = vec2<i32>(hpx.x % bn_dims.x, hpx.y % bn_dims.y);
        let bn = textureLoad(blue_noise, bn_px, 0).rg * 2.0 - vec2<f32>(1.0);
        // Orthonormal tangent basis perpendicular to geometric normal `n` (never crosses thin walls!)
        let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
        let t1 = normalize(cross(up, n));
        let t2 = cross(n, t1);
        jitter_pos = world_pos + (t1 * bn.x + t2 * bn.y) * (0.26 * s_local);
    }

    var gathered = WrcLevelGather(
        GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)),
        0.0,
        0.0,
    );
    var total_cov = 0.0;

    // Phase 4: Query Near-Field Surface Cache (SC0 12m + SC1 24m) first; blend seamlessly into World RC!
    var sc_gathered = WrcLevelGather(
        GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)),
        0.0,
        0.0,
    );
    var sc_cov = 0.0;
    var skip_sc_for_dynamic = false;
    let inst_raw = textureLoad(gbuf_instance, gpx, 0).r & 0x3FFFFFFFu;
    if (inst_raw > 0u) {
        let inst_idx = inst_raw - 1u;
        if (inst_idx < arrayLength(&instances)) {
            let iflags = instances[inst_idx].entity_id_flags.z;
            if ((iflags & (INSTANCE_FLAG_NO_GI | INSTANCE_FLAG_DYNAMIC_SURFACE)) != 0u) {
                skip_sc_for_dynamic = true;
            }
        }
    }
    let sc_enabled = !skip_sc_for_dynamic && (sc_u.screen_meta.w & 1u) != 0u && sc_u.clip_bounds[0].w > 1e-4;
    if (sc_enabled) {
        let sc_cov0 = sc_level_coverage(world_pos, sc_u.clip_bounds[0]);
        if (sc_cov0 >= 0.999) {
            sc_gathered = sample_surface_cache_level_rec(0u, jitter_pos, world_pos, n, debug_mode);
            sc_cov = 1.0;
        } else if (sc_cov0 > 1e-4) {
            let s0 = sample_surface_cache_level_rec(0u, jitter_pos, world_pos, n, debug_mode);
            let s1 = sample_surface_cache_level_rec(1u, jitter_pos, world_pos, n, debug_mode);
            sc_gathered = blend_level_gather(s0, s1, sc_cov0);
            sc_cov = max(sc_cov0, sc_level_coverage(world_pos, sc_u.clip_bounds[1]));
        } else {
            let sc_cov1 = sc_level_coverage(world_pos, sc_u.clip_bounds[1]);
            if (sc_cov1 > 1e-4) {
                sc_gathered = sample_surface_cache_level_rec(1u, jitter_pos, world_pos, n, debug_mode);
                sc_cov = sc_cov1;
            }
        }
    }

    let sc_valid = sc_gathered.sh.sh3.w > 0.001;
    if (sc_valid && sc_cov >= 0.999) {
        gathered = sc_gathered;
        total_cov = 1.0;
    } else {
        let cov0 = wrc_level_coverage(world_pos, wrc_u.clip_bounds[0]);
        if (cov0 >= 0.999) {
            gathered = sample_sparse_clipmap_level_rec(0u, jitter_pos, n, v, debug_mode);
            total_cov = 1.0;
        } else if (cov0 > 1e-4) {
            let s0 = sample_sparse_clipmap_level_rec(0u, jitter_pos, n, v, debug_mode);
            let s1 = sample_sparse_clipmap_level_rec(1u, jitter_pos, n, v, debug_mode);
            gathered = blend_level_gather(s0, s1, cov0);
            total_cov = max(cov0, wrc_level_coverage(world_pos, wrc_u.clip_bounds[1]));
        } else {
            let cov1 = wrc_level_coverage(world_pos, wrc_u.clip_bounds[1]);
            if (cov1 >= 0.999) {
                gathered = sample_sparse_clipmap_level_rec(1u, jitter_pos, n, v, debug_mode);
                total_cov = 1.0;
            } else if (cov1 > 1e-4) {
                let s1 = sample_sparse_clipmap_level_rec(1u, jitter_pos, n, v, debug_mode);
                let s2 = sample_sparse_clipmap_level_rec(2u, jitter_pos, n, v, debug_mode);
                gathered = blend_level_gather(s1, s2, cov1);
                total_cov = max(cov1, wrc_level_coverage(world_pos, wrc_u.clip_bounds[2]));
            } else {
                let cov2 = wrc_level_coverage(world_pos, wrc_u.clip_bounds[2]);
                if (cov2 >= 0.999) {
                    gathered = sample_sparse_clipmap_level_rec(2u, jitter_pos, n, v, debug_mode);
                    total_cov = 1.0;
                } else if (cov2 > 1e-4) {
                    let s2 = sample_sparse_clipmap_level_rec(2u, jitter_pos, n, v, debug_mode);
                    let s3 = sample_sparse_clipmap_level_rec(3u, jitter_pos, n, v, debug_mode);
                    gathered = blend_level_gather(s2, s3, cov2);
                    total_cov = max(cov2, wrc_bounds_coverage_margin(world_pos, wrc_u.clip_bounds[3], 0.06));
                } else {
                    let cov3 = wrc_bounds_coverage_margin(world_pos, wrc_u.clip_bounds[3], 0.06);
                    if (cov3 > 1e-4) {
                        gathered = sample_sparse_clipmap_level_rec(3u, jitter_pos, n, v, debug_mode);
                        total_cov = cov3;
                    }
                }
            }
        }
        if (sc_valid && sc_cov > 1e-4) {
            if (debug_mode == 55u) {
                gathered = sc_gathered;
            } else {
                gathered = blend_level_gather(sc_gathered, gathered, sc_cov);
            }
            total_cov = max(total_cov, sc_cov);
        } else if (debug_mode == 55u) {
            gathered.diag_scalar = 0.0;
        }
    }

    let is_valid_probe = gathered.sh.sh3.w > 0.001;
    let cov_signed = select(-total_cov, total_cov, is_valid_probe);
    let sky_t = select(1.0, clamp(gathered.sh.sh0.w, 0.0, 1.0), is_valid_probe);
    let diag_out = select(gathered.diag_scalar, gathered.conf_kind, debug_mode == 51u);

    textureStore(out_sh_r, hpx, vec4<f32>(gathered.sh.sh0.r, gathered.sh.sh1.xyz));
    textureStore(out_sh_g, hpx, vec4<f32>(gathered.sh.sh0.g, gathered.sh.sh2.xyz));
    textureStore(out_sh_b, hpx, vec4<f32>(gathered.sh.sh0.b, gathered.sh.sh3.xyz));
    textureStore(out_sh_meta, hpx, vec4<f32>(sky_t, cov_signed, diag_out, depth));
}

// ─── Pass 2B: Half-Res Edge-Avoiding SH À-Trous Wavelet Filter (0/8 SB, 6/16 Tex, 4/4 Storage Tex) ─
// Filters linear SH moments `(L0, u_r, u_g, u_b)` BEFORE per-pixel albedo & normal evaluation!
@compute @workgroup_size(8, 8, 1)
fn cs_wrc_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(rec_u.dims.x), i32(rec_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }

    let cm = textureLoad(in_sh_meta, hpx, 0);
    let c_r = textureLoad(in_sh_r, hpx, 0);
    let c_g = textureLoad(in_sh_g, hpx, 0);
    let c_b = textureLoad(in_sh_b, hpx, 0);
    let depth = cm.w;

    // Pass through uncovered, sky, or sky-fallback pixels untouched
    if (depth >= 50000.0 || cm.y <= 1e-4) {
        textureStore(out_sh_r, hpx, c_r);
        textureStore(out_sh_g, hpx, c_g);
        textureStore(out_sh_b, hpx, c_b);
        textureStore(out_sh_meta, hpx, cm);
        return;
    }

    let gdims = vec2<i32>(textureDimensions(gbuf_depth));
    let gdims_f = vec2<f32>(gdims);
    let inv_half = vec2<f32>(1.0) / vec2<f32>(half_dims);
    let c_uv = (vec2<f32>(hpx) + vec2<f32>(0.5)) * inv_half;
    let c_gpx = clamp(vec2<i32>(floor(c_uv * gdims_f)), vec2<i32>(0), gdims - vec2<i32>(1));
    let c_px_uv = (vec2<f32>(c_gpx) + vec2<f32>(0.5)) / gdims_f;
    let p_c = reconstruct_world_pos_rec(c_px_uv, depth);
    let n_c = decode_octahedral_normal(textureLoad(gbuf_normal, c_gpx, 0).xy);

    let step_i = max(i32(rec_u.params.x), 1);
    let plane_sigma = max(depth * 0.032, 0.035);
    let depth_sigma = max(depth * 0.12, 0.14);

    var sum_r = vec4<f32>(0.0);
    var sum_g = vec4<f32>(0.0);
    var sum_b = vec4<f32>(0.0);
    var sum_skyt = 0.0;
    var sum_w = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let ky = select(0.25, 0.5, dy == 0);
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let kx = select(0.25, 0.5, dx == 0);
            let np = clamp(hpx + vec2<i32>(dx * step_i, dy * step_i), vec2<i32>(0), half_dims - vec2<i32>(1));
            let nm = textureLoad(in_sh_meta, np, 0);
            // Strictly skip sky / uncovered / sky-fallback neighbors
            if (nm.w >= 50000.0 || nm.y <= 1e-4) {
                continue;
            }
            var w = kx * ky;
            if (dx != 0 || dy != 0) {
                let n_uv = (vec2<f32>(np) + vec2<f32>(0.5)) * inv_half;
                let n_gpx = clamp(vec2<i32>(floor(n_uv * gdims_f)), vec2<i32>(0), gdims - vec2<i32>(1));
                let n_px_uv = (vec2<f32>(n_gpx) + vec2<f32>(0.5)) / gdims_f;
                let n_n = decode_octahedral_normal(textureLoad(gbuf_normal, n_gpx, 0).xy);
                let ndot = dot(n_c, n_n);
                if (ndot <= 0.05) {
                    continue;
                }
                let p_n = reconstruct_world_pos_rec(n_px_uv, nm.w);
                // Symmetric tangent-plane distance stops light bleeding across thin walls & pillar bases!
                let plane_d = max(abs(dot(p_n - p_c, n_c)), abs(dot(p_c - p_n, n_n)));
                let w_plane = exp(-plane_d / plane_sigma);
                let w_n = pow(ndot, 32.0);
                let w_d = exp(-abs(nm.w - depth) / depth_sigma);
                w = w * w_plane * w_n * w_d;
            }
            if (w > 1e-5) {
                sum_r = sum_r + textureLoad(in_sh_r, np, 0) * w;
                sum_g = sum_g + textureLoad(in_sh_g, np, 0) * w;
                sum_b = sum_b + textureLoad(in_sh_b, np, 0) * w;
                sum_skyt = sum_skyt + nm.x * w;
                sum_w = sum_w + w;
            }
        }
    }

    if (sum_w > 1e-5) {
        let inv_w = 1.0 / sum_w;
        textureStore(out_sh_r, hpx, sum_r * inv_w);
        textureStore(out_sh_g, hpx, sum_g * inv_w);
        textureStore(out_sh_b, hpx, sum_b * inv_w);
        textureStore(out_sh_meta, hpx, vec4<f32>(clamp(sum_skyt * inv_w, 0.0, 1.0), cm.y, cm.z, cm.w));
    } else {
        textureStore(out_sh_r, hpx, c_r);
        textureStore(out_sh_g, hpx, c_g);
        textureStore(out_sh_b, hpx, c_b);
        textureStore(out_sh_meta, hpx, cm);
    }
}

fn heatmap_3stop(t_in: f32, c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    if (t < 0.5) {
        return mix(c0, c1, t * 2.0);
    }
    return mix(c1, c2, (t - 0.5) * 2.0);
}

fn heatmap_4stop(t_in: f32, c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    if (t < 0.3333) {
        return mix(c0, c1, t * 3.0);
    }
    if (t < 0.6667) {
        return mix(c1, c2, (t - 0.3333) * 3.0);
    }
    return mix(c2, c3, (t - 0.6667) * 3.0);
}

// ─── Pass 2C: Geometry-Aware Upsample + Per-Pixel BentNormal SH Eval (0/8 SB, 7/16 Tex, 1/4 Storage Tex) ─
@compute @workgroup_size(8, 8, 1)
fn cs_wrc_upsample_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_dims = vec2<i32>(i32(rec_u.dims.z), i32(rec_u.dims.w));
    let px = vec2<i32>(gid.xy);
    if (px.x >= out_dims.x || px.y >= out_dims.y) {
        return;
    }

    let gdims = vec2<i32>(textureDimensions(gbuf_depth));
    let gdims_f = vec2<f32>(gdims);
    let out_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(out_dims);
    let gpx = clamp(vec2<i32>(floor(out_uv * gdims_f)), vec2<i32>(0), gdims - vec2<i32>(1));
    let depth = textureLoad(gbuf_depth, gpx, 0).r;

    if (depth >= 50000.0) {
        textureStore(out_diffuse, px, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let px_uv = (vec2<f32>(gpx) + vec2<f32>(0.5)) / gdims_f;
    let p_c = reconstruct_world_pos_rec(px_uv, depth);
    let n_c = decode_octahedral_normal(textureLoad(gbuf_normal, gpx, 0).xy);

    let show_ao = (rec_u.params.z & 1u) != 0u;
    let show_sky = (rec_u.params.z & 2u) != 0u;
    let ao_dims = vec2<i32>(textureDimensions(ao_bent_tex));
    let aopx = clamp(vec2<i32>(floor(out_uv * vec2<f32>(ao_dims))), vec2<i32>(0), ao_dims - vec2<i32>(1));
    let ao_bent = textureLoad(ao_bent_tex, aopx, 0);
    let bent_n = select(n_c, normalize(ao_bent.xyz), show_ao && dot(ao_bent.xyz, ao_bent.xyz) > 1e-4);

    let half_dims = vec2<i32>(i32(rec_u.dims.x), i32(rec_u.dims.y));
    let half_dims_f = vec2<f32>(half_dims);
    let inv_half = vec2<f32>(1.0) / half_dims_f;
    let debug_mode = rec_u.params.y;

    var sh_r = vec4<f32>(0.0);
    var sh_g = vec4<f32>(0.0);
    var sh_b = vec4<f32>(0.0);
    var sky_t = 1.0;
    var cov_signed = 0.0;
    var diag_val = 0.0;

    if (half_dims.x == out_dims.x && half_dims.y == out_dims.y) {
        sh_r = textureLoad(in_sh_r, px, 0);
        sh_g = textureLoad(in_sh_g, px, 0);
        sh_b = textureLoad(in_sh_b, px, 0);
        let m = textureLoad(in_sh_meta, px, 0);
        sky_t = m.x;
        cov_signed = m.y;
        diag_val = m.z;
    } else {
        // 2x2 geometry-aware (plane-distance + normal + depth) bilateral upsample from half-res SH
        let fcoord = out_uv * half_dims_f - vec2<f32>(0.5);
        let base = vec2<i32>(floor(fcoord));
        let frac = clamp(fcoord - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
        let plane_sigma = max(depth * 0.04, 0.04);
        let depth_sigma = max(depth * 0.10, 0.12);

        var sum_r = vec4<f32>(0.0);
        var sum_g = vec4<f32>(0.0);
        var sum_b = vec4<f32>(0.0);
        var sum_skyt = 0.0;
        var sum_cov = 0.0;
        var sum_diag = 0.0;
        var sum_w = 0.0;
        var best_w = -1.0;
        var best_hp = clamp(base, vec2<i32>(0), half_dims - vec2<i32>(1));

        for (var dy = 0; dy < 2; dy = dy + 1) {
            let wy = select(1.0 - frac.y, frac.y, dy != 0);
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let wx = select(1.0 - frac.x, frac.x, dx != 0);
                let hp = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), half_dims - vec2<i32>(1));
                let m = textureLoad(in_sh_meta, hp, 0);
                if (m.w >= 50000.0) {
                    continue;
                }
                let h_uv = (vec2<f32>(hp) + vec2<f32>(0.5)) * inv_half;
                let h_gpx = clamp(vec2<i32>(floor(h_uv * gdims_f)), vec2<i32>(0), gdims - vec2<i32>(1));
                let h_px_uv = (vec2<f32>(h_gpx) + vec2<f32>(0.5)) / gdims_f;
                let p_h = reconstruct_world_pos_rec(h_px_uv, m.w);
                let n_h = decode_octahedral_normal(textureLoad(gbuf_normal, h_gpx, 0).xy);
                let plane_d = abs(dot(p_h - p_c, n_c));
                let w_plane = exp(-plane_d / plane_sigma);
                let w_n = pow(max(dot(n_c, n_h), 0.0), 16.0);
                let w_d = exp(-abs(m.w - depth) / depth_sigma);
                let geom_w = w_plane * w_n * w_d;
                if (geom_w > best_w) {
                    best_w = geom_w;
                    best_hp = hp;
                }
                if (m.y > 1e-4) {
                    let w = wx * wy * max(geom_w, 1e-4);
                    sum_r = sum_r + textureLoad(in_sh_r, hp, 0) * w;
                    sum_g = sum_g + textureLoad(in_sh_g, hp, 0) * w;
                    sum_b = sum_b + textureLoad(in_sh_b, hp, 0) * w;
                    sum_skyt = sum_skyt + m.x * w;
                    sum_cov = sum_cov + m.y * w;
                    sum_diag = sum_diag + m.z * w;
                    sum_w = sum_w + w;
                }
            }
        }

        if (sum_w > 1e-4) {
            let inv_w = 1.0 / sum_w;
            sh_r = sum_r * inv_w;
            sh_g = sum_g * inv_w;
            sh_b = sum_b * inv_w;
            sky_t = clamp(sum_skyt * inv_w, 0.0, 1.0);
            cov_signed = sum_cov * inv_w;
            diag_val = select(sum_diag * inv_w, textureLoad(in_sh_meta, best_hp, 0).z, debug_mode == 55u);
        } else {
            sh_r = textureLoad(in_sh_r, best_hp, 0);
            sh_g = textureLoad(in_sh_g, best_hp, 0);
            sh_b = textureLoad(in_sh_b, best_hp, 0);
            let m = textureLoad(in_sh_meta, best_hp, 0);
            sky_t = m.x;
            cov_signed = m.y;
            diag_val = m.z;
        }
    }

    // Phase 0 GI Diagnostic Views (50..=54)
    if (debug_mode == 50u) {
        let col = heatmap_3stop(
            clamp(sky_t, 0.0, 1.0),
            vec3<f32>(0.07, 0.09, 0.13),
            vec3<f32>(0.29, 0.61, 0.86),
            vec3<f32>(0.92, 0.97, 1.0),
        );
        textureStore(out_diffuse, px, vec4<f32>(col, 1.0));
        return;
    }
    if (debug_mode == 51u) {
        var col = vec3<f32>(1.0, 0.18, 0.84); // Magenta = Sky Fallback (No Probe / No Atlas)
        if (cov_signed > 1e-4) {
            if (diag_val >= 2.5) {
                col = vec3<f32>(0.27, 0.69, 1.0); // Cyan-Blue = Converged Static Probe
            } else if (diag_val >= 1.5) {
                col = vec3<f32>(0.22, 0.82, 0.49); // Emerald = Valid Active Sparse Probe
            } else {
                col = vec3<f32>(0.96, 0.65, 0.18); // Amber = Atlas Fallback
            }
        }
        textureStore(out_diffuse, px, vec4<f32>(col, 1.0));
        return;
    }
    if (debug_mode == 52u) {
        let col = heatmap_4stop(
            clamp(diag_val * 2.0, 0.0, 1.0),
            vec3<f32>(0.09, 0.16, 0.46),
            vec3<f32>(0.16, 0.76, 0.43),
            vec3<f32>(0.96, 0.78, 0.20),
            vec3<f32>(0.96, 0.25, 0.18),
        );
        textureStore(out_diffuse, px, vec4<f32>(col, 1.0));
        return;
    }
    if (debug_mode == 53u) {
        let col = heatmap_3stop(
            clamp(diag_val * 2.0, 0.0, 1.0),
            vec3<f32>(0.12, 0.61, 0.35),
            vec3<f32>(0.96, 0.76, 0.18),
            vec3<f32>(0.96, 0.22, 0.18),
        );
        textureStore(out_diffuse, px, vec4<f32>(col, 1.0));
        return;
    }
    if (debug_mode == 54u) {
        let col = heatmap_3stop(
            clamp(diag_val, 0.0, 1.0),
            vec3<f32>(0.14, 0.65, 0.43),
            vec3<f32>(0.96, 0.73, 0.20),
            vec3<f32>(0.94, 0.22, 0.37),
        );
        textureStore(out_diffuse, px, vec4<f32>(col, 1.0));
        return;
    }
    if (debug_mode == 55u) {
        var col = vec3<f32>(0.14, 0.17, 0.23); // Dark slate = World RC far-field fallback
        if (diag_val >= 0.5) {
            let pid = u32(round(diag_val));
            let h = wrc_hash_u32(pid * 0x9E3779B9u + 0x85EBCA6Bu);
            let r = 0.28 + 0.68 * f32(h & 0xFFu) * (1.0 / 255.0);
            let g = 0.28 + 0.68 * f32((h >> 8u) & 0xFFu) * (1.0 / 255.0);
            let b = 0.28 + 0.68 * f32((h >> 16u) & 0xFFu) * (1.0 / 255.0);
            col = vec3<f32>(r, g, b);
        }
        textureStore(out_diffuse, px, vec4<f32>(col, 1.0));
        return;
    }

    // Normal Diffuse GI Evaluation using full-resolution `bent_n`
    if (cov_signed <= 0.0) {
        let sky_diff = select(vec3<f32>(0.0), eval_sky_sh_diffuse_rec(bent_n), show_sky);
        textureStore(out_diffuse, px, vec4<f32>(sky_diff, 1.0));
        return;
    }

    let sh = GeomericsL1(
        vec4<f32>(sh_r.x, sh_g.x, sh_b.x, sky_t),
        vec4<f32>(sh_r.yzw, 0.0),
        vec4<f32>(sh_g.yzw, 0.0),
        vec4<f32>(sh_b.yzw, 1.0),
    );
    let eval_res = eval_geomerics_l1(sh, bent_n);
    textureStore(out_diffuse, px, vec4<f32>(max(eval_res.rgb, vec3<f32>(0.0)), clamp(eval_res.w, 0.0, 1.0)));
}
