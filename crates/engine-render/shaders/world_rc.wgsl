// Prepended with `common/pbr_brdf.wgsl` + `common/surfel_clipmap.wgsl` + `common/octahedral.wgsl` + `common/world_rc.wgsl`.
// World-Space 3D Radiance Cascades (Design C-A):
//   - Sparse World-Space C0 (64^3 lock-free indirection -> up to 32,768 active probes, 4x4 oct -> Geomerics L1 SH)
//   - Dense World-Space C1-C3 (16^3 x 8^2, 8^3 x 16^2, 4^3 x 32^2) backed by 3-Cascade Anisotropic Surfel Clipmap VCT
//   - Strictly disjoint VCT intervals with optical-depth opacity, amortized workgroup midpoint anti-leak weights,
//     sky closure at C3 only, and C1 Geomerics L1 SH bake for O(1) world-space multi-bounce feedback.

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

struct WrcCounter {
    count: atomic<u32>,
    active_count: u32,
    pad0: u32,
    pad1: u32,
};

struct WrcIndirectArgs {
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    pad0: u32,
};

// ─── Global Group 0 Bindings (strictly unique @binding 0..17 across all entry points) ─
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style_u: StyleUniform;
@group(0) @binding(2) var<uniform> light_u: LightingUniform;
@group(0) @binding(3) var<uniform> wrc_u: WorldRcUniform;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(6) var surfel_vol: texture_3d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@group(0) @binding(8) var upper_cascade: texture_3d<f32>;
@group(0) @binding(9) var out_cascade: texture_storage_3d<rgba16float, write>;
@group(0) @binding(10) var out_c1_sh: texture_storage_3d<rgba16float, write>;
@group(0) @binding(11) var<storage, read_write> c0_indirection_rw: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> c0_counter_rw: WrcCounter;
@group(0) @binding(13) var<storage, read_write> c0_indirect_rw: WrcIndirectArgs;
@group(0) @binding(14) var<storage, read_write> c0_probe_coords_rw: array<u32>;
@group(0) @binding(15) var<storage, read> c0_coords_ro: array<u32>;
@group(0) @binding(16) var<storage, read> c0_counter_ro: array<u32>;
@group(0) @binding(17) var<storage, read_write> c0_sh_out: array<vec4<f32>>;

var<workgroup> wg_corner_w: array<f32, 8>;
var<workgroup> wg_corner_dir: array<vec3<f32>, 8>;
var<workgroup> wg_c1_rad: array<vec4<f32>, 64>;

var<workgroup> wg_c0_w: array<array<f32, 8>, 4>;
var<workgroup> wg_c0_dir: array<array<vec3<f32>, 8>, 4>;
var<workgroup> wg_c0_rad: array<array<vec4<f32>, 16>, 4>;
var<workgroup> wg_mark_seen: array<atomic<u32>, 64>;

fn reconstruct_world_pos_wrc(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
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

fn compute_view_dir_wrc(world_pos: vec3<f32>) -> vec3<f32> {
    if (cam.params.x > 0.5) {
        return normalize(vec3<f32>(cam.view[0].z, cam.view[1].z, cam.view[2].z));
    }
    return normalize(cam.eye_time.xyz - world_pos);
}

// Directional sky radiance for C3 top-level closure (scaled by sky_zenith.w, matches gi_ssr_composite sky style).
fn eval_wrc_sky_radiance(r_dir: vec3<f32>) -> vec3<f32> {
    if ((light_u.debug_flags.x & 4u) == 0u || light_u.sky_zenith.w <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let y = clamp(r_dir.y, -1.0, 1.0);
    let y_blur = mix(y, y * 0.55, 0.15);
    var col: vec3<f32>;
    if (y_blur >= 0.0) {
        col = mix(light_u.sky_horizon.rgb, light_u.sky_zenith.rgb, pow(y_blur, 0.60));
    } else {
        col = mix(light_u.sky_horizon.rgb, light_u.sky_ground.rgb, pow(-y_blur, 0.70));
    }
    if (light_u.sky_horizon.w > 0.5) {
        let sun_dir = normalize(style_u.sun_relight.xyz);
        let cos_s = max(dot(r_dir, sun_dir), 0.0);
        col = col + style_u.sun_color.rgb * (pow(cos_s, 14.0) * 0.20);
    }
    return max(col * light_u.sky_zenith.w, vec3<f32>(0.0));
}

// Amortized midpoint wall occlusion between `probe_pos` and an upper-cascade probe `parent_pos`.
fn sample_midpoint_wall_weight(probe_pos: vec3<f32>, parent_pos: vec3<f32>, trilin_w: f32) -> f32 {
    if (trilin_w <= 1e-5) {
        return 0.0;
    }
    let delta = parent_pos - probe_pos;
    let dist = length(delta);
    if (dist <= 1e-4) {
        return trilin_w;
    }
    let udir = delta / dist;
    let v_loc = max(surfel_voxel_size(0u, light_u.surfel_cascades), 0.05);
    let p_a = probe_pos + delta * 0.22;
    let p_b = probe_pos + delta * 0.52;
    let p_c = probe_pos + delta * 0.80;
    var wall_a = sample_surfel_fast_aniso(surfel_vol, linear_sampler, p_a, -udir, v_loc, light_u.surfel_cascades).a;
    wall_a = max(wall_a, sample_surfel_fast_aniso(surfel_vol, linear_sampler, p_b, -udir, v_loc, light_u.surfel_cascades).a);
    wall_a = max(wall_a, sample_surfel_fast_aniso(surfel_vol, linear_sampler, p_c, -udir, v_loc, light_u.surfel_cascades).a);
    if (dist * 0.52 > v_loc * 1.15) {
        wall_a = max(wall_a, sample_surfel_fast_aniso(surfel_vol, linear_sampler, p_b, udir, v_loc, light_u.surfel_cascades).a);
    }
    if (dist * 0.80 > v_loc * 1.15) {
        wall_a = max(wall_a, sample_surfel_fast_aniso(surfel_vol, linear_sampler, p_c, udir, v_loc, light_u.surfel_cascades).a);
    }
    let vis = smoothstep(0.42, 0.10, clamp(wall_a, 0.0, 1.0));
    return trilin_w * vis;
}

// ─── Pass 1: Clear C0 64^3 Indirection & Counter ─────────────────────────────
@compute @workgroup_size(64, 1, 1)
fn cs_wrc_c0_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < WRC_C0_DIM * WRC_C0_DIM * WRC_C0_DIM) {
        atomicStore(&c0_indirection_rw[idx], WRC_INVALID_SLOT);
    }
    if (idx == 0u) {
        atomicStore(&c0_counter_rw.count, 0u);
        c0_counter_rw.active_count = 0u;
    }
}

// ─── Pass 2: Mark Visible-Surface C0 Probe Corners (LDS Dedup + Pre-CAS Guard + Optional 2x2 Stride) ─
// Supports optional half-resolution 2x2 striding when `(wrc_u.screen_meta.w & 4u) != 0u`
// (dispatch `(rw.div_ceil(16), rh.div_ceil(16), 1)` instead of `(rw.div_ceil(8), rh.div_ceil(8), 1)`).
@compute @workgroup_size(8, 8, 1)
fn cs_wrc_c0_mark(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Uniform workgroup clear before any early return so workgroupBarrier() is strictly uniform
    let lidx = lid.y * 8u + lid.x;
    atomicStore(&wg_mark_seen[lidx], WRC_INVALID_SLOT);
    workgroupBarrier();

    let dims = vec2<i32>(textureDimensions(gbuf_depth));
    let stride = select(1u, 2u, (wrc_u.screen_meta.w & 4u) != 0u);
    let px = vec2<i32>(gid.xy * stride);
    if (px.x >= dims.x || px.y >= dims.y) {
        return;
    }
    let depth = textureLoad(gbuf_depth, px, 0).r;
    if (depth >= 900.0) {
        return;
    }

    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let world_pos = reconstruct_world_pos_wrc(uv, depth);
    let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
    let v = compute_view_dir_wrc(world_pos);

    let s0 = max(wrc_u.bounds.w / f32(WRC_C0_DIM), 1e-4);
    let p_q = world_pos + 0.30 * s0 * n + 0.10 * s0 * v;
    let grid_f = (p_q - wrc_u.bounds.xyz) / s0 - vec3<f32>(0.5);
    if (any(grid_f < vec3<f32>(-0.5)) || any(grid_f > vec3<f32>(f32(WRC_C0_DIM) - 0.5))) {
        return;
    }
    let base = vec3<i32>(floor(grid_f));

    for (var dz = 0; dz < 2; dz = dz + 1) {
        for (var dy = 0; dy < 2; dy = dy + 1) {
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let c = clamp(base + vec3<i32>(dx, dy, dz), vec3<i32>(0), vec3<i32>(i32(WRC_C0_DIM) - 1));
                let corner_pos = wrc_u.bounds.xyz + (vec3<f32>(c) + vec3<f32>(0.5)) * s0;
                // Keep only probes on the visible front hemisphere of thin walls
                if (dot(corner_pos - world_pos, n) < 0.0) {
                    continue;
                }
                let cell_id = (u32(c.z) * WRC_C0_DIM + u32(c.y)) * WRC_C0_DIM + u32(c.x);
                // Guard global CAS with read-only atomicLoad + on-chip workgroup deduplication (>99% fewer global atomics!)
                if (atomicLoad(&c0_indirection_rw[cell_id]) != WRC_INVALID_SLOT) {
                    continue;
                }
                let hslot = (cell_id ^ (cell_id >> 6u) ^ (cell_id >> 12u)) & 63u;
                if (atomicExchange(&wg_mark_seen[hslot], cell_id) == cell_id) {
                    continue;
                }
                if (atomicLoad(&c0_indirection_rw[cell_id]) != WRC_INVALID_SLOT) {
                    continue;
                }
                let res = atomicCompareExchangeWeak(&c0_indirection_rw[cell_id], WRC_INVALID_SLOT, WRC_CLAIMED_SLOT);
                if (res.exchanged) {
                    let slot = atomicAdd(&c0_counter_rw.count, 1u);
                    if (slot < WRC_MAX_C0_PROBES) {
                        c0_probe_coords_rw[slot] = u32(c.x) | (u32(c.y) << 8u) | (u32(c.z) << 16u);
                        atomicStore(&c0_indirection_rw[cell_id], slot);
                    } else {
                        atomicStore(&c0_indirection_rw[cell_id], WRC_INVALID_SLOT);
                    }
                }
            }
        }
    }
}

// ─── Pass 3: Prepare C0 Indirect Dispatch Args ───────────────────────────────
@compute @workgroup_size(1, 1, 1)
fn cs_wrc_c0_prepare_indirect() {
    let raw = atomicLoad(&c0_counter_rw.count);
    let clamped_count = min(raw, WRC_MAX_C0_PROBES);
    c0_counter_rw.active_count = clamped_count;
    c0_indirect_rw.wg_x = max((clamped_count + 3u) / 4u, 1u);
    c0_indirect_rw.wg_y = 1u;
    c0_indirect_rw.wg_z = 1u;
    c0_indirect_rw.pad0 = clamped_count;
}

// ─── Pass 4..6: Dense World Cascades C3 -> C2 -> C1 (+ In-Workgroup C1 SH Bake) ─
@compute @workgroup_size(8, 8, 1)
fn cs_wrc_dense_cascade(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cascade_idx = wrc_u.cascade_meta.x;
    let probe_dim = wrc_u.cascade_meta.y;
    let oct_dim = wrc_u.cascade_meta.z;
    let tiles_per_probe = max(oct_dim / 8u, 1u);

    let probe = vec3<u32>(
        wg_id.x / tiles_per_probe,
        wg_id.y / tiles_per_probe,
        wg_id.z
    );
    if (any(probe >= vec3<u32>(probe_dim))) {
        return;
    }
    let oct = vec2<u32>(
        (wg_id.x % tiles_per_probe) * 8u + lid.x,
        (wg_id.y % tiles_per_probe) * 8u + lid.y
    );
    let local_idx = lid.y * 8u + lid.x;

    let s_c = max(wrc_u.bounds.w / f32(probe_dim), 1e-4);
    let probe_pos = wrc_u.bounds.xyz + (vec3<f32>(probe) + vec3<f32>(0.5)) * s_c;

    let upper_dim = max(probe_dim / 2u, 1u);
    let s_up = s_c * 2.0;
    let up_f = (vec3<f32>(probe) + vec3<f32>(0.5)) * 0.5 - vec3<f32>(0.5);
    let up_base = vec3<i32>(floor(up_f));
    let up_frac = clamp(up_f - vec3<f32>(up_base), vec3<f32>(0.0), vec3<f32>(1.0));

    if (cascade_idx < 3u && local_idx < 8u) {
        let dx = i32(local_idx & 1u);
        let dy = i32((local_idx >> 1u) & 1u);
        let dz = i32((local_idx >> 2u) & 1u);
        let uc = clamp(up_base + vec3<i32>(dx, dy, dz), vec3<i32>(0), vec3<i32>(i32(upper_dim) - 1));
        let parent_pos = wrc_u.bounds.xyz + (vec3<f32>(uc) + vec3<f32>(0.5)) * s_up;
        let wx = select(1.0 - up_frac.x, up_frac.x, dx != 0);
        let wy = select(1.0 - up_frac.y, up_frac.y, dy != 0);
        let wz = select(1.0 - up_frac.z, up_frac.z, dz != 0);
        let trilin_w = wx * wy * wz;
        wg_corner_w[local_idx] = sample_midpoint_wall_weight(probe_pos, parent_pos, trilin_w);
        let delta = parent_pos - probe_pos;
        let dlen = length(delta);
        wg_corner_dir[local_idx] = select(vec3<f32>(0.0, 1.0, 0.0), delta / max(dlen, 1e-5), dlen > 1e-4);
    }
    workgroupBarrier();

    // Disjoint interval VCT trace (with overlap margin for probe parallax)
    let dir = oct_cell_center_dir(oct, oct_dim);
    let tan_half = 2.0 / f32(oct_dim);
    var t_start = 0.0;
    var t_end = wrc_u.intervals.y;
    var max_steps = 16;
    if (cascade_idx == 2u) {
        t_start = max(wrc_u.intervals.y - 1.45 * s_c, wrc_u.intervals.x * 0.40);
        t_end = wrc_u.intervals.z;
        max_steps = 16;
    } else if (cascade_idx >= 3u) {
        t_start = max(wrc_u.intervals.z - 1.45 * s_c, wrc_u.intervals.y * 0.40);
        t_end = wrc_u.intervals.w;
        max_steps = 16;
    }

    let vct_enabled = (light_u.debug_flags.x & 8u) != 0u;
    let vct_gain = select(0.0, light_u.gi_weights.x, vct_enabled);
    let trace_res = trace_aniso_surfel_interval(
        surfel_vol,
        linear_sampler,
        probe_pos,
        dir,
        t_start,
        t_end,
        tan_half,
        max_steps,
        light_u.surfel_cascades
    );
    let l_loc = trace_res.rgb * vct_gain;
    let t_loc = trace_res.a;

    var l_out = vec3<f32>(0.0);
    var t_out = t_loc;

    if (cascade_idx >= 3u) {
        let sky_rad = eval_wrc_sky_radiance(dir);
        l_out = l_loc + t_loc * sky_rad;
        t_out = t_loc;
    } else {
        let upper_oct_dim = oct_dim * 2u;
        var acc_l = vec3<f32>(0.0);
        var acc_t = 0.0;
        var acc_w = 0.0;

        var raw_l = vec3<f32>(0.0);
        var raw_t = 0.0;
        var raw_w = 0.0;

        for (var k = 0u; k < 8u; k = k + 1u) {
            let dx = i32(k & 1u);
            let dy = i32((k >> 1u) & 1u);
            let dz = i32((k >> 2u) & 1u);
            let wx = select(1.0 - up_frac.x, up_frac.x, dx != 0);
            let wy = select(1.0 - up_frac.y, up_frac.y, dy != 0);
            let wz = select(1.0 - up_frac.z, up_frac.z, dz != 0);
            let trilin_w = wx * wy * wz;
            if (trilin_w <= 1e-5) {
                continue;
            }
            let uc = clamp(up_base + vec3<i32>(dx, dy, dz), vec3<i32>(0), vec3<i32>(i32(upper_dim) - 1));
            let base_tx = vec2<i32>(uc.x * i32(upper_oct_dim), uc.y * i32(upper_oct_dim));

            var sub_l = vec3<f32>(0.0);
            var sub_t = 0.0;
            var sub_w = 0.0;
            for (var oy = 0u; oy < 2u; oy = oy + 1u) {
                for (var ox = 0u; ox < 2u; ox = ox + 1u) {
                    let child_oct = oct * 2u + vec2<u32>(ox, oy);
                    let cdir = oct_cell_center_dir(child_oct, upper_oct_dim);
                    let cw = wrc_oct_solid_angle_weight(cdir);
                    let texel = vec3<i32>(base_tx.x + i32(child_oct.x), base_tx.y + i32(child_oct.y), uc.z);
                    let s = max(textureLoad(upper_cascade, texel, 0), vec4<f32>(0.0));
                    sub_l = sub_l + s.rgb * cw;
                    sub_t = sub_t + clamp(s.a, 0.0, 1.0) * cw;
                    sub_w = sub_w + cw;
                }
            }
            let c_l = sub_l / max(sub_w, 1e-5);
            let c_t = sub_t / max(sub_w, 1e-5);

            raw_l = raw_l + c_l * trilin_w;
            raw_t = raw_t + c_t * trilin_w;
            raw_w = raw_w + trilin_w;

            let dir_pref = mix(0.15, 1.0, smoothstep(-0.45, 0.15, dot(dir, wg_corner_dir[k])));
            let w_vis = wg_corner_w[k] * dir_pref;
            if (w_vis > 1e-5) {
                acc_l = acc_l + c_l * w_vis;
                acc_t = acc_t + c_t * w_vis;
                acc_w = acc_w + w_vis;
            }
        }

        let vis_cov = smoothstep(0.0, 0.04, acc_w / max(raw_w, 1e-5));
        let far_l = select(vec3<f32>(0.0), (acc_l / max(acc_w, 1e-5)) * vis_cov, acc_w > 1e-5);
        let far_t = select(0.0, (acc_t / max(acc_w, 1e-5)) * vis_cov, acc_w > 1e-5);
        l_out = l_loc + t_loc * far_l;
        t_out = t_loc * far_t;
    }

    let out_val = vec4<f32>(max(l_out, vec3<f32>(0.0)), clamp(t_out, 0.0, 1.0));
    let dst_coord = vec3<i32>(i32(probe.x * oct_dim + oct.x), i32(probe.y * oct_dim + oct.y), i32(probe.z));
    textureStore(out_cascade, dst_coord, out_val);

    // For C1 (oct_dim == 8 -> 64 threads == entire probe), bake Geomerics L1 SH into `out_c1_sh`
    if (cascade_idx == 1u) {
        wg_c1_rad[local_idx] = out_val;
        workgroupBarrier();

        if (local_idx < 4u) {
            var l0 = vec3<f32>(0.0);
            var ur = vec3<f32>(0.0);
            var ug = vec3<f32>(0.0);
            var ub = vec3<f32>(0.0);
            var t_avg = 0.0;
            var w_sum = 0.0;
            for (var i = 0u; i < 64u; i = i + 1u) {
                let o = vec2<u32>(i % 8u, i / 8u);
                let d_i = oct_cell_center_dir(o, 8u);
                let w_i = wrc_oct_solid_angle_weight(d_i);
                let rad_t = wg_c1_rad[i];
                l0 = l0 + rad_t.rgb * w_i;
                ur = ur + d_i * (rad_t.r * w_i);
                ug = ug + d_i * (rad_t.g * w_i);
                ub = ub + d_i * (rad_t.b * w_i);
                t_avg = t_avg + rad_t.a * w_i;
                w_sum = w_sum + w_i;
            }
            let inv_w = 1.0 / max(w_sum, 1e-5);
            var out_vec = vec4<f32>(l0 * inv_w, clamp(t_avg * inv_w, 0.0, 1.0));
            if (local_idx == 1u) {
                out_vec = vec4<f32>(ur * inv_w, 0.0);
            } else if (local_idx == 2u) {
                out_vec = vec4<f32>(ug * inv_w, 0.0);
            } else if (local_idx == 3u) {
                out_vec = vec4<f32>(ub * inv_w, 0.0);
            }
            let sh_coord = vec3<i32>(i32(local_idx * WRC_C1_DIM + probe.x), i32(probe.y), i32(probe.z));
            textureStore(out_c1_sh, sh_coord, out_vec);
        }
    }
}

// ─── Pass 7: Indirect Sparse C0 Trace + C1 Merge + Geomerics L1 SH Bake ──────
// 4 C0 probes per workgroup (`@workgroup_size(16, 4, 1)`): each probe uses 16 lanes = 4x4 oct.
@compute @workgroup_size(16, 4, 1)
fn cs_wrc_c0_trace_merge_bake(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let active_count = min(c0_counter_ro[1], WRC_MAX_C0_PROBES);
    let slot = wg_id.x * 4u + lid.y;
    let is_valid = slot < active_count;

    var probe_pos = vec3<f32>(0.0);
    var up_f = vec3<f32>(0.0);
    var up_base = vec3<i32>(0);
    var up_frac = vec3<f32>(0.0);
    let s0 = max(wrc_u.bounds.w / f32(WRC_C0_DIM), 1e-4);
    let s1 = max(wrc_u.bounds.w / f32(WRC_C1_DIM), 1e-4);

    if (is_valid) {
        let packed = c0_coords_ro[slot];
        let ic = vec3<u32>(packed & 0xFFu, (packed >> 8u) & 0xFFu, (packed >> 16u) & 0xFFu);
        probe_pos = wrc_u.bounds.xyz + (vec3<f32>(ic) + vec3<f32>(0.5)) * s0;
        up_f = (vec3<f32>(ic) + vec3<f32>(0.5)) * 0.25 - vec3<f32>(0.5);
        up_base = vec3<i32>(floor(up_f));
        up_frac = clamp(up_f - vec3<f32>(up_base), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    if (is_valid && lid.x < 8u) {
        let k = lid.x;
        let dx = i32(k & 1u);
        let dy = i32((k >> 1u) & 1u);
        let dz = i32((k >> 2u) & 1u);
        let uc = clamp(up_base + vec3<i32>(dx, dy, dz), vec3<i32>(0), vec3<i32>(i32(WRC_C1_DIM) - 1));
        let parent_pos = wrc_u.bounds.xyz + (vec3<f32>(uc) + vec3<f32>(0.5)) * s1;
        let wx = select(1.0 - up_frac.x, up_frac.x, dx != 0);
        let wy = select(1.0 - up_frac.y, up_frac.y, dy != 0);
        let wz = select(1.0 - up_frac.z, up_frac.z, dz != 0);
        let trilin_w = wx * wy * wz;
        wg_c0_w[lid.y][k] = sample_midpoint_wall_weight(probe_pos, parent_pos, trilin_w);
        let delta = parent_pos - probe_pos;
        let dlen = length(delta);
        wg_c0_dir[lid.y][k] = select(vec3<f32>(0.0, 1.0, 0.0), delta / max(dlen, 1e-5), dlen > 1e-4);
    }
    workgroupBarrier();

    if (is_valid) {
        let oct = vec2<u32>(lid.x % 4u, lid.x / 4u);
        let dir = oct_cell_center_dir(oct, 4u);
        let vct_enabled = (light_u.debug_flags.x & 8u) != 0u;
        let vct_gain = select(0.0, light_u.gi_weights.x, vct_enabled);

        let trace_res = trace_aniso_surfel_interval(
            surfel_vol,
            linear_sampler,
            probe_pos,
            dir,
            0.0,
            wrc_u.intervals.x,
            0.553,
            14,
            light_u.surfel_cascades
        );
        let l_loc = trace_res.rgb * vct_gain;
        let t_loc = trace_res.a;

        var acc_l = vec3<f32>(0.0);
        var acc_t = 0.0;
        var acc_w = 0.0;
        var raw_l = vec3<f32>(0.0);
        var raw_t = 0.0;
        var raw_w = 0.0;

        for (var k = 0u; k < 8u; k = k + 1u) {
            let dx = i32(k & 1u);
            let dy = i32((k >> 1u) & 1u);
            let dz = i32((k >> 2u) & 1u);
            let wx = select(1.0 - up_frac.x, up_frac.x, dx != 0);
            let wy = select(1.0 - up_frac.y, up_frac.y, dy != 0);
            let wz = select(1.0 - up_frac.z, up_frac.z, dz != 0);
            let trilin_w = wx * wy * wz;
            if (trilin_w <= 1e-5) {
                continue;
            }
            let uc = clamp(up_base + vec3<i32>(dx, dy, dz), vec3<i32>(0), vec3<i32>(i32(WRC_C1_DIM) - 1));
            let base_tx = vec2<i32>(uc.x * 8, uc.y * 8);

            var sub_l = vec3<f32>(0.0);
            var sub_t = 0.0;
            var sub_w = 0.0;
            for (var oy = 0u; oy < 2u; oy = oy + 1u) {
                for (var ox = 0u; ox < 2u; ox = ox + 1u) {
                    let child_oct = oct * 2u + vec2<u32>(ox, oy);
                    let cdir = oct_cell_center_dir(child_oct, 8u);
                    let cw = wrc_oct_solid_angle_weight(cdir);
                    let texel = vec3<i32>(base_tx.x + i32(child_oct.x), base_tx.y + i32(child_oct.y), uc.z);
                    let s = max(textureLoad(upper_cascade, texel, 0), vec4<f32>(0.0));
                    sub_l = sub_l + s.rgb * cw;
                    sub_t = sub_t + clamp(s.a, 0.0, 1.0) * cw;
                    sub_w = sub_w + cw;
                }
            }
            let c_l = sub_l / max(sub_w, 1e-5);
            let c_t = sub_t / max(sub_w, 1e-5);

            raw_l = raw_l + c_l * trilin_w;
            raw_t = raw_t + c_t * trilin_w;
            raw_w = raw_w + trilin_w;

            let dir_pref = mix(0.05, 1.0, smoothstep(-0.25, 0.25, dot(dir, wg_c0_dir[lid.y][k])));
            let w_vis = wg_c0_w[lid.y][k] * dir_pref;
            if (w_vis > 1e-5) {
                acc_l = acc_l + c_l * w_vis;
                acc_t = acc_t + c_t * w_vis;
                acc_w = acc_w + w_vis;
            }
        }

        let vis_cov = smoothstep(0.0, 0.04, acc_w / max(raw_w, 1e-5));
        let far_l = select(vec3<f32>(0.0), (acc_l / max(acc_w, 1e-5)) * vis_cov, acc_w > 1e-5);
        let far_t = select(0.0, (acc_t / max(acc_w, 1e-5)) * vis_cov, acc_w > 1e-5);
        wg_c0_rad[lid.y][lid.x] = vec4<f32>(max(l_loc + t_loc * far_l, vec3<f32>(0.0)), clamp(t_loc * far_t, 0.0, 1.0));
    }
    workgroupBarrier();

    if (is_valid && lid.x < 4u) {
        var l0 = vec3<f32>(0.0);
        var ur = vec3<f32>(0.0);
        var ug = vec3<f32>(0.0);
        var ub = vec3<f32>(0.0);
        var t_avg = 0.0;
        var w_sum = 0.0;
        for (var i = 0u; i < 16u; i = i + 1u) {
            let o = vec2<u32>(i % 4u, i / 4u);
            let d_i = oct_cell_center_dir(o, 4u);
            let w_i = wrc_oct_solid_angle_weight(d_i);
            let rad_t = wg_c0_rad[lid.y][i];
            l0 = l0 + rad_t.rgb * w_i;
            ur = ur + d_i * (rad_t.r * w_i);
            ug = ug + d_i * (rad_t.g * w_i);
            ub = ub + d_i * (rad_t.b * w_i);
            t_avg = t_avg + rad_t.a * w_i;
            w_sum = w_sum + w_i;
        }
        let inv_w = 1.0 / max(w_sum, 1e-5);
        var out_vec = vec4<f32>(l0 * inv_w, clamp(t_avg * inv_w, 0.0, 1.0));
        if (lid.x == 1u) {
            out_vec = vec4<f32>(ur * inv_w, 0.0);
        } else if (lid.x == 2u) {
            out_vec = vec4<f32>(ug * inv_w, 0.0);
        } else if (lid.x == 3u) {
            out_vec = vec4<f32>(ub * inv_w, 0.0);
        }
        c0_sh_out[slot * 4u + lid.x] = out_vec;
    }
}

// ─── Pass 8: Low-Frequency Full-Scene Far World RC (16^3 x 8^2 -> 64x16x16 Geomerics L1 SH) ─
// Time-sliced along Z: dispatches `(16, 16, z_slice_count)` so only `z_slice_count` Z-slices
// update per frame (4/16 = 1/4 Hz amortized), writing into `out_c1_sh` (bound to `far_sh_dst`)
// and temporally blending with `upper_cascade` (bound to `far_sh_prev`) with deadband lock.
@compute @workgroup_size(8, 8, 1)
fn cs_wrc_far_update(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let probe_dim = max(wrc_u.far_meta.w, 1u);
    let z_start = wrc_u.far_meta.x;
    let z_count = wrc_u.far_meta.y;
    if (wg_id.z >= z_count) {
        return;
    }
    let probe = vec3<u32>(wg_id.x, wg_id.y, z_start + wg_id.z);
    if (any(probe >= vec3<u32>(probe_dim))) {
        return;
    }
    let oct = lid.xy;
    let local_idx = lid.y * 8u + lid.x;

    let s_far = max(wrc_u.far_bounds.w / f32(probe_dim), 1e-4);
    let probe_pos = wrc_u.far_bounds.xyz + (vec3<f32>(probe) + vec3<f32>(0.5)) * s_far;
    let dir = oct_cell_center_dir(oct, 8u);
    let tan_half = 2.0 / 8.0;
    let t_end = max(wrc_u.far_bounds.w * 1.10, 48.0);

    let vct_enabled = (light_u.debug_flags.x & 8u) != 0u;
    let vct_gain = select(0.0, light_u.gi_weights.x, vct_enabled);
    let trace_res = trace_aniso_surfel_interval(
        surfel_vol,
        linear_sampler,
        probe_pos,
        dir,
        0.0,
        t_end,
        tan_half,
        18,
        light_u.surfel_cascades
    );
    let l_loc = trace_res.rgb * vct_gain;
    let t_loc = trace_res.a;
    let sky_rad = eval_wrc_sky_radiance(dir);
    let l_out = max(l_loc + t_loc * sky_rad, vec3<f32>(0.0));

    wg_c1_rad[local_idx] = vec4<f32>(l_out, clamp(t_loc, 0.0, 1.0));
    workgroupBarrier();

    if (local_idx < 4u) {
        var l0 = vec3<f32>(0.0);
        var ur = vec3<f32>(0.0);
        var ug = vec3<f32>(0.0);
        var ub = vec3<f32>(0.0);
        var t_avg = 0.0;
        var w_sum = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) {
            let o = vec2<u32>(i % 8u, i / 8u);
            let d_i = oct_cell_center_dir(o, 8u);
            let w_i = wrc_oct_solid_angle_weight(d_i);
            let rad_t = wg_c1_rad[i];
            l0 = l0 + rad_t.rgb * w_i;
            ur = ur + d_i * (rad_t.r * w_i);
            ug = ug + d_i * (rad_t.g * w_i);
            ub = ub + d_i * (rad_t.b * w_i);
            t_avg = t_avg + rad_t.a * w_i;
            w_sum = w_sum + w_i;
        }
        let inv_w = 1.0 / max(w_sum, 1e-5);
        var cur_vec = vec4<f32>(l0 * inv_w, clamp(t_avg * inv_w, 0.0, 1.0));
        if (local_idx == 1u) {
            cur_vec = vec4<f32>(ur * inv_w, 0.0);
        } else if (local_idx == 2u) {
            cur_vec = vec4<f32>(ug * inv_w, 0.0);
        } else if (local_idx == 3u) {
            cur_vec = vec4<f32>(ub * inv_w, 0.0);
        }

        let sh_coord = vec3<i32>(i32(local_idx * probe_dim + probe.x), i32(probe.y), i32(probe.z));
        let reset = wrc_u.far_meta.z != 0u;
        var final_vec = cur_vec;
        if (!reset) {
            let prev_vec = textureLoad(upper_cascade, sh_coord, 0);
            let eps = max(abs(prev_vec) * 0.005, vec4<f32>(0.002));
            let locked = all(abs(cur_vec - prev_vec) <= eps);
            final_vec = select(mix(prev_vec, cur_vec, 0.85), prev_vec, locked);
        }
        textureStore(out_c1_sh, sh_coord, final_vec);
    }
}
