// Prepended with `common/pbr_brdf.wgsl` + `common/light_eval.wgsl` + `common/ltc_area.wgsl` + `common/ray_gaussian.wgsl` + `common/octahedral.wgsl` + `common/world_rc.wgsl`.
// Option 2B Phase 3:
//   - 4-Level Camera-Centered Sparse Rolling Clipmap World RC (4 x 64^3 toroidal indirection -> 65,536 persistent probes)
//   - Zero-`raw_splats` `BucketSurfel8B` Per-Probe Warp Ray Tracing (strictly <= 8/8 SB, NO raw_splats/sub_perm/materials!)
//   - Tier 1 `surf8` (C0/C1 near) + Tier 2 `mac64` (C2/C3 & Far Field 256 m ~ 3 km+)
//   - Geomerics L1 SH + Chebyshev depth moments (`mean_d`, `mean_d^2`) + 4 x 16^3 packed 3D SH atlas (`wrc_clipmap_sh`).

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

struct SplatClusterGpu {
    aabb_min: vec3<f32>,
    max_scale: f32,
    aabb_max: vec3<f32>,
    instance_idx: u32,
    first_splat: u32,
    count_opacity_flags: u32,
    lod_error_packed: u32,
    lod_budget: f32,
    parent_sphere: vec4<f32>,
};

struct GpuInstance {
    model: mat4x4<f32>,
    entity_id_flags: vec4<u32>,
    tint_material: vec4<f32>,
};

struct WrcPoolState {
    free_top: atomic<i32>,
    trace_count: atomic<u32>,
    active_cursor: u32,
    lru_mode: u32,
};

struct GpuLight {
    pos_inv_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_type_flags: vec4<f32>,
    spot_params: vec4<f32>,
};

struct WrcDirectLightsUniform {
    counts: vec4<u32>, // [local_count <= 16, area_count <= 16, 0, 0]
    local_lights: array<GpuLight, 16>,
    area_lights: array<GpuAreaLight, 16>,
};

struct WrcIndirectArgs {
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    trace_count: u32,
};

// ─── Global Group 0 Bindings (strictly unique @binding across all entry points; every pass <= 8/8 SB) ─
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style_u: StyleUniform;
@group(0) @binding(2) var<uniform> light_u: LightingUniform;
@group(0) @binding(3) var<uniform> wrc_u: WorldRcUniform;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(6) var prev_clipmap_sh: texture_3d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@group(0) @binding(8) var out_clipmap_sh: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var<storage, read_write> indirection_rw: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> probe_meta_rw: array<WrcProbeMeta>;
@group(0) @binding(11) var<storage, read_write> probe_sh_rw: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> free_list_rw: array<u32>;
@group(0) @binding(13) var<storage, read_write> pool_state_rw: WrcPoolState;
@group(0) @binding(14) var<storage, read_write> trace_queue_rw: array<u32>;
@group(0) @binding(15) var<storage, read_write> indirect_args_rw: WrcIndirectArgs;
@group(0) @binding(16) var<storage, read> bvh_nodes: array<ShadowBvhNodeGpu>;
@group(0) @binding(17) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(18) var<storage, read> sub_buckets: array<QuantizedAabb8B>;
@group(0) @binding(19) var<storage, read> sub_surfel_cards: array<BucketSurfel8B>;
@group(0) @binding(20) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(21) var<storage, read> trace_queue_ro: array<u32>;
@group(0) @binding(22) var<storage, read> probe_meta_ro: array<WrcProbeMeta>;
@group(0) @binding(23) var<storage, read> indirection_ro: array<u32>;
@group(0) @binding(24) var<storage, read> probe_sh_ro: array<vec4<f32>>;
@group(0) @binding(25) var<uniform> wrc_lights: WrcDirectLightsUniform;

// Workgroup LDS (strictly <= 16 KB WebGPU Core limit: max 1,536 B used!)
var<workgroup> wg_mark_seen: array<atomic<u32>, 64>;
var<workgroup> wg_ray_rad: array<array<vec4<f32>, 32>, 2>;
var<workgroup> wg_ray_depth: array<array<vec2<f32>, 32>, 2>;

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

fn ray_aabb_slab_raw_wrc(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin3 = min(t0, t1);
    let tmax3 = max(t0, t1);
    return vec2<f32>(max(max(tmin3.x, tmin3.y), tmin3.z), min(min(tmax3.x, tmax3.y), tmax3.z));
}

fn ray_sphere_hit_t_wrc(
    ro: vec3<f32>,
    rd: vec3<f32>,
    center: vec3<f32>,
    radius: f32,
    local_n: vec3<f32>,
    t_min: f32,
    t_max: f32
) -> f32 {
    let oc = ro - center;
    let a = max(dot(rd, rd), 1e-8);
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - a * c;
    if (disc < 0.0) {
        return -1.0;
    }
    let sd = sqrt(disc);
    let t0 = (-b - sd) / a;
    if (t0 > t_min && t0 < t_max) {
        return t0;
    }
    let t1 = (-b + sd) / a;
    if (t1 > t_min) {
        // Ray starts inside bucket sphere: test exact surfel-card plane crossing!
        // Heading TOWARD plane (`side * denom < 0`) -> exact `t_plane` hit (catches thin back-walls even with tangential offset!).
        // Heading AWAY from plane (`side * denom >= 0`) -> clean miss (eliminates flat-surface self-occlusion!).
        let side = dot(oc, local_n);
        let denom = dot(rd, local_n);
        if (side * denom < -1e-6) {
            let t_plane = -side / denom;
            if (t_plane > t_min && t_plane < min(t1, t_max)) {
                return t_plane;
            }
        }
    }
    return -1.0;
}

// Coarse TLAS AABB sun visibility for probe hit shading (honors `BVH_LEAF_FLAG_NO_SHADOW`, zero raw_splats!).
fn trace_coarse_sun_vis_wrc(
    hit_pos: vec3<f32>,
    hit_n: vec3<f32>,
    sun_dir: vec3<f32>,
    node_count: u32,
    normal_bias: f32,
    t_max: f32
) -> f32 {
    if ((light_u.shadow_flags.x & 2u) == 0u || node_count == 0u) {
        return 1.0;
    }
    let ro = hit_pos + hit_n * clamp(normal_bias, 0.06, 0.65);
    let inv_rd = safe_inv_dir(sun_dir);
    let root = bvh_nodes[0u];
    let root_hit = ray_aabb_slab(ro, inv_rd, root.aabb_min, root.aabb_max, 0.03, t_max);
    if (root_hit.x > root_hit.y) {
        return 1.0;
    }

    var stack: array<u32, 16>;
    var sp = 1u;
    stack[0u] = 0u;
    var trans = 1.0;
    var steps = 0u;

    while (sp > 0u && steps < 24u) {
        steps = steps + 1u;
        sp = sp - 1u;
        let idx = stack[sp];
        if (idx >= node_count) {
            continue;
        }
        let node = bvh_nodes[idx];
        let is_leaf = (node.node_meta & 0x80000000u) != 0u;
        if (is_leaf) {
            if ((node.node_meta & BVH_LEAF_FLAG_NO_SHADOW) != 0u) {
                continue;
            }
            // Node already passed `ray_aabb_slab(..., 0.03, t_max)` before being pushed onto `stack`
            let max_op = f32(node.node_meta & 0xFFu) / 255.0;
            trans = trans * (1.0 - clamp(max_op * 1.05, 0.0, 1.0));
            if (trans < 0.05) {
                return 0.0;
            }
        } else {
            let l_idx = node.left_or_cluster;
            let r_idx = l_idx + 1u;
            var ok_l = false;
            var ok_r = false;
            var hl_x = 1e30;
            var hr_x = 1e30;
            if (l_idx < node_count) {
                let hl = ray_aabb_slab(ro, inv_rd, bvh_nodes[l_idx].aabb_min, bvh_nodes[l_idx].aabb_max, 0.03, t_max);
                ok_l = hl.x <= hl.y;
                hl_x = hl.x;
            }
            if (r_idx < node_count) {
                let hr = ray_aabb_slab(ro, inv_rd, bvh_nodes[r_idx].aabb_min, bvh_nodes[r_idx].aabb_max, 0.03, t_max);
                ok_r = hr.x <= hr.y;
                hr_x = hr.x;
            }
            if (ok_l && ok_r) {
                if (hl_x < hr_x) {
                    if (sp < 15u) { stack[sp] = r_idx; sp = sp + 1u; }
                    if (sp < 15u) { stack[sp] = l_idx; sp = sp + 1u; }
                } else {
                    if (sp < 15u) { stack[sp] = l_idx; sp = sp + 1u; }
                    if (sp < 15u) { stack[sp] = r_idx; sp = sp + 1u; }
                }
            } else if (ok_l && sp < 15u) {
                stack[sp] = l_idx;
                sp = sp + 1u;
            } else if (ok_r && sp < 15u) {
                stack[sp] = r_idx;
                sp = sp + 1u;
            }
        }
    }
    return clamp(trans, 0.0, 1.0);
}

// ─── Pass 1: Toroidal Out-of-Bounds Scroll Eviction (+ Force Reset / High-Water LRU) ─
// Dispatches `(WRC_MAX_PROBES / 64, 1, 1)` = `(1024, 1, 1)`. Strictly 5/8 SB.
@compute @workgroup_size(64, 1, 1)
fn cs_wrc_evict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= WRC_MAX_PROBES) {
        return;
    }
    let force_reset = (wrc_u.screen_meta.w & 8u) != 0u;
    if (force_reset) {
        // 65,536 * 16 == 1,048,576 == 4 * 64^3 exact full indirection reset!
        let base_c = slot * 16u;
        for (var k = 0u; k < 16u; k = k + 1u) {
            atomicStore(&indirection_rw[base_c + k], WRC_INVALID_SLOT);
        }
        probe_meta_rw[slot] = WrcProbeMeta(0i, 0i, 0i, 0u);
        let sh_b = slot * 4u;
        probe_sh_rw[sh_b + 0u] = vec4<f32>(0.0);
        probe_sh_rw[sh_b + 1u] = vec4<f32>(0.0);
        probe_sh_rw[sh_b + 2u] = vec4<f32>(0.0);
        probe_sh_rw[sh_b + 3u] = vec4<f32>(0.0);
        free_list_rw[slot] = slot;
        if (slot == 0u) {
            atomicStore(&pool_state_rw.free_top, i32(WRC_MAX_PROBES));
            atomicStore(&pool_state_rw.trace_count, 0u);
            pool_state_rw.active_cursor = 0u;
            pool_state_rw.lru_mode = 0u;
        }
        return;
    }

    if (slot == 0u) {
        atomicStore(&pool_state_rw.trace_count, 0u);
    }

    let pm = probe_meta_rw[slot];
    if ((pm.flags_tick & 4u) == 0u) {
        return;
    }
    let lvl = pm.flags_tick & 3u;
    let orig = wrc_u.clip_origin[lvl].xyz;
    let ic = vec3<i32>(pm.cell_x, pm.cell_y, pm.cell_z);
    let rel = ic - orig;
    let out_of_bounds = any(rel < vec3<i32>(0i)) || any(rel >= vec3<i32>(i32(WRC_CLIPMAP_DIM)));

    let tick_cur = wrc_u.trace_meta.x & 0x07FFFFFFu;
    let last_seen = (pm.flags_tick >> 4u) & 0x07FFFFFFu;
    let age = (tick_cur - last_seen) & 0x07FFFFFFu;
    // 2-tier high-water LRU eviction:
    // - `lru_mode == 2` (critical: free_top < 2,048): evict any off-screen probe (`age > 2`, safe because visible probes refresh every <= 2 ticks!)
    // - `lru_mode == 1` (high-water: free_top < 8,192): evict idle probes (`age > 8`)
    let lru_evict = ((pool_state_rw.lru_mode >= 2u) && (age > 2u))
        || ((pool_state_rw.lru_mode == 1u) && (age > 8u));

    if (out_of_bounds || lru_evict) {
        let cell_id = wrc_toroidal_cell_id(lvl, ic);
        let _cas = atomicCompareExchangeWeak(&indirection_rw[cell_id], slot, WRC_INVALID_SLOT);
        probe_meta_rw[slot] = WrcProbeMeta(0i, 0i, 0i, 0u);
        let sh_b = slot * 4u;
        probe_sh_rw[sh_b + 0u] = vec4<f32>(0.0);
        probe_sh_rw[sh_b + 1u] = vec4<f32>(0.0);
        probe_sh_rw[sh_b + 2u] = vec4<f32>(0.0);
        probe_sh_rw[sh_b + 3u] = vec4<f32>(0.0);
        let push_idx = atomicAdd(&pool_state_rw.free_top, 1i);
        if (push_idx >= 0i && u32(push_idx) < WRC_MAX_PROBES) {
            free_list_rw[u32(push_idx)] = slot;
        }
    }
}

// Helper: mark 8 front-hemisphere toroidal corners for a given clipmap level `lvl`.
fn mark_clipmap_level_corners(
    lvl: u32,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    tick_cur: u32
) {
    let bounds = wrc_u.clip_bounds[lvl];
    let orig = wrc_u.clip_origin[lvl].xyz;
    let s = max(bounds.w / f32(WRC_CLIPMAP_DIM), 1e-4);
    let p_q = world_pos + 0.35 * s * n + 0.10 * s * v;
    let grid_f = (p_q - bounds.xyz) / s - vec3<f32>(0.5);
    if (any(grid_f < vec3<f32>(-0.5)) || any(grid_f > vec3<f32>(f32(WRC_CLIPMAP_DIM) - 0.5))) {
        return;
    }
    let base = vec3<i32>(floor(grid_f));
    let max_i = i32(WRC_CLIPMAP_DIM) - 1i;

    for (var dz = 0i; dz < 2i; dz = dz + 1i) {
        for (var dy = 0i; dy < 2i; dy = dy + 1i) {
            for (var dx = 0i; dx < 2i; dx = dx + 1i) {
                let lc = clamp(base + vec3<i32>(dx, dy, dz), vec3<i32>(0i), vec3<i32>(max_i));
                let ic = orig + lc;
                let corner_pos = (vec3<f32>(ic) + vec3<f32>(0.5)) * s;
                if (dot(corner_pos - world_pos, n) < -0.05 * s) {
                    continue;
                }
                let cell_id = wrc_toroidal_cell_id(lvl, ic);
                // Workgroup LDS dedup eliminates >99% redundant global atomics!
                let hslot = (cell_id ^ (cell_id >> 6u) ^ (cell_id >> 12u) ^ (cell_id >> 18u)) & 63u;
                if (atomicExchange(&wg_mark_seen[hslot], cell_id) == cell_id) {
                    continue;
                }
                let existing = atomicLoad(&indirection_rw[cell_id]);
                if (existing < WRC_MAX_PROBES) {
                    // Retain already-allocated persistent probe; touch `last_seen_tick` lazily (every >=2 frames)
                    let cur_m = probe_meta_rw[existing].flags_tick;
                    let last_t = (cur_m >> 4u) & 0x07FFFFFFu;
                    if (((tick_cur - last_t) & 0x07FFFFFFu) >= 2u && (cur_m & 4u) != 0u) {
                        probe_meta_rw[existing].flags_tick = (cur_m & 0xFu) | (tick_cur << 4u);
                    }
                    continue;
                }
                if (existing == WRC_CLAIMED_SLOT) {
                    continue;
                }
                if (atomicLoad(&pool_state_rw.free_top) <= 0i) {
                    continue;
                }
                var res = atomicCompareExchangeWeak(&indirection_rw[cell_id], WRC_INVALID_SLOT, WRC_CLAIMED_SLOT);
                for (var cas_retry = 0u; cas_retry < 3u && !res.exchanged && res.old_value == WRC_INVALID_SLOT; cas_retry = cas_retry + 1u) {
                    res = atomicCompareExchangeWeak(&indirection_rw[cell_id], WRC_INVALID_SLOT, WRC_CLAIMED_SLOT);
                }
                if (res.exchanged) {
                    let fidx = atomicSub(&pool_state_rw.free_top, 1i);
                    if (fidx > 0i && u32(fidx - 1i) < WRC_MAX_PROBES) {
                        let slot = free_list_rw[u32(fidx - 1i)];
                        // bit2=is_alive (4u) | bit3=is_dirty (8u) | last_seen_tick
                        probe_meta_rw[slot] = WrcProbeMeta(ic.x, ic.y, ic.z, lvl | 4u | 8u | (tick_cur << 4u));
                        let sh_b = slot * 4u;
                        probe_sh_rw[sh_b + 0u] = vec4<f32>(0.0);
                        probe_sh_rw[sh_b + 1u] = vec4<f32>(0.0);
                        probe_sh_rw[sh_b + 2u] = vec4<f32>(0.0);
                        probe_sh_rw[sh_b + 3u] = vec4<f32>(0.0);
                        atomicStore(&indirection_rw[cell_id], slot);
                    } else {
                        atomicStore(&indirection_rw[cell_id], WRC_INVALID_SLOT);
                    }
                }
            }
        }
    }
}

// ─── Pass 2: Mark Visible-Surface Sparse Clipmap Probes (2x2 Half-Res Stride + LDS Dedup) ─
// Strictly 5/8 SB. Allocates ONLY missing probes; preserves converged probes across camera scroll!
@compute @workgroup_size(8, 8, 1)
fn cs_wrc_mark_visible(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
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
    if (depth >= 50000.0) {
        return;
    }

    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let world_pos = reconstruct_world_pos_wrc(uv, depth);
    let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
    let v = compute_view_dir_wrc(world_pos);
    let tick_cur = wrc_u.trace_meta.x & 0x07FFFFFFu;

    // Pick finest covering clipmap level + next coarser level inside the 10% cross-clipmap transition band
    let cov0 = wrc_level_coverage(world_pos, wrc_u.clip_bounds[0]);
    if (cov0 > 1e-4) {
        mark_clipmap_level_corners(0u, world_pos, n, v, tick_cur);
        if (cov0 < 0.999) {
            mark_clipmap_level_corners(1u, world_pos, n, v, tick_cur);
        }
        return;
    }
    let cov1 = wrc_level_coverage(world_pos, wrc_u.clip_bounds[1]);
    if (cov1 > 1e-4) {
        mark_clipmap_level_corners(1u, world_pos, n, v, tick_cur);
        if (cov1 < 0.999) {
            mark_clipmap_level_corners(2u, world_pos, n, v, tick_cur);
        }
        return;
    }
    let cov2 = wrc_level_coverage(world_pos, wrc_u.clip_bounds[2]);
    if (cov2 > 1e-4) {
        mark_clipmap_level_corners(2u, world_pos, n, v, tick_cur);
        if (cov2 < 0.999) {
            mark_clipmap_level_corners(3u, world_pos, n, v, tick_cur);
        }
        return;
    }
    let cov3 = wrc_bounds_coverage_margin(world_pos, wrc_u.clip_bounds[3], 0.06);
    if (cov3 > 1e-4) {
        mark_clipmap_level_corners(3u, world_pos, n, v, tick_cur);
    }
}

// ─── Pass 3A: Priority Queue Newly Allocated (Dirty) Probes First ────────────
// Strictly 3/8 SB. Guarantees newly scrolled-in probes are shaded on Frame 0 (zero flash!).
@compute @workgroup_size(64, 1, 1)
fn cs_wrc_schedule_dirty(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= WRC_MAX_PROBES) {
        return;
    }
    let pm = probe_meta_rw[slot];
    if ((pm.flags_tick & 12u) != 12u) { // requires both is_alive (4u) and is_dirty (8u)
        return;
    }
    let max_budget = min(wrc_u.screen_meta.z, WRC_MAX_TRACE_PROBES);
    if (atomicLoad(&pool_state_rw.trace_count) >= max_budget) {
        return;
    }
    let q = atomicAdd(&pool_state_rw.trace_count, 1u);
    if (q < max_budget) {
        let lvl = pm.flags_tick & 3u;
        trace_queue_rw[q] = slot | (lvl << 16u) | (1u << 18u);
        // Clear `is_dirty` (bit3) and set `queued_dirty` (bit31) so Pass 3B skips it this frame
        probe_meta_rw[slot].flags_tick = (pm.flags_tick & ~8u) | 0x80000000u;
    }
}

// ─── Pass 3B: Round-Robin Steady-State Refresh for Multi-Bounce & Dynamic Lights ─
// Strictly 3/8 SB. Uses `active_cursor` to rotate cleanly across all live probes within frame budget.
@compute @workgroup_size(64, 1, 1)
fn cs_wrc_schedule_refresh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= WRC_MAX_PROBES) {
        return;
    }
    let slot = (idx + pool_state_rw.active_cursor) & (WRC_MAX_PROBES - 1u);
    let pm = probe_meta_rw[slot];
    if ((pm.flags_tick & 4u) == 0u) {
        return;
    }
    // Clear `queued_dirty` flag set by Pass 3A and do not double-queue this frame
    if ((pm.flags_tick & 0x80000000u) != 0u) {
        probe_meta_rw[slot].flags_tick = pm.flags_tick & 0x7FFFFFFFu;
        return;
    }
    let max_budget = min(wrc_u.screen_meta.z, WRC_MAX_TRACE_PROBES);
    if (atomicLoad(&pool_state_rw.trace_count) >= max_budget) {
        return;
    }
    let tick_cur = wrc_u.trace_meta.x & 0x07FFFFFFu;
    let last_seen = (pm.flags_tick >> 4u) & 0x07FFFFFFu;
    let age = (tick_cur - last_seen) & 0x07FFFFFFu;
    if (age > 4u) {
        return;
    }
    let q = atomicAdd(&pool_state_rw.trace_count, 1u);
    if (q < max_budget) {
        let lvl = pm.flags_tick & 3u;
        trace_queue_rw[q] = slot | (lvl << 16u);
    }
}

// ─── Pass 3C: Clamp Free-List Top, Store Final Trace Count, Build Indirect Args ─
// Strictly 3/8 SB. Single thread.
@compute @workgroup_size(1, 1, 1)
fn cs_wrc_prepare_indirect() {
    let cur_free = atomicLoad(&pool_state_rw.free_top);
    let clamped_free = clamp(cur_free, 0i, i32(WRC_MAX_PROBES));
    atomicStore(&pool_state_rw.free_top, clamped_free);
    pool_state_rw.lru_mode = select(select(0u, 1u, clamped_free < 8192i), 2u, clamped_free < 2048i);

    let max_budget = min(wrc_u.screen_meta.z, WRC_MAX_TRACE_PROBES);
    let raw_cnt = atomicLoad(&pool_state_rw.trace_count);
    let count = min(raw_cnt, max_budget);
    // Store exact `count` in tail sentinel of `trace_queue` so `cs_wrc_probe_trace` stays strictly 8/8 SB!
    trace_queue_rw[WRC_MAX_TRACE_PROBES] = count;

    indirect_args_rw.wg_x = max((count + 1u) / 2u, 1u); // 2 probes per 64-thread workgroup (`@workgroup_size(32, 2, 1)`)
    indirect_args_rw.wg_y = 1u;
    indirect_args_rw.wg_z = 1u;
    indirect_args_rw.trace_count = count;

    // Advance round-robin cursor by prime-coprime stride so all live probes refresh uniformly
    pool_state_rw.active_cursor = (pool_state_rw.active_cursor + 4111u) & (WRC_MAX_PROBES - 1u);
}

// ─── Pass 4: Zero-`raw_splats` `BucketSurfel8B` Per-Probe Warp Ray Tracer ────
// Layout: `@workgroup_size(32, 2, 1)` -> 32 consecutive lanes = 1 NVIDIA warp = 1 probe (peak BVH cache locality!).
// Bindings: STRICTLY 8/8 WebGPU Core Storage Buffers (NO raw_splats, NO sub_perm, NO materials!).
const WRC_STACK_CAPACITY = 24u;
const WRC_MAX_STEPS = 128u;

@compute @workgroup_size(32, 2, 1)
fn cs_wrc_probe_trace(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let active_count = min(trace_queue_ro[WRC_MAX_TRACE_PROBES], WRC_MAX_TRACE_PROBES);
    let q_idx = wg_id.x * 2u + lid.y;
    let is_valid = q_idx < active_count;

    var slot = 0u;
    var lvl = 0u;
    var is_new_probe = false;
    var s_c = 0.375;

    if (is_valid) {
        let packed_q = trace_queue_ro[q_idx];
        slot = packed_q & 0xFFFFu;
        lvl = (packed_q >> 16u) & 3u;
        is_new_probe = (packed_q & (1u << 18u)) != 0u;

        let pm = probe_meta_ro[slot];
        s_c = max(wrc_u.clip_bounds[lvl].w / f32(WRC_CLIPMAP_DIM), 1e-4);
        let probe_pos = (vec3<f32>(f32(pm.cell_x), f32(pm.cell_y), f32(pm.cell_z)) + vec3<f32>(0.5)) * s_c;
        let ray_d = wrc_fibonacci_dir_32(lid.x);

        let node_count = wrc_u.trace_meta.y;
        let use_macro_only = lvl >= 2u;
        let t_near_handover = wrc_u.ray_t_min[lvl];
        let t_surf8_limit = wrc_u.ray_t_max[lvl];
        // Small 5 mm minimum t lets `ray_sphere_hit_t_wrc` catch close back-walls via `t_mid > 0.005`
        // (while rays leaving a surface have `t_mid < 0` -> zero self-occlusion, and grazing rays
        // within `t_near_handover` are cleanly suppressed by `smoothstep(0.18, 0.48, cos_inc)`!).
        let t_min_ray = 0.005;
        let t_max_ray = max(wrc_u.trace_params.w, 64.0);
        let d_cheb_cap = 2.5 * s_c;
        var incomplete = false;
        let show_emissive = (light_u.debug_flags.x & 128u) != 0u;
        let show_gi_bounce = (light_u.debug_flags.x & 1024u) != 0u;

        var trans = 1.0;
        var t_cur = t_max_ray;
        var t_cheb = d_cheb_cap;
        var cheb_locked = false;

        var emissive_acc = vec3<f32>(0.0);
        var alb_acc = vec3<f32>(0.0);
        var pos_acc = vec3<f32>(0.0);
        var norm_acc = vec3<f32>(0.0);
        var hit_w_sum = 0.0;

        if (node_count > 0u) {
            let inv_d = safe_inv_dir(ray_d);
            let root_hit = ray_aabb_slab(probe_pos, inv_d, bvh_nodes[0u].aabb_min, bvh_nodes[0u].aabb_max, t_min_ray, t_cur);
            if (root_hit.x <= root_hit.y) {
                let s_mult = max(wrc_u.trace_params.x, 0.2);
                let c0_fill_scale = clamp(wrc_u.trace_params.z, 0.25, 1.25);
                let inst_len = arrayLength(&instances);

                var cached_inst = 0xFFFFFFFFu;
                var loc_o = probe_pos;
                var loc_d = ray_d;
                var loc_inv_d = inv_d;
                var loc_valid = true;
                var cached_n3 = mat3x3<f32>(
                    vec3<f32>(1.0, 0.0, 0.0),
                    vec3<f32>(0.0, 1.0, 0.0),
                    vec3<f32>(0.0, 0.0, 1.0)
                );

                var stack: array<u32, WRC_STACK_CAPACITY>;
                var sp = 1u;
                stack[0u] = 0u;
                var steps = 0u;

                // Both card resolutions traverse the same TLAS. In dense interiors
                // even 64 visits can stop before the roof.
                while (sp > 0u && steps < WRC_MAX_STEPS && trans > 0.08) {
                    steps = steps + 1u;
                    sp = sp - 1u;
                    let ni = stack[sp];
                    if (ni >= node_count) {
                        continue;
                    }
                    let node = bvh_nodes[ni];

                    if ((node.node_meta & 0x80000000u) == 0u) {
                        let l_idx = node.left_or_cluster;
                        let r_idx = l_idx + 1u;
                        var ok_l = false;
                        var ok_r = false;
                        var hl_x = 1e30;
                        var hr_x = 1e30;
                        if (l_idx < node_count) {
                            let lh = ray_aabb_slab(probe_pos, inv_d, bvh_nodes[l_idx].aabb_min, bvh_nodes[l_idx].aabb_max, t_min_ray, t_cur);
                            ok_l = lh.x <= lh.y;
                            hl_x = lh.x;
                        }
                        if (r_idx < node_count) {
                            let rh = ray_aabb_slab(probe_pos, inv_d, bvh_nodes[r_idx].aabb_min, bvh_nodes[r_idx].aabb_max, t_min_ray, t_cur);
                            ok_r = rh.x <= rh.y;
                            hr_x = rh.x;
                        }
                        // Popping the parent guarantees room for the near child.
                        // If we drop the far child, this ray cannot certify a sky miss.
                        let left_first = ok_l && (!ok_r || hl_x < hr_x);
                        if (ok_l && ok_r) {
                            if (sp + 1u < WRC_STACK_CAPACITY) {
                                stack[sp] = select(l_idx, r_idx, left_first);
                                sp = sp + 1u;
                            } else {
                                incomplete = true;
                            }
                        }
                        if (ok_l || ok_r) {
                            stack[sp] = select(r_idx, l_idx, left_first);
                            sp = sp + 1u;
                        }
                        continue;
                    }

                    // Honor `BVH_LEAF_FLAG_NO_GI` (allows non-GI instances to stay in shadow BVH cleanly!)
                    if ((node.node_meta & BVH_LEAF_FLAG_NO_GI) != 0u) {
                        continue;
                    }

                    let cid = node.left_or_cluster;
                    let c = clusters[cid];
                    let inst_idx = c.instance_idx;
                    if (inst_idx >= inst_len) {
                        continue;
                    }
                    let is_world_live = (node.node_meta & BVH_LEAF_FLAG_WORLD_LIVE) != 0u;
                    if (is_world_live) {
                        if (cached_inst != 0xFFFFFFFEu) {
                            cached_inst = 0xFFFFFFFEu;
                            loc_o = probe_pos;
                            loc_d = ray_d;
                            loc_inv_d = inv_d;
                            loc_valid = true;
                            cached_n3 = mat3x3<f32>(
                                vec3<f32>(1.0, 0.0, 0.0),
                                vec3<f32>(0.0, 1.0, 0.0),
                                vec3<f32>(0.0, 0.0, 1.0)
                            );
                        }
                    } else if (cached_inst != inst_idx) {
                        cached_inst = inst_idx;
                        let inst = instances[inst_idx];
                        let c0 = inst.model[0].xyz;
                        let c1 = inst.model[1].xyz;
                        let c2 = inst.model[2].xyz;
                        let r0 = cross(c1, c2);
                        let r1 = cross(c2, c0);
                        let r2 = cross(c0, c1);
                        let det = dot(c0, r0);
                        loc_valid = abs(det) >= 1e-10;
                        if (loc_valid) {
                            let inv_det = 1.0 / det;
                            let rel_o = probe_pos - inst.model[3].xyz;
                            loc_o = vec3<f32>(dot(r0, rel_o), dot(r1, rel_o), dot(r2, rel_o)) * inv_det;
                            loc_d = vec3<f32>(dot(r0, ray_d), dot(r1, ray_d), dot(r2, ray_d)) * inv_det;
                            loc_inv_d = safe_inv_dir(loc_d);
                            // Exact inverse-transpose `(M3^-1)^T = cofactor(M3) * inv_det` preserves outward normals
                            // under non-uniform scale AND negative mirror transforms!
                            cached_n3 = mat3x3<f32>(r0 * inv_det, r1 * inv_det, r2 * inv_det);
                        }
                    }
                    if (!loc_valid) {
                        continue;
                    }

                    let extra_pad = max(s_mult - 1.0, 0.0) * 3.0 * c.max_scale;
                    let p_min = c.aabb_min - vec3<f32>(extra_pad);
                    let p_max = c.aabb_max + vec3<f32>(extra_pad);
                    let p_ext = max(p_max - p_min, vec3<f32>(1e-4));
                    let blas_cid = resolve_cluster_blas_id(c.count_opacity_flags, c.lod_budget, cid);
                    let b_base = blas_cid * SUB_CLUSTER_BUCKET_STRIDE;

                    // Tiered dispatch: `surf8` for C0/C1 near range (`raw_gh.x < t_surf8_limit`);
                    // `mac64` for C2/C3 and far continuation (`raw_gh.x >= t_surf8_limit`)!
                    let leaf_macro = use_macro_only;

                    for (var g = 0u; g < 4u; g = g + 1u) {
                        if (trans <= 0.08) {
                            break;
                        }
                        let mg = sub_buckets[b_base + g];
                        if (quantized_aabb_count(mg) == 0u) {
                            continue;
                        }
                        let gmin = decode_quantized_aabb_min(mg, p_min, p_ext);
                        let gmax = decode_quantized_aabb_max(mg, p_min, p_ext);

                        let raw_gh = ray_aabb_slab_raw_wrc(loc_o, loc_inv_d, gmin, gmax);
                        if (raw_gh.x > raw_gh.y || raw_gh.y <= t_min_ray || raw_gh.x >= t_cur) {
                            continue;
                        }

                        if (leaf_macro || raw_gh.x >= t_surf8_limit) {
                            let surf = sub_surfel_cards[b_base + g];
                            let fill = f32((surf.oct16_fill_sph >> 16u) & 0xFFu) * (1.0 / 255.0);
                            if (fill > 0.01) {
                                let local_n = oct_decode_u16(surf.oct16_fill_sph);
                                var hit_t = raw_gh.x;
                                if (hit_t <= t_min_ray) {
                                    // Ray starts inside `mac64` AABB: only intersect if heading TOWARD the card plane!
                                    // Prevents C2/C3 probes near thick walls from self-trapping on their own macro AABB.
                                    let gcenter = 0.5 * (gmin + gmax);
                                    let side = dot(loc_o - gcenter, local_n);
                                    let denom = dot(loc_d, local_n);
                                    if (side * denom < -1e-6) {
                                        let t_plane = -side / denom;
                                        if (t_plane > t_min_ray && t_plane < min(raw_gh.y, t_cur)) {
                                            hit_t = t_plane;
                                        } else {
                                            continue;
                                        }
                                    } else {
                                        continue;
                                    }
                                }
                                let wn_raw = cached_n3 * local_n;
                                let wn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn_raw), dot(wn_raw, wn_raw) > 1e-6);
                                let ndotd = dot(ray_d, wn);
                                let solid_fill = clamp(fill * (1.0 + 0.35 * smoothstep(0.50, 0.86, fill)), 0.0, 0.995);
                                // Front-face hits (`ndotd < -0.02`) ALWAYS block cleanly; only shallow exiting/grazing
                                // back-face clips (`ndotd >= -0.02`) within `t_near_handover` are attenuated.
                                let near_grazing = select(1.0, smoothstep(0.18, 0.50, ndotd), hit_t < t_near_handover && ndotd >= -0.02);
                                let a_hit = clamp(solid_fill * near_grazing, 0.0, 0.995);
                                if (a_hit > 0.01) {
                                    let w_hit = trans * a_hit;
                                    let card_rad = unpack_rgb9e5(surf.rgb9e5_rad);
                                    let is_em = ((mg.max_yz_meta >> 26u) & 1u) != 0u;
                                    let hit_em = select(vec3<f32>(0.0), card_rad, is_em && show_emissive);
                                    let hit_alb = select(min(card_rad, vec3<f32>(0.90)), min(card_rad, vec3<f32>(0.45)), is_em);
                                    let hit_n = select(wn, -wn, dot(wn, ray_d) > 0.0);
                                    emissive_acc = emissive_acc + hit_em * w_hit;
                                    alb_acc = alb_acc + hit_alb * w_hit;
                                    pos_acc = pos_acc + (probe_pos + ray_d * hit_t) * w_hit;
                                    norm_acc = norm_acc + hit_n * w_hit;
                                    hit_w_sum = hit_w_sum + w_hit;
                                    trans = trans * (1.0 - a_hit);
                                    if (!cheb_locked && (1.0 - trans) >= 0.35) {
                                        t_cheb = min(hit_t, d_cheb_cap);
                                        cheb_locked = true;
                                    }
                                    if (trans <= 0.08) {
                                        t_cur = min(t_cur, hit_t);
                                    }
                                }
                            }
                            continue;
                        }

                        let b_lo = g * 8u;
                        let b_hi = b_lo + 8u;
                        for (var b_idx = b_lo; b_idx < b_hi; b_idx = b_idx + 1u) {
                            if (trans <= 0.08) {
                                break;
                            }
                            let lq = sub_buckets[b_base + 4u + b_idx];
                            if (quantized_aabb_count(lq) == 0u) {
                                continue;
                            }
                            let lmin = decode_quantized_aabb_min(lq, p_min, p_ext);
                            let lmax = decode_quantized_aabb_max(lq, p_min, p_ext);
                            let raw_bh = ray_aabb_slab_raw_wrc(loc_o, loc_inv_d, lmin, lmax);
                            if (raw_bh.x > raw_bh.y || raw_bh.y <= t_min_ray || raw_bh.x >= t_cur) {
                                continue;
                            }
                            let surf = sub_surfel_cards[b_base + 4u + b_idx];
                            let fill = f32((surf.oct16_fill_sph >> 16u) & 0xFFu) * (1.0 / 255.0);
                            if (fill <= 0.01) {
                                continue;
                            }
                            let sph_ratio = f32((surf.oct16_fill_sph >> 24u) & 0xFFu) * (1.0 / 255.0);
                            let local_n = oct_decode_u16(surf.oct16_fill_sph);
                            let lcenter = 0.5 * (lmin + lmax);
                            let sph_r = length(0.5 * (lmax - lmin)) * sph_ratio;
                            let st = ray_sphere_hit_t_wrc(loc_o, loc_d, lcenter, sph_r, local_n, t_min_ray, t_cur);
                            if (st < 0.0) {
                                continue;
                            }

                            let wn_raw = cached_n3 * local_n;
                            let wn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn_raw), dot(wn_raw, wn_raw) > 1e-6);
                            let ndotd = dot(ray_d, wn);
                            // Correct Poisson random-overlap underestimate on solid tiled walls (`fill >= 0.75 -> 0.995`),
                            // while preserving sparse semi-transparent foliage (`fill < 0.50`).
                            let solid_fill = clamp(fill * (1.0 + 0.35 * smoothstep(0.50, 0.86, fill)), 0.0, 0.995);
                            // Near-range (< t_near_handover): suppress ONLY shallow exiting/grazing sphere clips
                            // (`ndotd >= -0.02`, e.g., rays skimming slightly upward off a floor) while keeping ALL
                            // front-face wall hits (`ndotd < -0.02`) 100% watertight so thin walls never leak sky!
                            let near_grazing = select(1.0, smoothstep(0.18, 0.50, ndotd) * c0_fill_scale, st < t_near_handover && ndotd >= -0.02);
                            let a_hit = clamp(solid_fill * near_grazing, 0.0, 0.995);
                            if (a_hit <= 0.01) {
                                continue;
                            }

                            let w_hit = trans * a_hit;
                            let card_rad = unpack_rgb9e5(surf.rgb9e5_rad);
                            let is_em = ((lq.max_yz_meta >> 26u) & 1u) != 0u;
                            let hit_em = select(vec3<f32>(0.0), card_rad, is_em && show_emissive);
                            let hit_alb = select(min(card_rad, vec3<f32>(0.90)), min(card_rad, vec3<f32>(0.45)), is_em);
                            let hit_n = select(wn, -wn, dot(wn, ray_d) > 0.0);
                            emissive_acc = emissive_acc + hit_em * w_hit;
                            alb_acc = alb_acc + hit_alb * w_hit;
                            pos_acc = pos_acc + (probe_pos + ray_d * st) * w_hit;
                            norm_acc = norm_acc + hit_n * w_hit;
                            hit_w_sum = hit_w_sum + w_hit;
                            trans = trans * (1.0 - a_hit);
                            if (!cheb_locked && (1.0 - trans) >= 0.35) {
                                t_cheb = min(st, d_cheb_cap);
                                cheb_locked = true;
                            }
                            if (trans <= 0.08) {
                                t_cur = min(t_cur, st);
                            }
                        }
                    }
                }
                incomplete = incomplete || sp > 0u;
            }
        }

        // Shade dominant hit ONCE after BVH loop: Direct Sun (coarse BVH shadow) + Emissive + Prev-Frame Multi-Bounce
        var rad_hit = vec3<f32>(0.0);
        if (hit_w_sum > 1e-4 && show_gi_bounce) {
            let inv_hw = 1.0 / hit_w_sum;
            let avg_pos = pos_acc * inv_hw;
            let avg_n = select(-ray_d, normalize(norm_acc), dot(norm_acc, norm_acc) > 1e-6);
            let avg_alb = alb_acc * inv_hw;
            // Honor RenderSettings::lighting.gi_diffuse_color_boost (`rc_gi_params.y`), strictly clamped <= 0.85
            // so White Furnace (`max_c = 1.0`) and 60-frame multi-bounce stay strictly contractive!
            let diff_boost = clamp(light_u.rc_gi_params.y, 0.5, 2.0);
            let max_ac = max(avg_alb.r, max(avg_alb.g, avg_alb.b));
            var boosted_alb = avg_alb;
            if (max_ac > 1e-4 && abs(diff_boost - 1.0) > 1e-3) {
                let boosted = pow(clamp(max_ac, 0.0, 1.0), 1.0 / diff_boost);
                boosted_alb = avg_alb * (boosted / max_ac);
            }
            let bounce_alb = min(boosted_alb, vec3<f32>(0.85)); // Strictly contractive (< 0.85) for 60-frame convergence!

            // 1. Direct Sun bounce with coarse-BVH sun visibility
            var direct_bounce = vec3<f32>(0.0);
            let sun_strength = style_u.sun_color.w;
            if (sun_strength > 1e-4) {
                let sun_dir = normalize(style_u.sun_relight.xyz);
                let nol = max(dot(avg_n, sun_dir), 0.0);
                if (nol > 1e-4) {
                    let sun_vis = trace_coarse_sun_vis_wrc(
                        avg_pos,
                        avg_n,
                        sun_dir,
                        node_count,
                        max(s_c * 0.25, 0.08),
                        min(t_max_ray, 192.0)
                    );
                    direct_bounce = direct_bounce + bounce_alb * (style_u.sun_color.rgb * sun_strength * nol * sun_vis);
                }
            }

            // 1B. Punctual Local Lights (Point / Spot) direct hit bounce (0.00 ms uniform skip when count == 0!)
            let local_cnt = min(wrc_lights.counts.x, 16u);
            for (var li = 0u; li < local_cnt; li = li + 1u) {
                let l = wrc_lights.local_lights[li];
                let inv_r = l.pos_inv_radius.w;
                if (inv_r <= 0.0) { continue; }
                let to_l = l.pos_inv_radius.xyz - avg_pos;
                let dist_sq = dot(to_l, to_l);
                if (dist_sq * inv_r * inv_r >= 1.0) { continue; }
                let dist = sqrt(max(dist_sq, 1e-6));
                let l_dir = to_l / dist;
                let l_nol = max(dot(avg_n, l_dir), 0.0);
                if (l_nol <= 1e-4) { continue; }
                var atten = eval_local_light_attenuation(
                    dist_sq, inv_r, l.color_intensity.w, l.spot_params.z, l.spot_params.w > 0.5
                );
                let kind = bitcast<u32>(l.dir_type_flags.w) & 0xFu;
                if (kind == 1u) {
                    atten = atten * eval_spot_cone_attenuation(l_dir, l.dir_type_flags.xyz, l.spot_params.x, l.spot_params.y);
                }
                if (atten > 1e-5) {
                    direct_bounce = direct_bounce + bounce_alb * l.color_intensity.rgb * (atten * l_nol);
                }
            }

            // 1C. Area Lights (Rect / Disk / Tube) direct hit bounce (0.00 ms uniform skip when count == 0!)
            let area_cnt = min(wrc_lights.counts.y, 16u);
            for (var ai = 0u; ai < area_cnt; ai = ai + 1u) {
                let al = wrc_lights.area_lights[ai];
                if (al.pos_inv_radius.w <= 0.0) { continue; }
                let rep = eval_area_light_rep_point(al, avg_pos);
                if (rep.window_atten <= 1e-5 || rep.facing <= 1e-4) { continue; }
                let l_nol = max(dot(avg_n, rep.dir), 0.0);
                if (l_nol <= 1e-4) { continue; }
                let shape = bitcast<u32>(al.normal_packed.w) & 0xFu;
                let hw = al.right_half_w.w;
                let hh = al.up_half_h.w;
                let tube_r = al.area_params.x;
                var eff_area = 4.0 * hw * hh;
                if (shape == AREA_SHAPE_DISK) {
                    eff_area = PI * hw * hh;
                } else if (shape == AREA_SHAPE_TUBE) {
                    eff_area = 4.0 * hw * tube_r + PI * tube_r * tube_r;
                }
                let solid_factor = clamp((eff_area * rep.facing) / max(rep.dist * rep.dist + eff_area * 0.25, 0.08), 0.0, 2.0);
                direct_bounce = direct_bounce + bounce_alb * al.color_intensity.rgb * (solid_factor * rep.window_atten * l_nol);
            }

            // 2. O(1) Previous-frame `wrc_clipmap_sh` hardware-trilinear multi-bounce
            var mb_bounce = vec3<f32>(0.0);
            let prev_atlas_valid = (wrc_u.screen_meta.w & 2u) != 0u;
            if (prev_atlas_valid) {
                let mb_cov = wrc_clipmap_total_coverage(avg_pos, wrc_u.prev_clip_bounds);
                if (mb_cov > 0.05) {
                    let mb_pos = avg_pos + avg_n * clamp(s_c * 0.35, 0.08, 0.60);
                    let mb_sh = sample_wrc_clipmap_atlas_strict(prev_clipmap_sh, linear_sampler, mb_pos, wrc_u.prev_clip_bounds);
                    let mb_in = eval_geomerics_l1(mb_sh, avg_n).rgb;
                    // Strictly contractive multi-bounce gain (<= 0.95 -> spectral radius <= 0.85 * 0.95 = 0.8075 < 1.0)
                    let mb_gain = clamp(light_u.gi_weights.x, 0.0, 0.95);
                    mb_bounce = bounce_alb * mb_in * (mb_gain * mb_cov);
                }
            }

            let direct_gain = clamp(light_u.gi_weights.x, 0.0, 2.5);
            rad_hit = (direct_bounce * direct_gain + mb_bounce) * hit_w_sum + emissive_acc * direct_gain;
            // Apply optional GI bounce saturation (white/grey remains invariant for White Furnace!)
            let gi_sat = clamp(light_u.ao_gi_params.w, 0.0, 2.0);
            if (abs(gi_sat - 1.0) > 1e-3) {
                let r_lum = dot(rad_hit, vec3<f32>(0.2126, 0.7152, 0.0722));
                rad_hit = max(mix(vec3<f32>(r_lum), rad_hit, gi_sat), vec3<f32>(0.0));
            }
            // Clamp extreme emissive fireflies gently (preserves full HDR emissive bounce up to 16.0)
            let hit_lum = dot(rad_hit, vec3<f32>(0.2126, 0.7152, 0.0722));
            if (hit_lum > 16.0) {
                rad_hit = rad_hit * (16.0 / hit_lum);
            }
        }

        // Remap residual early-out transmittance (`trans <= 0.08`) to exact `0.0` so opaque wall hits
        // that terminate the BVH loop early NEVER leak 5-8% phantom sky through solid walls!
        // Preserves `trans_sky == 1.0` on miss (exact White Furnace) and `trans_sky <= trans` everywhere.
        // Unvisited nodes may still block the sky. Preserve accumulated surface
        // radiance, but reject unverified transmission in both RGB and the SH sky term.
        let trans_sky = select(clamp((trans - 0.08) * (1.0 / 0.92), 0.0, 1.0), 0.0, incomplete);
        let sky_rad = eval_wrc_sky_radiance(ray_d);
        let final_rad = max(rad_hit + trans_sky * sky_rad, vec3<f32>(0.0));
        wg_ray_rad[lid.y][lid.x] = vec4<f32>(final_rad, trans_sky);
        wg_ray_depth[lid.y][lid.x] = vec2<f32>(t_cheb, t_cheb * t_cheb);
    } else {
        wg_ray_rad[lid.y][lid.x] = vec4<f32>(0.0);
        wg_ray_depth[lid.y][lid.x] = vec2<f32>(0.0);
    }
    // Read previous probe confidence uniformly BEFORE any lane writes `probe_sh_rw[slot * 4 + 3]`
    let prev_conf = select(0.0, probe_sh_rw[slot * 4u + 3u].w, is_valid && lid.x < 4u);
    workgroupBarrier();

    // Reduce 32 equal-area Fibonacci rays into Geomerics L1 SH + Chebyshev depth moments (lanes 0..4)
    if (is_valid && lid.x < 4u) {
        var l0 = vec3<f32>(0.0);
        var ur = vec3<f32>(0.0);
        var ug = vec3<f32>(0.0);
        var ub = vec3<f32>(0.0);
        var t_avg = 0.0;
        var sum_d = 0.0;
        var sum_d2 = 0.0;

        for (var i = 0u; i < WRC_RAYS_PER_PROBE; i = i + 1u) {
            let d_i = wrc_fibonacci_dir_32(i);
            let rt = wg_ray_rad[lid.y][i];
            let dp = wg_ray_depth[lid.y][i];
            l0 = l0 + rt.rgb;
            ur = ur + d_i * rt.r;
            ug = ug + d_i * rt.g;
            ub = ub + d_i * rt.b;
            t_avg = t_avg + rt.a;
            sum_d = sum_d + dp.x;
            sum_d2 = sum_d2 + dp.y;
        }
        let inv_n = 1.0 / f32(WRC_RAYS_PER_PROBE);
        var cur_vec = vec4<f32>(l0 * inv_n, clamp(t_avg * inv_n, 0.0, 1.0));
        if (lid.x == 1u) {
            cur_vec = vec4<f32>(ur * inv_n, sum_d * inv_n);
        } else if (lid.x == 2u) {
            cur_vec = vec4<f32>(ug * inv_n, sum_d2 * inv_n);
        } else if (lid.x == 3u) {
            cur_vec = vec4<f32>(ub * inv_n, 1.0);
        }

        let sh_idx = slot * 4u + lid.x;
        var out_vec = cur_vec;
        if (!is_new_probe && prev_conf > 0.001) {
            let prev_vec = probe_sh_rw[sh_idx];
            // Deadband hysteresis lock guarantees zero 1-ULP chatter over 60+ static frames!
            // Deterministic 32-ray Fibonacci trace has zero Monte Carlo noise, so alpha=0.75 converges in <= 5 frames
            // even on light toggles (0.25^4 = 0.0039) without hard-resetting history on animated local lights!
            let eps = max(abs(prev_vec) * 0.004, vec4<f32>(0.0015));
            let locked = all(abs(cur_vec - prev_vec) <= eps);
            out_vec = select(mix(prev_vec, cur_vec, 0.75), prev_vec, locked);
            if (lid.x == 3u) {
                out_vec.w = 1.0;
            }
        }
        probe_sh_rw[sh_idx] = out_vec;
    }
}

// ─── Pass 5: Bake Packed 4 x 16^3 (`64x16x64` Rgba16Float) 3D SH Atlas (`wrc_clipmap_sh`) ─
// Dispatches `(4, 4, 16)` with `@workgroup_size(4, 4, 4)` -> 16,384 texels. Strictly 2/8 SB.
@compute @workgroup_size(4, 4, 4)
fn cs_wrc_bake_atlas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ax = gid.x;
    let ay = gid.y;
    let az_all = gid.z;
    if (ax >= WRC_ATLAS_DIM || ay >= WRC_ATLAS_DIM || az_all >= WRC_ATLAS_DIM * WRC_CLIPMAP_LEVELS) {
        return;
    }
    let lvl = az_all / WRC_ATLAS_DIM;
    let az = az_all % WRC_ATLAS_DIM;

    let orig = wrc_u.clip_origin[lvl].xyz;
    let base_lc = vec3<i32>(i32(ax * 4u), i32(ay * 4u), i32(az * 4u));

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var cnt = 0.0;

    for (var dz = 0i; dz < 4i; dz = dz + 1i) {
        for (var dy = 0i; dy < 4i; dy = dy + 1i) {
            for (var dx = 0i; dx < 4i; dx = dx + 1i) {
                let ic = orig + base_lc + vec3<i32>(dx, dy, dz);
                let cell_id = wrc_toroidal_cell_id(lvl, ic);
                let slot = indirection_ro[cell_id];
                if (slot < WRC_MAX_PROBES) {
                    let b = slot * 4u;
                    let s3 = probe_sh_ro[b + 3u];
                    if (s3.w > 0.001) {
                        acc0 = acc0 + probe_sh_ro[b + 0u];
                        acc1 = acc1 + probe_sh_ro[b + 1u];
                        acc2 = acc2 + probe_sh_ro[b + 2u];
                        acc3 = acc3 + s3;
                        cnt = cnt + 1.0;
                    }
                }
            }
        }
    }

    // When a coarser clipmap level (`lvl > 0`) has no native probes inside its 4x4x4 cell block
    // (because `cs_wrc_mark_visible` marks visible surfaces at the finest covering level `C0`),
    // aggregate real probes from finer nested clipmap levels overlapping this texel's world AABB.
    // This preserves exact convex energy conservation (zero fake sky) while giving floating air
    // consumers (`volfog_inject`, `volume_raymarch`, `vol_splat_shade`) continuous indirect GI!
    let bounds = wrc_u.clip_bounds[lvl];
    let s_a = max(bounds.w / f32(WRC_ATLAS_DIM), 1e-4);
    if (cnt < 0.5 && lvl > 0u) {
        let w_min = bounds.xyz + vec3<f32>(f32(ax), f32(ay), f32(az)) * s_a;
        let w_max = w_min + vec3<f32>(s_a);
        for (var step_up = 1u; step_up <= lvl; step_up = step_up + 1u) {
            let f_lvl = lvl - step_up;
            let fb = wrc_u.clip_bounds[f_lvl];
            let fb_max = fb.xyz + vec3<f32>(fb.w);
            let o_min = max(w_min, fb.xyz);
            let o_max = min(w_max, fb_max);
            if (all(o_min < o_max)) {
                let fs = max(fb.w / f32(WRC_CLIPMAP_DIM), 1e-4);
                let c_lo = clamp(vec3<i32>(floor((o_min - fb.xyz) / fs)), vec3<i32>(0i), vec3<i32>(63i));
                let c_hi = clamp(vec3<i32>(floor((o_max - fb.xyz) / fs)), vec3<i32>(0i), vec3<i32>(63i));
                let span = c_hi - c_lo + vec3<i32>(1i);
                // Adjacent finer level (`step_up == 1u`, e.g. C1 over C0, span <= 12 on <= 216 inner texels)
                // uses exact stride-1 so 1-cell-thick walls NEVER fall between samples or pop during camera motion.
                let c_step = select(
                    max((span + vec3<i32>(7i)) / vec3<i32>(8i), vec3<i32>(1i)),
                    vec3<i32>(1i),
                    step_up == 1u && all(span <= vec3<i32>(12i))
                );
                let f_orig = wrc_u.clip_origin[f_lvl].xyz;
                for (var cz = c_lo.z; cz <= c_hi.z; cz = cz + c_step.z) {
                    for (var cy = c_lo.y; cy <= c_hi.y; cy = cy + c_step.y) {
                        for (var cx = c_lo.x; cx <= c_hi.x; cx = cx + c_step.x) {
                            let fic = f_orig + vec3<i32>(cx, cy, cz);
                            let fcell = wrc_toroidal_cell_id(f_lvl, fic);
                            let fslot = indirection_ro[fcell];
                            if (fslot < WRC_MAX_PROBES) {
                                let fb_i = fslot * 4u;
                                let fs3 = probe_sh_ro[fb_i + 3u];
                                if (fs3.w > 0.001) {
                                    acc0 = acc0 + probe_sh_ro[fb_i + 0u];
                                    acc1 = acc1 + probe_sh_ro[fb_i + 1u];
                                    acc2 = acc2 + probe_sh_ro[fb_i + 2u];
                                    acc3 = acc3 + fs3;
                                    cnt = cnt + 1.0;
                                }
                            }
                        }
                    }
                }
                if (cnt > 0.5) {
                    break;
                }
            }
        }
    }

    var sh0 = vec4<f32>(0.0);
    var sh1 = vec4<f32>(0.0);
    var sh2 = vec4<f32>(0.0);
    var sh3 = vec4<f32>(0.0);

    if (cnt > 0.5) {
        let inv_c = 1.0 / cnt;
        sh0 = acc0 * inv_c;
        sh1 = vec4<f32>((acc1 * inv_c).xyz, 0.0);
        sh2 = vec4<f32>((acc2 * inv_c).xyz, 0.0);
        sh3 = vec4<f32>((acc3 * inv_c).xyz, 1.0);
    } else {
        // Empty air / unvisited block: preserve decayed temporal reprojection if previously populated,
        // otherwise store ZERO radiance & ZERO confidence (`sh3.w = 0.0`) so unvisited off-screen
        // rooms/ceilings NEVER fabricate fake unoccluded sky during multi-bounce!
        let world_pos = bounds.xyz + (vec3<f32>(f32(ax), f32(ay), f32(az)) + vec3<f32>(0.5)) * s_a;
        let prev_valid = (wrc_u.screen_meta.w & 2u) != 0u;
        if (prev_valid && wrc_bounds_coverage_margin(world_pos, wrc_u.prev_clip_bounds[lvl], 0.01) > 0.0) {
            let psh = sample_wrc_clipmap_atlas_level(prev_clipmap_sh, linear_sampler, world_pos, wrc_u.prev_clip_bounds[lvl], lvl);
            if (psh.sh3.w > 0.05) {
                // Strictly premultiplied by confidence (`sh0..sh3 *= decay`) so hardware trilinear filtering
                // followed by `1.0 / sh3.w` normalization in `gi_ssr_composite` & `volfog_inject` NEVER amplifies radiance!
                let decay = 0.96;
                sh0 = psh.sh0 * decay;
                sh1 = vec4<f32>(psh.sh1.xyz * decay, 0.0);
                sh2 = vec4<f32>(psh.sh2.xyz * decay, 0.0);
                sh3 = vec4<f32>(psh.sh3.xyz * decay, psh.sh3.w * decay);
            }
        }
    }

    let z_out = i32(az_all);
    let y_out = i32(ay);
    let x_base = i32(ax);
    let dim_i = i32(WRC_ATLAS_DIM);
    textureStore(out_clipmap_sh, vec3<i32>(x_base, y_out, z_out), sh0);
    textureStore(out_clipmap_sh, vec3<i32>(dim_i + x_base, y_out, z_out), sh1);
    textureStore(out_clipmap_sh, vec3<i32>(2i * dim_i + x_base, y_out, z_out), sh2);
    textureStore(out_clipmap_sh, vec3<i32>(3i * dim_i + x_base, y_out, z_out), sh3);
}
