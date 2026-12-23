// Prepended with `common/pbr_brdf.wgsl` + `common/light_eval.wgsl` + `common/ltc_area.wgsl`
// + `common/ray_gaussian.wgsl` + `common/octahedral.wgsl` + `common/world_rc.wgsl` + `common/surface_cache.wgsl`.
//
// Phase 4: Compact Toroidal Dual-Level Near-Field Surface Cache (SC0 12m + SC1 24m, 32^3 x 16 oct4x4 bins).
// Strictly WebGPU Core `Limits::default()` compliant across all 7 entry points:
//   - `cs_sc_evict`:            5/8 SB, 0/16 Tex, 0/4 Storage Tex, 0 B LDS
//   - `cs_sc_alloc_visible`:    6/8 SB, 3/16 Tex, 0/4 Storage Tex, 256 B LDS
//   - `cs_sc_schedule_dirty`:   3/8 SB, 0/16 Tex, 0/4 Storage Tex, 0 B LDS
//   - `cs_sc_schedule_refresh`: 4/8 SB, 0/16 Tex, 0/4 Storage Tex, 0 B LDS
//   - `cs_sc_prepare_indirect`: 3/8 SB, 0/16 Tex, 0/4 Storage Tex, 0 B LDS
//   - `cs_sc_patch_trace`:      8/8 SB, 1/16 Tex, 0/4 Storage Tex, 2,656 B LDS (`@builtin(num_workgroups)` uniform!)
//   - `cs_sc_alloc_bounce`:     6/8 SB, 0/16 Tex, 0/4 Storage Tex, 0 B LDS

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

struct ScPoolState {
    free_top: atomic<i32>,
    trace_count: atomic<u32>,
    active_cursor: u32,
    lru_mode: u32,
};

struct ScPatchGeomRw {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    flags_tick: atomic<u32>,
    nx: f32,
    ny: f32,
    nz: f32,
    packed_cell: u32,
};

struct GpuLight {
    pos_inv_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_type_flags: vec4<f32>,
    spot_params: vec4<f32>,
};

struct WrcDirectLightsUniform {
    counts: vec4<u32>,
    local_lights: array<GpuLight, 16>,
    area_lights: array<GpuAreaLight, 16>,
};

struct ScIndirectArgs {
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    trace_count: u32,
};

// Strictly unique @binding across all entry points; every pass <= 8/8 WebGPU Core Storage Buffers!
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style_u: StyleUniform;
@group(0) @binding(2) var<uniform> light_u: LightingUniform;
@group(0) @binding(3) var<uniform> sc_u: SurfaceCacheUniform;
@group(0) @binding(4) var<uniform> wrc_u: WorldRcUniform;
@group(0) @binding(5) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(6) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(7) var prev_clipmap_sh: texture_3d<f32>;
@group(0) @binding(8) var linear_sampler: sampler;
@group(0) @binding(9) var<storage, read_write> sc_indir_rw: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> sc_geom_rw: array<ScPatchGeomRw>;
@group(0) @binding(11) var<storage, read_write> sc_irrad_rw: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> sc_free_rw: array<u32>;
@group(0) @binding(13) var<storage, read_write> sc_state_rw: ScPoolState;
@group(0) @binding(14) var<storage, read_write> sc_queue_rw: array<u32>;
@group(0) @binding(15) var<storage, read_write> sc_indirect_rw: ScIndirectArgs;
@group(0) @binding(16) var<storage, read> bvh_nodes: array<ShadowBvhNodeGpu>;
@group(0) @binding(17) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(18) var<storage, read> sub_buckets: array<QuantizedAabb8B>;
@group(0) @binding(19) var<storage, read> sub_surfel_cards: array<BucketSurfel8B>;
@group(0) @binding(20) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(21) var<storage, read> sc_queue_ro: array<u32>;
@group(0) @binding(22) var<storage, read> sc_geom_ro: array<ScPatchGeom>;
@group(0) @binding(23) var<storage, read> sc_irrad_ro: array<vec4<f32>>;
@group(0) @binding(24) var<uniform> wrc_lights: WrcDirectLightsUniform;
@group(0) @binding(25) var<uniform> wrc_emissive: WrcEmissiveClustersUniform;
@group(0) @binding(26) var<uniform> gi_inval: GiInvalidationUniform;
@group(0) @binding(27) var gbuf_instance: texture_2d<u32>;

// Workgroup LDS (strictly <= 16 KB WebGPU Core limit: max 4,704 B used!)
var<workgroup> wg_sc_seen: array<atomic<u32>, 64>;
var<workgroup> wg_sc_rad: array<array<vec4<f32>, 16>, 4>;
var<workgroup> wg_sc_depth: array<array<vec2<f32>, 16>, 4>;
var<workgroup> wg_sc_diag: array<array<u32, 16>, 4>;
var<workgroup> wg_sc_breq: array<array<u32, 16>, 4>;
var<workgroup> wg_sc_bscore: array<array<f32, 16>, 4>;
var<workgroup> wg_sc_nee_rad: array<array<vec3<f32>, 16>, 4>;
var<workgroup> wg_sc_nee_dir: array<array<vec3<f32>, 16>, 4>;
var<workgroup> wg_sc_prev_hist: array<vec4<f32>, 4>;
var<workgroup> wg_sc_prev_conf: array<f32, 4>;
var<workgroup> wg_sc_alpha: array<f32, 4>;

fn reconstruct_world_pos_sc(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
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

fn eval_sc_sky_radiance(r_dir: vec3<f32>) -> vec3<f32> {
    if ((light_u.debug_flags.x & 4u) == 0u || light_u.sky_zenith.w <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let y = clamp(r_dir.y, -1.0, 1.0);
    var col = vec3<f32>(0.0);
    if (y >= 0.0) {
        col = mix(light_u.sky_horizon.rgb, light_u.sky_zenith.rgb, pow(y, 0.55));
    } else {
        col = mix(light_u.sky_horizon.rgb, light_u.sky_ground.rgb, pow(-y, 0.55));
    }
    return max(col * light_u.sky_zenith.w, vec3<f32>(0.0));
}

fn ray_aabb_slab_raw_sc(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tsm = min(t0, t1);
    let tbg = max(t0, t1);
    return vec2<f32>(
        max(tsm.x, max(tsm.y, tsm.z)),
        min(tbg.x, min(tbg.y, tbg.z))
    );
}

fn ray_sphere_hit_t_sc(
    ro: vec3<f32>,
    rd: vec3<f32>,
    center: vec3<f32>,
    radius: f32,
    plane_n: vec3<f32>,
    t_min: f32,
    t_max: f32
) -> f32 {
    let oc = ro - center;
    let a = dot(rd, rd);
    if (a <= 1e-12) {
        return -1.0;
    }
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - a * c;
    if (disc < 0.0) {
        return -1.0;
    }
    let inv_a = 1.0 / a;
    let sq = sqrt(disc);
    let t_enter = (-b - sq) * inv_a;
    let t_exit = (-b + sq) * inv_a;
    if (t_exit <= t_min || t_enter >= t_max) {
        return -1.0;
    }
    if (t_enter > t_min) {
        return t_enter;
    }
    let denom = dot(rd, plane_n);
    let side = dot(oc, plane_n);
    if (side * denom < -1e-6) {
        let t_plane = -side / denom;
        if (t_plane > t_min && t_plane < min(t_exit, t_max)) {
            return t_plane;
        }
    }
    return -1.0;
}

fn trace_coarse_sun_vis_sc(
    origin: vec3<f32>,
    hit_n: vec3<f32>,
    sun_dir: vec3<f32>,
    node_count: u32,
    t_min: f32,
    t_max: f32,
    is_emissive_nee: bool
) -> f32 {
    if (node_count == 0u || (!is_emissive_nee && (light_u.shadow_flags.x & 1u) == 0u)) {
        return 1.0;
    }
    let ro = origin + hit_n * t_min;
    let inv_d = safe_inv_dir(sun_dir);
    let root_h = ray_aabb_slab(ro, inv_d, bvh_nodes[0u].aabb_min, bvh_nodes[0u].aabb_max, 0.01, t_max);
    if (root_h.x > root_h.y) {
        return 1.0;
    }

    let s_mult = max(sc_u.trace_params.x, 0.2);
    let inst_len = arrayLength(&instances);
    var cached_inst = 0xFFFFFFFFu;
    var loc_o = ro;
    var loc_inv_d = inv_d;
    var loc_valid = true;

    var stack: array<u32, 20>;
    var sp = 1u;
    stack[0u] = 0u;
    var steps = 0u;
    var trans = 1.0;

    while (sp > 0u && steps < 48u && trans > 0.04) {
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
                let lh = ray_aabb_slab(ro, inv_d, bvh_nodes[l_idx].aabb_min, bvh_nodes[l_idx].aabb_max, 0.01, t_max);
                ok_l = lh.x <= lh.y;
                hl_x = lh.x;
            }
            if (r_idx < node_count) {
                let rh = ray_aabb_slab(ro, inv_d, bvh_nodes[r_idx].aabb_min, bvh_nodes[r_idx].aabb_max, 0.01, t_max);
                ok_r = rh.x <= rh.y;
                hr_x = rh.x;
            }
            let left_first = ok_l && (!ok_r || hl_x < hr_x);
            if (ok_l && ok_r && sp + 1u < 20u) {
                stack[sp] = select(l_idx, r_idx, left_first);
                sp = sp + 1u;
            }
            if (ok_l || ok_r) {
                stack[sp] = select(r_idx, l_idx, left_first);
                sp = sp + 1u;
            }
            continue;
        }

        if (is_emissive_nee) {
            if ((node.node_meta & BVH_LEAF_FLAG_NO_GI) != 0u) {
                continue;
            }
        } else if ((node.node_meta & BVH_LEAF_FLAG_NO_SHADOW) != 0u) {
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
                loc_o = ro;
                loc_inv_d = inv_d;
                loc_valid = true;
            }
        } else if (cached_inst != inst_idx) {
            cached_inst = inst_idx;
            let inst = instances[inst_idx];
            let xf = transform_ray_to_instance_local(inst.model, ro, sun_dir);
            loc_valid = xf.valid;
            if (loc_valid) {
                loc_o = xf.origin;
                loc_inv_d = safe_inv_dir(xf.dir);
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

        for (var g = 0u; g < 4u; g = g + 1u) {
            let mg = sub_buckets[b_base + g];
            if (quantized_aabb_count(mg) == 0u) {
                continue;
            }
            if (is_emissive_nee && ((mg.max_yz_meta >> 26u) & 1u) != 0u) {
                continue;
            }
            let gmin = decode_quantized_aabb_min(mg, p_min, p_ext);
            let gmax = decode_quantized_aabb_max(mg, p_min, p_ext);
            let gh = ray_aabb_slab(loc_o, loc_inv_d, gmin, gmax, 0.01, t_max);
            if (gh.x > gh.y) {
                continue;
            }
            let surf = sub_surfel_cards[b_base + g];
            let fill = f32((surf.oct16_fill_sph >> 16u) & 0xFFu) * (1.0 / 255.0);
            if (is_emissive_nee) {
                // Skip only the host surface card we started inside; any solid wall in front blocks 100%!
                if (gh.x <= 0.02) {
                    let gcenter = 0.5 * (gmin + gmax);
                    if (dot(gcenter - loc_o, sun_dir) <= 0.0) {
                        continue;
                    }
                }
                if (fill >= 0.35) {
                    return 0.0;
                }
            }
            let solid_fill = clamp(fill * (1.0 + 0.35 * smoothstep(0.50, 0.86, fill)), 0.0, 0.995);
            trans = trans * (1.0 - solid_fill);
            if (trans <= 0.04) {
                return 0.0;
            }
        }
    }
    return clamp(trans, 0.0, 1.0);
}

// ─── Pass 1: Surface Cache Eviction & Force Reset (5/8 SB, 0 Tex, 0 LDS) ────
// Dispatches `(SC_MAX_PATCHES / 64, 1, 1)` = `(512, 1, 1)`.
@compute @workgroup_size(64, 1, 1)
fn cs_sc_evict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= SC_MAX_PATCHES) {
        return;
    }
    let force_reset = (sc_u.screen_meta.w & 4u) != 0u;
    if (force_reset) {
        // 32,768 * 32 == 1,048,576 == 2 * 32^3 * 16 exact full indirection reset!
        let base_c = slot * 32u;
        for (var k = 0u; k < 32u; k = k + 1u) {
            atomicStore(&sc_indir_rw[base_c + k], SC_INVALID_SLOT);
        }
        sc_geom_rw[slot].pos_x = 0.0;
        sc_geom_rw[slot].pos_y = 0.0;
        sc_geom_rw[slot].pos_z = 0.0;
        atomicStore(&sc_geom_rw[slot].flags_tick, 0u);
        sc_geom_rw[slot].nx = 0.0;
        sc_geom_rw[slot].ny = 1.0;
        sc_geom_rw[slot].nz = 0.0;
        sc_geom_rw[slot].packed_cell = 0u;
        let sb = slot * SC_PATCH_VEC4_STRIDE;
        sc_irrad_rw[sb + 0u] = vec4<f32>(0.0);
        sc_irrad_rw[sb + 1u] = vec4<f32>(0.0);
        sc_irrad_rw[sb + 2u] = vec4<f32>(0.0);
        sc_irrad_rw[sb + 3u] = vec4<f32>(0.0);
        sc_irrad_rw[sb + 4u] = vec4<f32>(0.0);
        sc_free_rw[slot] = slot;
        if (slot == 0u) {
            atomicStore(&sc_state_rw.free_top, i32(SC_MAX_PATCHES));
            atomicStore(&sc_state_rw.trace_count, 0u);
            sc_state_rw.active_cursor = 0u;
            sc_state_rw.lru_mode = 0u;
        }
        return;
    }

    if (slot == 0u) {
        atomicStore(&sc_state_rw.trace_count, 0u);
    }

    let flags_tick = atomicLoad(&sc_geom_rw[slot].flags_tick);
    if ((flags_tick & 4u) == 0u) {
        return;
    }
    let lvl = flags_tick & 1u;
    let is_rank1 = (flags_tick & SC_META_FLAG_RANK1) != 0u;
    let s_sc = max(sc_u.clip_bounds[lvl].w / f32(SC_GRID_DIM), 1e-4);
    let anchor_pos = vec3<f32>(sc_geom_rw[slot].pos_x, sc_geom_rw[slot].pos_y, sc_geom_rw[slot].pos_z);
    let ic = vec3<i32>(floor(anchor_pos / s_sc));
    let rel = ic - sc_u.clip_origin[lvl].xyz;
    let out_of_bounds = any(rel < vec3<i32>(0i)) || any(rel >= vec3<i32>(i32(SC_GRID_DIM)));

    let tick_cur = sc_u.trace_meta.x & SC_META_TICK_MASK;
    let last_seen = (flags_tick >> 4u) & SC_META_TICK_MASK;
    let age = (tick_cur - last_seen) & SC_META_TICK_MASK;
    let entry_inval = gi_eval_invalidation_at(anchor_pos, s_sc, gi_inval);
    let lru_evict = ((sc_state_rw.lru_mode >= 2u) && (age > select(2u, 1u, is_rank1)))
        || ((sc_state_rw.lru_mode == 1u) && (age > select(8u, 2u, is_rank1)))
        || (is_rank1 && (age > 2u || (entry_inval == 2u && age >= 1u)));

    if (out_of_bounds || lru_evict) {
        let cell_id = sc_geom_rw[slot].packed_cell & 0xFFFFFu;
        let _cas = atomicCompareExchangeWeak(&sc_indir_rw[cell_id], slot, SC_INVALID_SLOT);
        sc_geom_rw[slot].pos_x = 0.0;
        sc_geom_rw[slot].pos_y = 0.0;
        sc_geom_rw[slot].pos_z = 0.0;
        atomicStore(&sc_geom_rw[slot].flags_tick, 0u);
        sc_geom_rw[slot].packed_cell = 0u;
        let sb = slot * SC_PATCH_VEC4_STRIDE;
        sc_irrad_rw[sb + 0u] = vec4<f32>(0.0);
        sc_irrad_rw[sb + 1u] = vec4<f32>(0.0);
        sc_irrad_rw[sb + 2u] = vec4<f32>(0.0);
        sc_irrad_rw[sb + 3u] = vec4<f32>(0.0);
        sc_irrad_rw[sb + 4u] = vec4<f32>(0.0);
        let push_idx = atomicAdd(&sc_state_rw.free_top, 1i);
        if (push_idx >= 0i && u32(push_idx) < SC_MAX_PATCHES) {
            sc_free_rw[u32(push_idx)] = slot;
        }
        return;
    }

    if (entry_inval == 2u) {
        let next_ft = (flags_tick & (~SC_META_FLAG_PENDING_SMOOTH)) | SC_META_FLAG_PENDING_SHOCK;
        atomicStore(&sc_geom_rw[slot].flags_tick, next_ft);
        let sb = slot * SC_PATCH_VEC4_STRIDE;
        let old_h = sc_irrad_rw[sb + 4u];
        let old_diag = bitcast<u32>(old_h.w) & (~SC_DIAG_FLAG_CONVERGED);
        sc_irrad_rw[sb + 4u] = vec4<f32>(old_h.x, old_h.y, old_h.z, bitcast<f32>(old_diag));
    } else if (entry_inval == 1u) {
        if ((flags_tick & SC_META_FLAG_PENDING_SHOCK) == 0u) {
            atomicStore(&sc_geom_rw[slot].flags_tick, flags_tick | SC_META_FLAG_PENDING_SMOOTH);
        }
        let sb = slot * SC_PATCH_VEC4_STRIDE;
        let old_h = sc_irrad_rw[sb + 4u];
        let old_diag = bitcast<u32>(old_h.w) & (~SC_DIAG_FLAG_CONVERGED);
        sc_irrad_rw[sb + 4u] = vec4<f32>(old_h.x, old_h.y, old_h.z, bitcast<f32>(old_diag));
    }
}

fn alloc_sc_level_patch(lvl: u32, world_pos: vec3<f32>, n: vec3<f32>, nbin: u32, tick_cur: u32) {
    let bounds = sc_u.clip_bounds[lvl];
    let s_sc = max(bounds.w / f32(SC_GRID_DIM), 1e-4);
    let ic = vec3<i32>(floor(world_pos / s_sc));
    let rel = ic - sc_u.clip_origin[lvl].xyz;
    if (any(rel < vec3<i32>(0i)) || any(rel >= vec3<i32>(i32(SC_GRID_DIM)))) {
        return;
    }

    let cell_id = sc_toroidal_cell_id(lvl, ic, nbin);
    let hslot = (cell_id ^ (cell_id >> 6u) ^ (cell_id >> 12u) ^ (cell_id >> 18u)) & 63u;
    if (atomicExchange(&wg_sc_seen[hslot], cell_id) == cell_id) {
        return;
    }

    let existing = atomicLoad(&sc_indir_rw[cell_id]);
    if (existing < SC_MAX_PATCHES) {
        let cur_m = atomicLoad(&sc_geom_rw[existing].flags_tick);
        let last_t = (cur_m >> 4u) & SC_META_TICK_MASK;
        let was_rank1 = (cur_m & SC_META_FLAG_RANK1) != 0u;
        if ((was_rank1 || last_t != tick_cur) && (cur_m & 4u) != 0u) {
            let next_m = (cur_m & (0xFu | SC_META_PENDING_MASK)) | (tick_cur << 4u);
            let _cas_m = atomicCompareExchangeWeak(&sc_geom_rw[existing].flags_tick, cur_m, next_m);
        }
        return;
    }
    if (existing == SC_CLAIMED_SLOT) {
        return;
    }
    if (atomicLoad(&sc_state_rw.free_top) <= 0i) {
        return;
    }

    let res = atomicCompareExchangeWeak(&sc_indir_rw[cell_id], SC_INVALID_SLOT, SC_CLAIMED_SLOT);
    if (res.exchanged) {
        let fidx = atomicSub(&sc_state_rw.free_top, 1i);
        if (fidx > 0i && u32(fidx - 1i) < SC_MAX_PATCHES) {
            let slot = sc_free_rw[u32(fidx - 1i)];
            // Clamp anchor strictly inside its integer cell so `floor(anchor / s_sc) == ic` always holds!
            let c_min = (vec3<f32>(ic) + vec3<f32>(0.002)) * s_sc;
            let c_max = (vec3<f32>(ic) + vec3<f32>(0.998)) * s_sc;
            let ap = clamp(world_pos, c_min, c_max);
            sc_geom_rw[slot].pos_x = ap.x;
            sc_geom_rw[slot].pos_y = ap.y;
            sc_geom_rw[slot].pos_z = ap.z;
            sc_geom_rw[slot].nx = n.x;
            sc_geom_rw[slot].ny = n.y;
            sc_geom_rw[slot].nz = n.z;
            sc_geom_rw[slot].packed_cell = cell_id | (nbin << 20u) | (lvl << 24u);
            atomicStore(&sc_geom_rw[slot].flags_tick, lvl | 4u | 8u | (tick_cur << 4u));
            let sb = slot * SC_PATCH_VEC4_STRIDE;
            sc_irrad_rw[sb + 0u] = vec4<f32>(0.0);
            sc_irrad_rw[sb + 1u] = vec4<f32>(0.0);
            sc_irrad_rw[sb + 2u] = vec4<f32>(0.0);
            sc_irrad_rw[sb + 3u] = vec4<f32>(0.0);
            sc_irrad_rw[sb + 4u] = vec4<f32>(0.0);
            atomicStore(&sc_indir_rw[cell_id], slot);
        } else {
            let _push = atomicAdd(&sc_state_rw.free_top, 1i);
            atomicStore(&sc_indir_rw[cell_id], SC_INVALID_SLOT);
        }
    }
}

// ─── Pass 2: Visible Surface Patch Allocation (2x2 Stride + LDS Dedup, 5/8 SB, 2 Tex) ─
@compute @workgroup_size(8, 8, 1)
fn cs_sc_alloc_visible(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lidx = lid.y * 8u + lid.x;
    atomicStore(&wg_sc_seen[lidx], SC_INVALID_SLOT);
    workgroupBarrier();

    if ((sc_u.screen_meta.w & 1u) == 0u) {
        return;
    }
    let dims = vec2<i32>(textureDimensions(gbuf_depth));
    let tick_cur = sc_u.trace_meta.x & SC_META_TICK_MASK;
    // Deterministic 2x2 sub-pixel phase inside each 2x2 block so all surface orientations get area-unbiased anchors
    let phase = tick_cur & 3u;
    let sub_off = vec2<i32>(i32(phase & 1u), i32((phase >> 1u) & 1u));
    let px = min(vec2<i32>(gid.xy * 2u) + sub_off, dims - vec2<i32>(1));
    if (i32(gid.x * 2u) >= dims.x || i32(gid.y * 2u) >= dims.y) {
        return;
    }

    let depth = textureLoad(gbuf_depth, px, 0).r;
    if (depth >= 50000.0) {
        return;
    }
    // Skip allocating persistent world-space Surface Cache patches on dynamic/character or NO_GI
    // surfaces (e.g. skinned characters / moving props). They receive smooth volumetric World RC + SSIL
    // without leaving dead world-space patches behind as they move.
    let inst_raw = textureLoad(gbuf_instance, px, 0).r & 0x3FFFFFFFu;
    if (inst_raw > 0u) {
        let inst_idx = inst_raw - 1u;
        if (inst_idx < arrayLength(&instances)) {
            let iflags = instances[inst_idx].entity_id_flags.z;
            if ((iflags & (INSTANCE_FLAG_NO_GI | INSTANCE_FLAG_DYNAMIC_SURFACE)) != 0u) {
                return;
            }
        }
    }
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let world_pos = reconstruct_world_pos_sc(uv, depth);
    let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
    let nbin = sc_normal_to_oct4_bin(n);

    let cov0 = sc_level_coverage(world_pos, sc_u.clip_bounds[0]);
    if (cov0 > 1e-4) {
        alloc_sc_level_patch(0u, world_pos, n, nbin, tick_cur);
        if (cov0 < 0.999) {
            alloc_sc_level_patch(1u, world_pos, n, nbin, tick_cur);
        }
        return;
    }
    let cov1 = sc_level_coverage(world_pos, sc_u.clip_bounds[1]);
    if (cov1 > 1e-4) {
        alloc_sc_level_patch(1u, world_pos, n, nbin, tick_cur);
    }
}

// ─── Pass 3A: Schedule Dirty Patches First (3/8 SB) ─────────────────────────
@compute @workgroup_size(64, 1, 1)
fn cs_sc_schedule_dirty(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= SC_MAX_PATCHES) {
        return;
    }
    let flags_tick = atomicLoad(&sc_geom_rw[slot].flags_tick);
    if ((flags_tick & 12u) != 12u) {
        return;
    }
    let max_budget = min(sc_u.screen_meta.z, SC_MAX_TRACE_PATCHES);
    if (atomicLoad(&sc_state_rw.trace_count) >= max_budget) {
        return;
    }
    let q = atomicAdd(&sc_state_rw.trace_count, 1u);
    if (q < max_budget) {
        let lvl = flags_tick & 1u;
        let is_rank1 = (flags_tick & SC_META_FLAG_RANK1) != 0u;
        let rank1_bit = select(0u, 1u << 19u, is_rank1);
        let vis_now_bit = select(1u << 20u, 0u, is_rank1);
        sc_queue_rw[q] = slot | (lvl << 16u) | (1u << 18u) | rank1_bit | vis_now_bit;
        atomicStore(&sc_geom_rw[slot].flags_tick, (flags_tick & ~(8u | SC_META_PENDING_MASK)) | SC_META_FLAG_QUEUED_DIRTY);
    }
}

// ─── Pass 3A-2: Priority-Drain Pending Shock Patches (4/8 SB, reuses schedule_bg) ─
@compute @workgroup_size(64, 1, 1)
fn cs_sc_schedule_pending(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= SC_MAX_PATCHES) {
        return;
    }
    let slot = (idx + sc_state_rw.active_cursor) & (SC_MAX_PATCHES - 1u);
    let flags_tick = atomicLoad(&sc_geom_rw[slot].flags_tick);
    if ((flags_tick & 4u) == 0u
        || (flags_tick & SC_META_FLAG_QUEUED_DIRTY) != 0u
        || (flags_tick & SC_META_FLAG_PENDING_SHOCK) == 0u)
    {
        return;
    }
    let is_rank1 = (flags_tick & SC_META_FLAG_RANK1) != 0u;
    let tick_cur = sc_u.trace_meta.x & SC_META_TICK_MASK;
    let last_seen = (flags_tick >> 4u) & SC_META_TICK_MASK;
    let age = (tick_cur - last_seen) & SC_META_TICK_MASK;
    let max_age = select(4u, 2u, is_rank1);
    if (age > max_age) {
        return;
    }
    let max_budget = min(sc_u.screen_meta.z, SC_MAX_TRACE_PATCHES);
    if (atomicLoad(&sc_state_rw.trace_count) >= max_budget) {
        return;
    }
    let q = atomicAdd(&sc_state_rw.trace_count, 1u);
    if (q < max_budget) {
        let lvl = flags_tick & 1u;
        let rank1_bit = select(0u, 1u << 19u, is_rank1);
        let vis_now_bit = select(0u, 1u << 20u, !is_rank1 && age == 0u);
        sc_queue_rw[q] = slot | (lvl << 16u) | rank1_bit | vis_now_bit | SC_QUEUE_FLAG_SHOCK;
        atomicStore(&sc_geom_rw[slot].flags_tick, (flags_tick & (~SC_META_PENDING_MASK)) | SC_META_FLAG_QUEUED_DIRTY);
    }
}

// ─── Pass 3B: Variance-Guided Round-Robin Refresh (4/8 SB) ──────────────────
@compute @workgroup_size(64, 1, 1)
fn cs_sc_schedule_refresh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= SC_MAX_PATCHES) {
        return;
    }
    let slot = (idx + sc_state_rw.active_cursor) & (SC_MAX_PATCHES - 1u);
    let flags_tick = atomicLoad(&sc_geom_rw[slot].flags_tick);
    if ((flags_tick & 4u) == 0u) {
        return;
    }
    if ((flags_tick & SC_META_FLAG_QUEUED_DIRTY) != 0u) {
        atomicStore(&sc_geom_rw[slot].flags_tick, flags_tick & (~SC_META_FLAG_QUEUED_DIRTY));
        return;
    }
    let max_budget = min(sc_u.screen_meta.z, SC_MAX_TRACE_PATCHES);
    if (atomicLoad(&sc_state_rw.trace_count) >= max_budget) {
        return;
    }
    let is_rank1 = (flags_tick & SC_META_FLAG_RANK1) != 0u;
    let tick_cur = sc_u.trace_meta.x & SC_META_TICK_MASK;
    let last_seen = (flags_tick >> 4u) & SC_META_TICK_MASK;
    let age = (tick_cur - last_seen) & SC_META_TICK_MASK;
    let max_age = select(4u, 2u, is_rank1);
    if (age > max_age) {
        return;
    }

    let has_pending_smooth = (flags_tick & SC_META_FLAG_PENDING_SMOOTH) != 0u;
    let settle_gate = (sc_u.screen_meta.w & 128u) != 0u;
    let hist = sc_irrad_ro[slot * SC_PATCH_VEC4_STRIDE + 4u];
    let diag_bits = bitcast<u32>(hist.w);
    let is_converged = (diag_bits & SC_DIAG_FLAG_CONVERGED) != 0u;
    if (!has_pending_smooth) {
        if (settle_gate && is_converged) {
            return;
        }
        if (is_converged && ((tick_cur + slot) & 3u) != 0u) {
            return;
        }
        if (is_rank1 && hist.x >= 2.0 && ((tick_cur + slot) & 1u) != 0u) {
            return;
        }
    }

    let q = atomicAdd(&sc_state_rw.trace_count, 1u);
    if (q < max_budget) {
        let lvl = flags_tick & 1u;
        let rank1_bit = select(0u, 1u << 19u, is_rank1);
        let vis_now_bit = select(0u, 1u << 20u, !is_rank1 && age == 0u);
        let smooth_bit = select(0u, SC_QUEUE_FLAG_SMOOTH, has_pending_smooth);
        sc_queue_rw[q] = slot | (lvl << 16u) | rank1_bit | vis_now_bit | smooth_bit;
        if (has_pending_smooth) {
            atomicStore(&sc_geom_rw[slot].flags_tick, flags_tick & (~SC_META_FLAG_PENDING_SMOOTH));
        }
    }
}

// ─── Pass 3C: Prepare Indirect Dispatch Arguments (3/8 SB) ──────────────────
@compute @workgroup_size(1, 1, 1)
fn cs_sc_prepare_indirect() {
    let cur_free = atomicLoad(&sc_state_rw.free_top);
    let clamped_free = clamp(cur_free, 0i, i32(SC_MAX_PATCHES));
    atomicStore(&sc_state_rw.free_top, clamped_free);
    sc_state_rw.lru_mode = select(select(0u, 1u, clamped_free < 4096i), 2u, clamped_free < 1024i);

    let max_budget = min(sc_u.screen_meta.z, SC_MAX_TRACE_PATCHES);
    let raw_cnt = atomicLoad(&sc_state_rw.trace_count);
    let count = min(raw_cnt, max_budget);
    sc_queue_rw[SC_MAX_TRACE_PATCHES] = count;

    sc_indirect_rw.wg_x = max((count + 3u) / 4u, 1u);
    sc_indirect_rw.wg_y = 1u;
    sc_indirect_rw.wg_z = 1u;
    sc_indirect_rw.trace_count = count;

    sc_state_rw.active_cursor = (sc_state_rw.active_cursor + 2053u) & (SC_MAX_PATCHES - 1u);
}

// ─── Pass 4: Upper-Hemisphere Cosine-Weighted Surface Patch Ray Tracer (8/8 SB, 1 Tex, 2,656 B LDS) ─
const SC_STACK_CAPACITY = 24u;
const SC_MAX_STEPS = 128u;

@compute @workgroup_size(16, 4, 1)
fn cs_sc_patch_trace(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let active_count = min(sc_queue_rw[SC_MAX_TRACE_PATCHES], SC_MAX_TRACE_PATCHES);
    let q_idx = wg_id.x * 4u + lid.y;
    let is_valid = q_idx < active_count;

    var slot = 0u;
    var lvl = 0u;
    var is_new_patch = false;
    var is_rank1 = false;
    var allow_bounce_req = false;
    var is_pending_shock = false;
    var is_pending_smooth = false;
    var anchor_pos = vec3<f32>(0.0);
    var anchor_n = vec3<f32>(0.0, 1.0, 0.0);
    var cell_seed = 0u;

    if (is_valid) {
        let packed_q = sc_queue_rw[q_idx];
        slot = packed_q & 0xFFFFu;
        lvl = (packed_q >> 16u) & 1u;
        is_new_patch = (packed_q & (1u << 18u)) != 0u;
        is_rank1 = (packed_q & (1u << 19u)) != 0u;
        allow_bounce_req = (packed_q & (1u << 20u)) != 0u;
        is_pending_shock = (packed_q & SC_QUEUE_FLAG_SHOCK) != 0u;
        is_pending_smooth = (packed_q & SC_QUEUE_FLAG_SMOOTH) != 0u;
        let pg = sc_geom_ro[slot];
        anchor_pos = pg.anchor_pos_flags.xyz;
        let n_raw = pg.anchor_n_cell.xyz;
        anchor_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_raw), dot(n_raw, n_raw) > 1e-6);
        cell_seed = bitcast<u32>(pg.anchor_n_cell.w);
        if (lid.x == 0u) {
            let sb = slot * SC_PATCH_VEC4_STRIDE;
            wg_sc_prev_hist[lid.y] = sc_irrad_rw[sb + 4u];
            wg_sc_prev_conf[lid.y] = sc_irrad_rw[sb + 3u].w;
        }
    } else if (lid.x == 0u) {
        wg_sc_prev_hist[lid.y] = vec4<f32>(0.0);
        wg_sc_prev_conf[lid.y] = 0.0;
    }
    workgroupBarrier();

    let prev_hist = wg_sc_prev_hist[lid.y];
    let prev_conf = wg_sc_prev_conf[lid.y];
    let prev_diag_u = bitcast<u32>(prev_hist.w);
    let raw_rot = select((prev_diag_u >> 18u) & 0x0FFFu, 0u, is_new_patch || prev_conf <= 0.001);
    // Statically uniform per W3C WGSL uniformity rules (`sc_u` uniform + `@builtin(num_workgroups)`):
    let passes_per_patch = select(
        1u,
        2u,
        (sc_u.screen_meta.w & 64u) == 0u && (sc_u.trace_meta.w >= 32u || num_wgs.x <= 256u)
    );
    let rot_cursor = select(raw_rot, (raw_rot + 1u) & 0x0FFEu, passes_per_patch == 2u && (raw_rot & 1u) != 0u);

    var sh_l0_acc = vec3<f32>(0.0);
    var sh_ur_acc = vec3<f32>(0.0);
    var sh_ug_acc = vec3<f32>(0.0);
    var sh_ub_acc = vec3<f32>(0.0);
    var sh_dmean_acc = vec3<f32>(0.0);
    var sh_t_acc = 0.0;
    var sh_d_acc = 0.0;
    var sh_d2_acc = 0.0;
    var inc_cnt_acc = 0u;
    var hit_cnt_acc = 0u;
    var miss_cnt_acc = 0u;
    var best_req_acc = 0u;
    var best_score_acc = 0.0;

    for (var spass = 0u; spass < passes_per_patch; spass = spass + 1u) {
        let eff_batch = rot_cursor + spass;
        if (is_valid) {
            let s_sc = max(sc_u.clip_bounds[lvl].w / f32(SC_GRID_DIM), 1e-4);
            let ray_o = anchor_pos + anchor_n * clamp(0.18 * s_sc, 0.04, 0.09);
            let self_plane_eps = max(0.45 * s_sc, 0.14);
            let ray_d = sc_cosine_hemisphere_dir_16(lid.x, anchor_n, cell_seed, eff_batch);

            let node_count = sc_u.trace_meta.y;
            let t_near_handover = max(0.35 * s_sc, 0.08);
            let t_surf8_limit = max(sc_u.trace_params.z, 6.0);
            let t_min_ray = 0.008;
            let t_max_ray = max(sc_u.trace_params.w, 64.0);
            let d_cheb_cap = 2.5 * s_sc;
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
                let root_hit = ray_aabb_slab(ray_o, inv_d, bvh_nodes[0u].aabb_min, bvh_nodes[0u].aabb_max, t_min_ray, t_cur);
                if (root_hit.x <= root_hit.y) {
                    let s_mult = max(sc_u.trace_params.x, 0.2);
                    let inst_len = arrayLength(&instances);

                    var cached_inst = 0xFFFFFFFFu;
                    var loc_o = ray_o;
                    var loc_d = ray_d;
                    var loc_inv_d = inv_d;
                    var loc_valid = true;
                    var cached_n3 = mat3x3<f32>(
                        vec3<f32>(1.0, 0.0, 0.0),
                        vec3<f32>(0.0, 1.0, 0.0),
                        vec3<f32>(0.0, 0.0, 1.0)
                    );

                    var stack: array<u32, SC_STACK_CAPACITY>;
                    var stack_t: array<f32, SC_STACK_CAPACITY>;
                    var sp = 1u;
                    stack[0u] = 0u;
                    stack_t[0u] = root_hit.x;
                    var steps = 0u;
                    var stack_overflow = false;

                    while (sp > 0u && steps < SC_MAX_STEPS && trans > 0.08) {
                        sp = sp - 1u;
                        if (stack_t[sp] >= t_cur) {
                            continue;
                        }
                        steps = steps + 1u;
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
                                let lh = ray_aabb_slab(ray_o, inv_d, bvh_nodes[l_idx].aabb_min, bvh_nodes[l_idx].aabb_max, t_min_ray, t_cur);
                                ok_l = lh.x <= lh.y;
                                hl_x = lh.x;
                            }
                            if (r_idx < node_count) {
                                let rh = ray_aabb_slab(ray_o, inv_d, bvh_nodes[r_idx].aabb_min, bvh_nodes[r_idx].aabb_max, t_min_ray, t_cur);
                                ok_r = rh.x <= rh.y;
                                hr_x = rh.x;
                            }
                            let left_first = ok_l && (!ok_r || hl_x < hr_x);
                            if (ok_l && ok_r) {
                                if (sp + 1u < SC_STACK_CAPACITY) {
                                    stack[sp] = select(l_idx, r_idx, left_first);
                                    stack_t[sp] = select(hl_x, hr_x, left_first);
                                    sp = sp + 1u;
                                } else {
                                    stack_overflow = true;
                                }
                            }
                            if (ok_l || ok_r) {
                                stack[sp] = select(r_idx, l_idx, left_first);
                                stack_t[sp] = select(hr_x, hl_x, left_first);
                                sp = sp + 1u;
                            }
                            continue;
                        }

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
                                loc_o = ray_o;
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
                                let rel_o = ray_o - inst.model[3].xyz;
                                loc_o = vec3<f32>(dot(r0, rel_o), dot(r1, rel_o), dot(r2, rel_o)) * inv_det;
                                loc_d = vec3<f32>(dot(r0, ray_d), dot(r1, ray_d), dot(r2, ray_d)) * inv_det;
                                loc_inv_d = safe_inv_dir(loc_d);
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
                        let leaf_macro = steps >= 48u;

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
                            let raw_gh = ray_aabb_slab_raw_sc(loc_o, loc_inv_d, gmin, gmax);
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
                                    let hit_p = ray_o + ray_d * hit_t;
                                    // Reject coplanar self-intersections on the patch's own host surface (never skips walls or ceilings!)
                                    if (abs(dot(wn, anchor_n)) > 0.70 && dot(hit_p - anchor_pos, anchor_n) < self_plane_eps) {
                                        continue;
                                    }
                                    let solid_fill = clamp(fill * (1.0 + 0.35 * smoothstep(0.50, 0.86, fill)), 0.0, 0.995);
                                    let a_hit = solid_fill;
                                    if (a_hit > 0.01) {
                                        let w_hit = trans * a_hit;
                                        let card_rad = unpack_rgb9e5(surf.rgb9e5_rad);
                                        let is_em = ((mg.max_yz_meta >> 26u) & 1u) != 0u;
                                        let hit_em = select(vec3<f32>(0.0), card_rad, is_em && show_emissive);
                                        let hit_alb = select(min(card_rad, vec3<f32>(0.90)), min(card_rad, vec3<f32>(0.45)), is_em);
                                        let hit_n = select(wn, -wn, dot(wn, ray_d) > 0.0);
                                        emissive_acc = emissive_acc + hit_em * w_hit;
                                        alb_acc = alb_acc + hit_alb * w_hit;
                                        pos_acc = pos_acc + (ray_o + ray_d * hit_t) * w_hit;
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
                                let raw_bh = ray_aabb_slab_raw_sc(loc_o, loc_inv_d, lmin, lmax);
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
                                let st_raw = ray_sphere_hit_t_sc(loc_o, loc_d, lcenter, sph_r, local_n, t_min_ray, t_cur);
                                if (st_raw < 0.0) {
                                    continue;
                                }
                                let st = clamp(st_raw, max(raw_bh.x, t_min_ray), min(raw_bh.y, t_cur));

                                let wn_raw = cached_n3 * local_n;
                                let wn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn_raw), dot(wn_raw, wn_raw) > 1e-6);
                                let hit_p = ray_o + ray_d * st;
                                // Reject coplanar self-intersections on the patch's own host surface (never skips walls or ceilings!)
                                if (abs(dot(wn, anchor_n)) > 0.70 && dot(hit_p - anchor_pos, anchor_n) < self_plane_eps) {
                                    continue;
                                }
                                let solid_fill = clamp(fill * (1.0 + 0.35 * smoothstep(0.50, 0.86, fill)), 0.0, 0.995);
                                let a_hit = solid_fill;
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
                                pos_acc = pos_acc + (ray_o + ray_d * st) * w_hit;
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
                    incomplete = (stack_overflow || sp > 0u) && trans > 0.08;
                }
            }

            // Shade dominant hit: Direct Sun + Punctual/Area Lights + Emissive + Prev-Frame Atlas Multi-Bounce
            var rad_hit = vec3<f32>(0.0);
            if (hit_w_sum > 1e-4 && show_gi_bounce) {
                let inv_hw = 1.0 / hit_w_sum;
                let avg_pos = pos_acc * inv_hw;
                let avg_n = select(-ray_d, normalize(norm_acc), dot(norm_acc, norm_acc) > 1e-6);
                let avg_alb = alb_acc * inv_hw;
                let diff_boost = clamp(light_u.rc_gi_params.y, 0.5, 2.0);
                let max_ac = max(avg_alb.r, max(avg_alb.g, avg_alb.b));
                var boosted_alb = avg_alb;
                if (max_ac > 1e-4 && abs(diff_boost - 1.0) > 1e-3) {
                    let boosted = pow(clamp(max_ac, 0.0, 1.0), 1.0 / diff_boost);
                    boosted_alb = avg_alb * (boosted / max_ac);
                }
                let bounce_alb = min(boosted_alb, vec3<f32>(0.85));

                var direct_bounce = vec3<f32>(0.0);
                let sun_strength = style_u.sun_color.w;
                if (sun_strength > 1e-4) {
                    let sun_dir = normalize(style_u.sun_relight.xyz);
                    let nol = max(dot(avg_n, sun_dir), 0.0);
                    if (nol > 1e-4) {
                        let sun_vis = trace_coarse_sun_vis_sc(
                            avg_pos,
                            avg_n,
                            sun_dir,
                            node_count,
                            max(s_sc * 0.25, 0.06),
                            min(t_max_ray, 192.0),
                            false
                        );
                        direct_bounce = direct_bounce + bounce_alb * (style_u.sun_color.rgb * sun_strength * nol * sun_vis);
                    }
                }

                // Deterministic distance-culled evaluation over all <= 16 GI local lights (zero RIS variance!)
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

                var mb_bounce = vec3<f32>(0.0);
                var ray_bounce_miss = false;
                var ray_bounce_req = 0u;
                var ray_bounce_score = 0.0;
                let prev_atlas_valid = (sc_u.screen_meta.w & 2u) != 0u;
                if (prev_atlas_valid) {
                    let mb_cov = wrc_clipmap_total_coverage(avg_pos, wrc_u.prev_clip_bounds);
                    if (mb_cov > 0.05) {
                        // Offset multi-bounce sample clear of the straddling 16^3 atlas texel on thin walls
                        // (~1.35 atlas texels along `avg_n`, capped to 60% of primary ray length so narrow
                        // rooms never overshoot into the opposite wall).
                        let mb_pos = avg_pos + avg_n * clamp(s_sc * 0.85, 0.12, 0.45);
                        let mb_sh_raw = sample_wrc_clipmap_atlas_strict(prev_clipmap_sh, linear_sampler, mb_pos, wrc_u.prev_clip_bounds);
                        if (mb_sh_raw.sh3.w > 0.05) {
                            let mb_in = eval_geomerics_l1(mb_sh_raw, avg_n).rgb;
                            // Directional thin-wall anti-leak gate on coarse 16^3 atlas multi-bounce:
                            // if the atlas texel's net directional radiance arrives from BEHIND `avg_n`,
                            // it belongs to the opposite side of a thin wall -> suppress smoothly while
                            // preserving 100% of isotropic & front-hemisphere multi-bounce!
                            let u_lum = mb_sh_raw.sh1.xyz * 0.2126 + mb_sh_raw.sh2.xyz * 0.7152 + mb_sh_raw.sh3.xyz * 0.0722;
                            let l0_lum = max(dot(mb_sh_raw.sh0.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5);
                            let u_len = length(u_lum);
                            let aniso = clamp((u_len / l0_lum - 0.08) * 4.0, 0.0, 1.0);
                            let front_cos = dot(u_lum, avg_n) / max(u_len, 1e-5);
                            let mb_front = mix(1.0, smoothstep(0.0, 0.45, front_cos), aniso);
                            let mb_gain = clamp(light_u.gi_weights.x, 0.0, 0.95);
                            mb_bounce = bounce_alb * mb_in * (mb_gain * mb_cov * mb_front);
                        }
                        if (mb_sh_raw.sh3.w <= 0.12) {
                            ray_bounce_miss = true;
                            let bounce_alloc_on = (sc_u.screen_meta.w & 32u) != 0u;
                            if (bounce_alloc_on && allow_bounce_req && !is_rank1) {
                                let b_cov0 = sc_level_coverage(avg_pos, sc_u.clip_bounds[0]);
                                let b_cov1 = sc_level_coverage(avg_pos, sc_u.clip_bounds[1]);
                                if (b_cov0 > 0.01 || b_cov1 > 0.01) {
                                    let b_lvl = select(1u, 0u, b_cov0 > 0.01);
                                    let b_bounds = sc_u.clip_bounds[b_lvl];
                                    let b_s = max(b_bounds.w / f32(SC_GRID_DIM), 1e-4);
                                    let b_lc = vec3<i32>(floor((avg_pos - b_bounds.xyz) / b_s));
                                    if (all(b_lc >= vec3<i32>(0i)) && all(b_lc < vec3<i32>(i32(SC_GRID_DIM)))) {
                                        let hit_nbin = sc_normal_to_oct4_bin(avg_n);
                                        ray_bounce_req = u32(b_lc.x)
                                            | (u32(b_lc.y) << 5u)
                                            | (u32(b_lc.z) << 10u)
                                            | (hit_nbin << 15u)
                                            | (b_lvl << 19u)
                                            | (1u << 20u);
                                        let alb_lum = max(dot(avg_alb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.10);
                                        ray_bounce_score = hit_w_sum * alb_lum * select(0.5, 1.0, b_lvl == 0u);
                                    }
                                }
                            }
                        }
                    }
                }

                let direct_gain = clamp(light_u.gi_weights.x, 0.0, 2.5);
                // Phase 5A: Balance-heuristic BSDF MIS damping when explicit Emissive Cluster NEE is active
                var eff_emissive = emissive_acc;
                let em_cnt_bsdf = min(wrc_emissive.counts.x, 32u);
                if (em_cnt_bsdf > 0u && (wrc_emissive.counts.y & 1u) != 0u && show_emissive && dot(eff_emissive, vec3<f32>(1.0)) > 1e-4) {
                    var w_tot_em = 0.0;
                    var best_match_w = 0.0;
                    var best_match_omega = 0.0;
                    for (var ek = 0u; ek < em_cnt_bsdf; ek = ek + 1u) {
                        let ec = wrc_emissive.clusters[ek];
                        let to_ec = ec.center_radius.xyz - anchor_pos;
                        let d2_ec = dot(to_ec, to_ec);
                        let inv_d_ec = inverseSqrt(max(d2_ec, 1e-5));
                        let cos_ec = max(dot(anchor_n, to_ec * inv_d_ec), 0.0);
                        let lum_ec = dot(ec.radiance_area.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                        let r_ec = max(ec.center_radius.w, 0.04);
                        let omega_ec = clamp(ec.radiance_area.w / max(d2_ec, ec.radiance_area.w * 0.25 + 0.04), 0.0, 2.0 * PI);
                        let wk = lum_ec * omega_ec * cos_ec;
                        w_tot_em = w_tot_em + wk;
                        let d_hit_ec = length(avg_pos - ec.center_radius.xyz);
                        if (d_hit_ec <= r_ec * 2.5 && wk > best_match_w) {
                            best_match_w = wk;
                            best_match_omega = omega_ec;
                        }
                    }
                    if (w_tot_em > 1e-6 && best_match_w > 1e-6 && best_match_omega > 1e-5) {
                        let p_nee = (best_match_w / w_tot_em) / best_match_omega;
                        let p_bsdf = max(dot(ray_d, anchor_n), 0.05) / PI;
                        let w_bsdf = p_bsdf / (p_bsdf + p_nee);
                        eff_emissive = eff_emissive * w_bsdf;
                    }
                }
                rad_hit = (direct_bounce * direct_gain + mb_bounce) * hit_w_sum + eff_emissive * direct_gain;
                let gi_sat = clamp(light_u.ao_gi_params.w, 0.0, 2.0);
                if (abs(gi_sat - 1.0) > 1e-3) {
                    let r_lum = dot(rad_hit, vec3<f32>(0.2126, 0.7152, 0.0722));
                    rad_hit = max(mix(vec3<f32>(r_lum), rad_hit, gi_sat), vec3<f32>(0.0));
                }
                let hit_lum = dot(rad_hit, vec3<f32>(0.2126, 0.7152, 0.0722));
                if (hit_lum > 16.0) {
                    rad_hit = rad_hit * (16.0 / hit_lum);
                }
                wg_sc_diag[lid.y][lid.x] = select(0u, 1u, incomplete) | 2u | select(0u, 4u, ray_bounce_miss);
                wg_sc_breq[lid.y][lid.x] = ray_bounce_req;
                wg_sc_bscore[lid.y][lid.x] = ray_bounce_score;
            } else {
                wg_sc_diag[lid.y][lid.x] = select(0u, 1u, incomplete);
                wg_sc_breq[lid.y][lid.x] = 0u;
                wg_sc_bscore[lid.y][lid.x] = 0.0;
            }

            let trans_sky = select(clamp((trans - 0.08) * (1.0 / 0.92), 0.0, 1.0), 0.0, incomplete);
            let sky_rad = eval_sc_sky_radiance(ray_d);
            let final_rad = max(rad_hit + trans_sky * sky_rad, vec3<f32>(0.0));
            wg_sc_rad[lid.y][lid.x] = vec4<f32>(final_rad, trans_sky);
            wg_sc_depth[lid.y][lid.x] = vec2<f32>(t_cheb, t_cheb * t_cheb);

            // Phase 5A: Explicit Emissive Cluster NEE + Balance-Heuristic MIS (0.00 ms when em_cnt == 0!)
            var nee_rad_lane = vec3<f32>(0.0);
            var nee_dir_lane = anchor_n;
            let em_cnt_nee = min(wrc_emissive.counts.x, 32u);
            if (em_cnt_nee > 0u && (wrc_emissive.counts.y & 1u) != 0u && show_emissive && show_gi_bounce) {
                var w_tot = 0.0;
                for (var ek = 0u; ek < em_cnt_nee; ek = ek + 1u) {
                    let ec = wrc_emissive.clusters[ek];
                    let to_ec = ec.center_radius.xyz - anchor_pos;
                    let d2_ec = dot(to_ec, to_ec);
                    let inv_d_ec = inverseSqrt(max(d2_ec, 1e-5));
                    let cos_ec = max(dot(anchor_n, to_ec * inv_d_ec), 0.0);
                    let lum_ec = dot(ec.radiance_area.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                    let omega_ec = clamp(ec.radiance_area.w / max(d2_ec, ec.radiance_area.w * 0.25 + 0.04), 0.0, 2.0 * PI);
                    w_tot = w_tot + lum_ec * omega_ec * cos_ec;
                }
                if (w_tot > 1e-5) {
                    let h_nee = wrc_hash_u32(cell_seed ^ (eff_batch * 0x9E3779B9u) ^ (lid.x * 0x85EBCA6Bu));
                    let u_sel = fract((f32(lid.x) + 0.5) * (1.0 / 16.0) + f32(h_nee & 0xFFFFu) * (1.0 / 65536.0)) * w_tot;
                    var cdf = 0.0;
                    var win_k = 0u;
                    var win_w = 0.0;
                    var win_omega = 0.0;
                    for (var ek = 0u; ek < em_cnt_nee; ek = ek + 1u) {
                        let ec = wrc_emissive.clusters[ek];
                        let to_ec = ec.center_radius.xyz - anchor_pos;
                        let d2_ec = dot(to_ec, to_ec);
                        let inv_d_ec = inverseSqrt(max(d2_ec, 1e-5));
                        let cos_ec = max(dot(anchor_n, to_ec * inv_d_ec), 0.0);
                        let lum_ec = dot(ec.radiance_area.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                        let omega_ec = clamp(ec.radiance_area.w / max(d2_ec, ec.radiance_area.w * 0.25 + 0.04), 0.0, 2.0 * PI);
                        let wk = lum_ec * omega_ec * cos_ec;
                        cdf = cdf + wk;
                        if (wk > 1e-6) {
                            win_k = ek;
                            win_w = wk;
                            win_omega = omega_ec;
                            if (cdf >= u_sel) {
                                break;
                            }
                        }
                    }
                    if (win_w > 1e-6 && win_omega > 1e-5) {
                        let ec = wrc_emissive.clusters[win_k];
                        // Aim strictly at the emissive cluster centroid (never jitter isotropically by flat-wall
                        // bounding radius, which could teleport `target_p` across an adjacent thin wall!).
                        let target_p = ec.center_radius.xyz;
                        let to_t = target_p - ray_o;
                        let dist_t = length(to_t);
                        if (dist_t > 0.05) {
                            let dir_t = to_t / dist_t;
                            let cos_t = dot(anchor_n, dir_t);
                            if (cos_t > 0.04) {
                                // Trace all the way to `dist_t`, skipping only emissive cards so opaque thin walls
                                // ALWAYS block external emissive clusters regardless of cluster radius or sun shadow flag!
                                let vis = trace_coarse_sun_vis_sc(
                                    anchor_pos,
                                    anchor_n,
                                    dir_t,
                                    node_count,
                                    clamp(0.18 * s_sc, 0.04, 0.09),
                                    dist_t,
                                    true
                                );
                                if (vis > 1e-4) {
                                    let p_sel = win_w / w_tot;
                                    let p_nee = p_sel / win_omega;
                                    let p_bsdf = cos_t / PI;
                                    let w_nee = p_nee / (p_nee + p_bsdf);
                                    let direct_gain_nee = clamp(light_u.gi_weights.x, 0.0, 2.5);
                                    var est = ec.radiance_area.rgb * (vis * w_nee * (cos_t * win_omega / (PI * p_sel)) * direct_gain_nee);
                                    let est_lum = dot(est, vec3<f32>(0.2126, 0.7152, 0.0722));
                                    if (est_lum > 16.0) {
                                        est = est * (16.0 / est_lum);
                                    }
                                    nee_rad_lane = max(est, vec3<f32>(0.0));
                                    nee_dir_lane = dir_t;
                                }
                            }
                        }
                    }
                }
            }
            wg_sc_nee_rad[lid.y][lid.x] = nee_rad_lane;
            wg_sc_nee_dir[lid.y][lid.x] = nee_dir_lane;
        } else {
            wg_sc_rad[lid.y][lid.x] = vec4<f32>(0.0);
            wg_sc_depth[lid.y][lid.x] = vec2<f32>(0.0);
            wg_sc_diag[lid.y][lid.x] = 0u;
            wg_sc_breq[lid.y][lid.x] = 0u;
            wg_sc_bscore[lid.y][lid.x] = 0.0;
            wg_sc_nee_rad[lid.y][lid.x] = vec3<f32>(0.0);
            wg_sc_nee_dir[lid.y][lid.x] = vec3<f32>(0.0, 1.0, 0.0);
        }
        workgroupBarrier();

        if (is_valid && lid.x < 4u) {
            for (var i = 0u; i < SC_RAYS_PER_PATCH; i = i + 1u) {
                let d_i = sc_cosine_hemisphere_dir_16(i, anchor_n, cell_seed, eff_batch);
                let rt = wg_sc_rad[lid.y][i];
                let nr = wg_sc_nee_rad[lid.y][i];
                let nd = wg_sc_nee_dir[lid.y][i];
                let dp = wg_sc_depth[lid.y][i];
                sh_l0_acc = sh_l0_acc + rt.rgb + nr;
                sh_ur_acc = sh_ur_acc + d_i * rt.r + nd * nr.r;
                sh_ug_acc = sh_ug_acc + d_i * rt.g + nd * nr.g;
                sh_ub_acc = sh_ub_acc + d_i * rt.b + nd * nr.b;
                sh_dmean_acc = sh_dmean_acc + d_i;
                sh_t_acc = sh_t_acc + rt.a;
                sh_d_acc = sh_d_acc + dp.x;
                sh_d2_acc = sh_d2_acc + dp.y;
                if (lid.x == 0u) {
                    let dg = wg_sc_diag[lid.y][i];
                    inc_cnt_acc = inc_cnt_acc + (dg & 1u);
                    hit_cnt_acc = hit_cnt_acc + ((dg >> 1u) & 1u);
                    miss_cnt_acc = miss_cnt_acc + ((dg >> 2u) & 1u);
                    let sc = wg_sc_bscore[lid.y][i];
                    if (sc > best_score_acc) {
                        best_score_acc = sc;
                        best_req_acc = wg_sc_breq[lid.y][i];
                    }
                }
            }
        }
        workgroupBarrier();
    }

    let total_rays_f = f32(SC_RAYS_PER_PATCH * passes_per_patch);
    let inv_n = 1.0 / total_rays_f;

    if (is_valid && lid.x == 0u) {
        sc_queue_rw[SC_BOUNCE_REQ_OFFSET + q_idx] = best_req_acc;

        let batch_l0 = sh_l0_acc * inv_n;
        let batch_lum = dot(batch_l0, vec3<f32>(0.2126, 0.7152, 0.0722));

        var alpha = 1.0;
        var next_n = 1.0;
        var next_mean = batch_lum;
        var next_m2 = 0.0;
        var converged = false;

        if (!is_new_patch && prev_conf > 0.001 && prev_hist.x >= 0.5) {
            if (is_pending_shock) {
                alpha = select(0.80, 0.65, passes_per_patch == 1u);
                next_n = 1.0;
                next_mean = prev_hist.y + (batch_lum - prev_hist.y) * alpha;
                next_m2 = 0.0;
                converged = false;
            } else {
                let prev_n = prev_hist.x;
                let prev_mean = prev_hist.y;
                let prev_m2 = prev_hist.z;
                let prev_var = max(prev_m2 / max(prev_n - 1.0, 1.0), 0.0);
                let prev_std = sqrt(prev_var);
                let delta = batch_lum - prev_mean;
                let shock_thresh = max(3.5 * prev_std, max(prev_mean * 0.45, 0.04));
                if (prev_n >= 4.0 && abs(delta) > shock_thresh) {
                    let eff_n = min(prev_n, 3.0);
                    next_n = eff_n + 1.0;
                    alpha = 1.0 / next_n;
                    next_mean = prev_mean + delta * alpha;
                    next_m2 = prev_m2 * (eff_n / max(prev_n, 1.0)) + delta * (batch_lum - next_mean);
                } else {
                    next_n = min(prev_n + 1.0, 32.0);
                    let min_alpha = select(0.05, 0.07, is_pending_smooth);
                    let base_alpha = max(1.0 / next_n, min_alpha);
                    let half_alpha = select(clamp(0.28 / max(next_n - 1.0, 1.0), 0.04, 0.14), base_alpha, prev_n < 1.5);
                    alpha = select(base_alpha, half_alpha, passes_per_patch == 1u);
                    next_mean = prev_mean + delta * alpha;
                    let delta2 = batch_lum - next_mean;
                    if (prev_n < 32.0) {
                        next_m2 = prev_m2 + delta * delta2;
                    } else {
                        next_m2 = prev_m2 * (31.0 / 32.0) + delta * delta2;
                    }
                    let cur_std = sqrt(max(next_m2 / max(next_n - 1.0, 1.0), 0.0));
                    let rel_std = cur_std / max(next_mean, 0.05);
                    converged = !is_pending_smooth && (next_n >= 8.0) && (rel_std < 0.04);
                }
            }
        }

        let inc_q8 = min(u32(round(f32(inc_cnt_acc) * inv_n * 255.0)), 255u);
        let miss_frac = select(0.0, f32(miss_cnt_acc) / f32(hit_cnt_acc), hit_cnt_acc > 0u);
        let miss_q8 = min(u32(round(miss_frac * 255.0)), 255u);
        let next_rot = (rot_cursor + passes_per_patch) & 0x0FFFu;
        let diag_bits = inc_q8
            | (miss_q8 << 8u)
            | select(0u, SC_DIAG_FLAG_CONVERGED, converged)
            | select(0u, SC_DIAG_FLAG_RANK1, is_rank1)
            | (next_rot << 18u);

        wg_sc_alpha[lid.y] = alpha;
        sc_irrad_rw[slot * SC_PATCH_VEC4_STRIDE + 4u] = vec4<f32>(
            next_n,
            next_mean,
            max(next_m2, 0.0),
            bitcast<f32>(diag_bits),
        );
    } else if (lid.x == 0u) {
        wg_sc_alpha[lid.y] = 0.0;
    }
    workgroupBarrier();

    // Write Geomerics-L1 compatible Irradiance SH:
    // - L0 = mean(L_i) -> exact E/pi == 1.0 under uniform White Furnace!
    // - u_c = 0.75 * mean(L_i * (d_i - d_mean)) -> EXACT ZERO under uniform sky (White Furnace invariant!)
    //   while capturing crisp directional contrast across bent normals!
    if (is_valid && lid.x < 4u) {
        let l0 = sh_l0_acc * inv_n;
        let d_mean = sh_dmean_acc * inv_n;
        var cur_vec = vec4<f32>(l0, clamp(sh_t_acc * inv_n, 0.0, 1.0));
        if (lid.x == 1u) {
            cur_vec = vec4<f32>((sh_ur_acc * inv_n - d_mean * l0.r) * 0.75, sh_d_acc * inv_n);
        } else if (lid.x == 2u) {
            cur_vec = vec4<f32>((sh_ug_acc * inv_n - d_mean * l0.g) * 0.75, sh_d2_acc * inv_n);
        } else if (lid.x == 3u) {
            cur_vec = vec4<f32>((sh_ub_acc * inv_n - d_mean * l0.b) * 0.75, 1.0);
        }

        let sh_idx = slot * SC_PATCH_VEC4_STRIDE + lid.x;
        let alpha = wg_sc_alpha[lid.y];
        var out_vec = cur_vec;
        if (alpha < 0.999 && prev_conf > 0.001) {
            let prev_vec = sc_irrad_rw[sh_idx];
            out_vec = mix(prev_vec, cur_vec, alpha);
            if (lid.x == 3u) {
                out_vec.w = 1.0;
            }
        }
        sc_irrad_rw[sh_idx] = out_vec;
    }
}

// ─── Pass 4B: Budgeted Off-Screen Rank-1 Surface Patch Bounce Allocation (6/8 SB) ─
@compute @workgroup_size(64, 1, 1)
fn cs_sc_alloc_bounce(@builtin(global_invocation_id) gid: vec3<u32>) {
    if ((sc_u.screen_meta.w & 32u) == 0u || (sc_u.screen_meta.w & 1u) == 0u) {
        return;
    }
    let q_idx = gid.x;
    let active_count = min(sc_queue_ro[SC_MAX_TRACE_PATCHES], SC_MAX_TRACE_PATCHES);
    if (q_idx >= active_count) {
        return;
    }
    let req = sc_queue_ro[SC_BOUNCE_REQ_OFFSET + q_idx];
    if ((req & (1u << 20u)) == 0u) {
        return;
    }
    let b_lvl = (req >> 19u) & 1u;
    let hit_nbin = (req >> 15u) & 15u;
    let lc = vec3<i32>(i32(req & 31u), i32((req >> 5u) & 31u), i32((req >> 10u) & 31u));
    let ic = sc_u.clip_origin[b_lvl].xyz + lc;
    let cell_id = sc_toroidal_cell_id(b_lvl, ic, hit_nbin);
    let tick_cur = sc_u.trace_meta.x & SC_META_TICK_MASK;

    let existing = atomicLoad(&sc_indir_rw[cell_id]);
    if (existing < SC_MAX_PATCHES) {
        let cur_m = atomicLoad(&sc_geom_rw[existing].flags_tick);
        if ((cur_m & 4u) != 0u && (cur_m & SC_META_FLAG_RANK1) != 0u) {
            let last_t = (cur_m >> 4u) & SC_META_TICK_MASK;
            if (((tick_cur - last_t) & SC_META_TICK_MASK) >= 2u) {
                let next_m = (cur_m & (0xFu | SC_META_PENDING_MASK)) | (tick_cur << 4u) | SC_META_FLAG_RANK1;
                let _cas_m = atomicCompareExchangeWeak(&sc_geom_rw[existing].flags_tick, cur_m, next_m);
            }
        }
        return;
    }
    if (existing == SC_CLAIMED_SLOT) {
        return;
    }
    // Strictly reserve >= 75% of the pool for camera-visible Rank-0 patches!
    if (atomicLoad(&sc_state_rw.free_top) <= i32(SC_MAX_PATCHES / 4u)) {
        return;
    }

    let res = atomicCompareExchangeWeak(&sc_indir_rw[cell_id], SC_INVALID_SLOT, SC_CLAIMED_SLOT);
    if (res.exchanged) {
        let fidx = atomicSub(&sc_state_rw.free_top, 1i);
        if (fidx > i32(SC_MAX_PATCHES / 4u) && u32(fidx - 1i) < SC_MAX_PATCHES) {
            let slot = sc_free_rw[u32(fidx - 1i)];
            let s_sc = max(sc_u.clip_bounds[b_lvl].w / f32(SC_GRID_DIM), 1e-4);
            let ap = (vec3<f32>(ic) + vec3<f32>(0.5)) * s_sc;
            let an = sc_oct4_bin_to_normal(hit_nbin);
            sc_geom_rw[slot].pos_x = ap.x;
            sc_geom_rw[slot].pos_y = ap.y;
            sc_geom_rw[slot].pos_z = ap.z;
            sc_geom_rw[slot].nx = an.x;
            sc_geom_rw[slot].ny = an.y;
            sc_geom_rw[slot].nz = an.z;
            sc_geom_rw[slot].packed_cell = cell_id | (hit_nbin << 20u) | (b_lvl << 24u);
            atomicStore(&sc_geom_rw[slot].flags_tick, b_lvl | 4u | 8u | (tick_cur << 4u) | SC_META_FLAG_RANK1);
            let sb = slot * SC_PATCH_VEC4_STRIDE;
            sc_irrad_rw[sb + 0u] = vec4<f32>(0.0);
            sc_irrad_rw[sb + 1u] = vec4<f32>(0.0);
            sc_irrad_rw[sb + 2u] = vec4<f32>(0.0);
            sc_irrad_rw[sb + 3u] = vec4<f32>(0.0);
            sc_irrad_rw[sb + 4u] = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(SC_DIAG_FLAG_RANK1));
            atomicStore(&sc_indir_rw[cell_id], slot);
        } else {
            let _push = atomicAdd(&sc_state_rw.free_top, 1i);
            atomicStore(&sc_indir_rw[cell_id], SC_INVALID_SLOT);
        }
    }
}
