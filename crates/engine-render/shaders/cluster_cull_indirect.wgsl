// GPU-Driven Two-Level Culling Stage 1: Indirect Cluster Frustum + Conservative Hi-Z Culling
// + Deterministic Distance LOD over ONLY surviving instances from `instance_cull.wgsl`!
//
// Dispatched via `dispatch_workgroups_indirect(&surviving_insts, 0)` so offscreen / culled instances
// launch ZERO cluster threads, keeping 10,000+ instance (1M+ cluster) scenes sub-millisecond!
// Strictly WebGPU Core compliant:
// - `cs_cluster_cull_eval_indirect`: exact 8/8 storage buffers + 1 texture
// - `cs_cluster_scan_spine_indirect` & `cs_cluster_scatter_indirect`: 6/8 storage buffers

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>, // x = is_ortho, y = near, z = far, w = pixel_snap
};

struct ClusterCullUniform {
    // x = cluster_count, y = max_wgs, z = phase (0 = P1, 1 = P2),
    // w = flags (bit0=force_all_p1, bit1=lod_enabled, bit2=freeze_vis, bit3=cluster_tree_lod, bits4..6=forced_lod_plus1)
    counts_flags: vec4<u32>,
    // x = hiz_w, y = hiz_h, z = max_mip, w = _pad
    hiz_dims: vec4<u32>,
    // x = splat_scale_mult, y = subpixel_px_thresh, z = lod_density_mult, w = hiz_bias
    params: vec4<f32>,
    // x = pixel_error_thresh_eff, y = hysteresis, z = lod_bias, w = 0
    lod_params: vec4<f32>,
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

struct SurvivingInstance {
    prefix_start: u32,
    prefix_end: u32,
    chunk_list_offset: u32,
    inst_local_rank: u32,
    flags: u32,
    instance_idx: u32,
    _pad0: u32,
    _pad1: u32,
};

struct CullMetaDispatch {
    p1_dispatch: vec4<u32>,
    p2_dispatch: vec4<u32>,
    total_dispatch: vec4<u32>,
    counts: vec4<u32>,
};

// Eval BindGroup (exact 8/8 WebGPU Core storage buffers):
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> cfg: ClusterCullUniform;
@group(0) @binding(2) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> vis_prev: array<u32>;
@group(0) @binding(5) var<storage, read_write> vis_curr: array<atomic<u32>>;
// Each entry stores `(eval_word, resolved_cid)` so Phase 2 & Scatter skip binary search completely!
@group(0) @binding(6) var<storage, read_write> cluster_eval: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> wg_counts: array<u32>;
@group(0) @binding(8) var<storage, read> surviving_insts: array<SurvivingInstance>;
@group(0) @binding(9) var<storage, read> source_chunk_base_cids: array<u32>;
@group(0) @binding(10) var hiz_tex: texture_2d<f32>;

const CLUSTER_FLAG_DYNAMIC: u32 = 1u;
const CLUSTER_FLAG_HAS_VOL: u32 = 2u;
const CLUSTER_FLAG_SUBDIVIDED: u32 = 8u;
const CLUSTER_FLAG_TREE_LOD: u32 = 64u;
const INST_CULL_FLAG_CID_LIST: u32 = 2u;

fn eval_cluster_tree_cut(
    c: SplatClusterGpu,
    inst: GpuInstance,
    is_subdivided: bool,
    is_tree_lod: bool,
    was_vis: bool,
    tree_lod_enabled: bool,
    forced_lod_plus1: u32,
) -> bool {
    if (!tree_lod_enabled || !is_tree_lod) {
        return !is_subdivided;
    }
    if (forced_lod_plus1 != 0u) {
        let target_lod = forced_lod_plus1 - 1u;
        let my_lod = (c.count_opacity_flags >> 26u) & 7u;
        if (my_lod == target_lod) {
            return true;
        }
        if (my_lod > target_lod && !is_subdivided) {
            return true;
        }
        return false;
    }

    let errs = unpack2x16float(c.lod_error_packed);
    let self_err = errs.x;
    let parent_err = errs.y;
    let base_thresh = max(cfg.lod_params.x, 0.1);
    let hyst = clamp(cfg.lod_params.y, 0.0, 0.35);
    let self_thresh = select(base_thresh, base_thresh * (1.0 + hyst), was_vis);
    let parent_thresh = select(base_thresh, base_thresh * max(1.0 - hyst, 0.5), was_vis);

    let is_world_live = (inst.entity_id_flags.z & 2u) != 0u;
    var inst_scale = 1.0;
    if (!is_world_live) {
        inst_scale = max(
            length(inst.model[0].xyz),
            max(length(inst.model[1].xyz), length(inst.model[2].xyz))
        );
    }
    let f_max = max(cam.viewport_focal.z, cam.viewport_focal.w);
    let is_ortho = cam.params.x > 0.5;
    let near = max(cam.params.y, 1e-4);

    var parent_px = 1e30;
    if (parent_err < 65000.0) {
        let p_center_w = select(
            (inst.model * vec4<f32>(c.parent_sphere.xyz, 1.0)).xyz,
            c.parent_sphere.xyz,
            is_world_live
        );
        let p_r_w = c.parent_sphere.w * inst_scale;
        let p_dist = max(length(p_center_w - cam.eye_time.xyz) - p_r_w, near);
        parent_px = select(
            parent_err * inst_scale * f_max / p_dist,
            parent_err * inst_scale * f_max,
            is_ortho
        );
    }
    if (!(parent_px > parent_thresh)) {
        return false;
    }
    if (!is_subdivided || self_err <= 0.0) {
        return true;
    }
    let own_c_l = 0.5 * (c.aabb_min + c.aabb_max);
    let own_r_l = 0.5 * length(c.aabb_max - c.aabb_min);
    let own_c_w = select((inst.model * vec4<f32>(own_c_l, 1.0)).xyz, own_c_l, is_world_live);
    let own_r_w = own_r_l * inst_scale;
    let own_dist = max(length(own_c_w - cam.eye_time.xyz) - own_r_w, near);
    let self_px = select(
        self_err * inst_scale * f_max / own_dist,
        self_err * inst_scale * f_max,
        is_ortho
    );
    return self_px <= self_thresh;
}

var<workgroup> wg_scan: array<u32, 256>;

struct ProjectedBounds {
    frustum_vis: bool,
    straddles_near: bool,
    min_depth: f32,
    ndc_min: vec2<f32>,
    ndc_max: vec2<f32>,
};

fn project_cluster_bounds(c: SplatClusterGpu, inst: GpuInstance) -> ProjectedBounds {
    var out: ProjectedBounds;
    out.frustum_vis = false;
    out.straddles_near = false;
    out.min_depth = cam.params.y;
    out.ndc_min = vec2<f32>(-1.0, -1.0);
    out.ndc_max = vec2<f32>(1.0, 1.0);

    let is_world_live = (inst.entity_id_flags.z & 2u) != 0u;
    let is_ortho = cam.params.x > 0.5;
    let near = cam.params.y;
    let far = cam.params.z;

    let extra_scale = max(cfg.params.x - 1.0, 0.0) * 3.0 * c.max_scale;
    let bmin = c.aabb_min - vec3<f32>(extra_scale);
    let bmax = c.aabb_max + vec3<f32>(extra_scale);

    var min_d = 1e30;
    var max_d = -1e30;
    var ndc_min = vec2<f32>(1e30, 1e30);
    var ndc_max = vec2<f32>(-1e30, -1e30);
    var any_behind_near = false;

    for (var i = 0u; i < 8u; i = i + 1u) {
        let lp = vec3<f32>(
            select(bmin.x, bmax.x, (i & 1u) != 0u),
            select(bmin.y, bmax.y, (i & 2u) != 0u),
            select(bmin.z, bmax.z, (i & 4u) != 0u)
        );
        let wp = select((inst.model * vec4<f32>(lp, 1.0)).xyz, lp, is_world_live);
        let vp = cam.view * vec4<f32>(wp, 1.0);
        let d = -vp.z;
        min_d = min(min_d, d);
        max_d = max(max_d, d);

        if (!is_ortho && d <= near * 1.02) {
            any_behind_near = true;
        } else {
            let clip = cam.proj * vp;
            if (abs(clip.w) > 1e-6) {
                let ndc_xy = clip.xy / clip.w;
                ndc_min = min(ndc_min, ndc_xy);
                ndc_max = max(ndc_max, ndc_xy);
            } else {
                any_behind_near = true;
            }
        }
    }

    if (max_d <= near || min_d >= far) {
        return out;
    }
    if (any_behind_near) {
        out.frustum_vis = true;
        out.straddles_near = true;
        out.min_depth = near;
        out.ndc_min = vec2<f32>(-1.0, -1.0);
        out.ndc_max = vec2<f32>(1.0, 1.0);
        return out;
    }

    if (ndc_max.x < -1.04 || ndc_min.x > 1.04 || ndc_max.y < -1.04 || ndc_min.y > 1.04) {
        return out;
    }

    out.frustum_vis = true;
    out.straddles_near = false;
    out.min_depth = max(min_d, near);
    out.ndc_min = clamp(ndc_min, vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0));
    out.ndc_max = clamp(ndc_max, vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0));
    return out;
}

fn test_hiz_visible(ndc_min: vec2<f32>, ndc_max: vec2<f32>, min_depth: f32) -> bool {
    let hiz_w = cfg.hiz_dims.x;
    let hiz_h = cfg.hiz_dims.y;
    let max_mip = cfg.hiz_dims.z;

    let pad_u = 0.75 / max(f32(hiz_w), 1.0);
    let pad_v = 0.75 / max(f32(hiz_h), 1.0);
    let u0 = clamp(ndc_min.x * 0.5 + 0.5 - pad_u, 0.0, 1.0);
    let u1 = clamp(ndc_max.x * 0.5 + 0.5 + pad_u, 0.0, 1.0);
    let v0 = clamp(0.5 - ndc_max.y * 0.5 - pad_v, 0.0, 1.0);
    let v1 = clamp(0.5 - ndc_min.y * 0.5 + pad_v, 0.0, 1.0);

    let px_w = max((u1 - u0) * f32(hiz_w), 1.0);
    let px_h = max((v1 - v0) * f32(hiz_h), 1.0);
    var mip = clamp(u32(ceil(log2(max(px_w, px_h)))), 0u, max_mip);

    var mip_w = max(hiz_w >> mip, 1u);
    var mip_h = max(hiz_h >> mip, 1u);
    var tx0 = clamp(i32(floor(u0 * f32(mip_w))), 0, i32(mip_w) - 1);
    var tx1 = clamp(i32(floor(u1 * f32(mip_w))), 0, i32(mip_w) - 1);
    var ty0 = clamp(i32(floor(v0 * f32(mip_h))), 0, i32(mip_h) - 1);
    var ty1 = clamp(i32(floor(v1 * f32(mip_h))), 0, i32(mip_h) - 1);

    if ((tx1 - tx0 > 1 || ty1 - ty0 > 1) && mip < max_mip) {
        mip = mip + 1u;
        mip_w = max(hiz_w >> mip, 1u);
        mip_h = max(hiz_h >> mip, 1u);
        tx0 = clamp(i32(floor(u0 * f32(mip_w))), 0, i32(mip_w) - 1);
        tx1 = clamp(i32(floor(u1 * f32(mip_w))), 0, i32(mip_w) - 1);
        ty0 = clamp(i32(floor(v0 * f32(mip_h))), 0, i32(mip_h) - 1);
        ty1 = clamp(i32(floor(v1 * f32(mip_h))), 0, i32(mip_h) - 1);
    }

    let d00 = textureLoad(hiz_tex, vec2<i32>(tx0, ty0), i32(mip)).r;
    let d10 = textureLoad(hiz_tex, vec2<i32>(tx1, ty0), i32(mip)).r;
    let d01 = textureLoad(hiz_tex, vec2<i32>(tx0, ty1), i32(mip)).r;
    let d11 = textureLoad(hiz_tex, vec2<i32>(tx1, ty1), i32(mip)).r;
    let hiz_max_z = max(max(d00, d10), max(d01, d11));

    let safe_near = max(cam.params.y, 1e-4);
    let log_range = max(log2(max(cam.params.z / safe_near, 2.0)), 1e-4);
    let cluster_log_z = clamp(log2(max(min_depth / safe_near, 1.0)) / log_range, 0.0, 0.999);

    return cluster_log_z <= (hiz_max_z + cfg.params.w);
}

fn resolve_candidate_cid_and_fade(tid: u32, surv_count: u32) -> vec2<u32> {
    var lo = 0u;
    var hi = surv_count - 1u;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (tid < surviving_insts[1u + mid].prefix_end) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    let si = surviving_insts[1u + lo];
    let local_j = tid - si.prefix_start;
    if ((si.flags & INST_CULL_FLAG_CID_LIST) != 0u) {
        let list_idx = si.chunk_list_offset + local_j;
        if (list_idx >= arrayLength(&source_chunk_base_cids)) {
            return vec2<u32>(0xFFFFFFFFu, 0u);
        }
        let base_cid = source_chunk_base_cids[list_idx];
        if (base_cid == 0xFFFFFFFFu) {
            return vec2<u32>(0xFFFFFFFFu, 0u);
        }
        return vec2<u32>(base_cid + si.inst_local_rank, si._pad0);
    }
    return vec2<u32>(si.chunk_list_offset + local_j, si._pad0);
}

// Pass 1 (Indirect): Evaluate ONLY clusters belonging to surviving instances.
@compute @workgroup_size(256)
fn cs_cluster_cull_eval_indirect(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let cluster_count = cfg.counts_flags.x;
    let phase = cfg.counts_flags.z;
    let flags_cfg = cfg.counts_flags.w;
    let force_all_p1 = (flags_cfg & 1u) != 0u;
    let lod_enabled = (flags_cfg & 2u) != 0u;
    let freeze_vis = (flags_cfg & 4u) != 0u;
    let tree_lod_enabled = (flags_cfg & 8u) != 0u;
    let forced_lod_plus1 = (flags_cfg >> 4u) & 7u;

    let hdr = surviving_insts[0];
    let surv_count = hdr.inst_local_rank;
    let total_cand = hdr.flags;

    let lid = lid_v.x;
    let tid = wg_id.x * 256u + lid;
    var keep_bit = 0u;

    if (tid < total_cand && surv_count > 0u && tid < arrayLength(&cluster_eval)) {
        if (phase == 0u) {
            let resolved = resolve_candidate_cid_and_fade(tid, surv_count);
            let cid = resolved.x;
            let fade_12 = resolved.y & 0xFFFu;
            var eval_word = 0u;
            if (cid < cluster_count) {
                let c = clusters[cid];
                let count = c.count_opacity_flags & 0x1FFu;
                let cflags = (c.count_opacity_flags >> 17u) & 0x1FFu;
                let is_dyn = (cflags & CLUSTER_FLAG_DYNAMIC) != 0u;
                let has_vol = (cflags & CLUSTER_FLAG_HAS_VOL) != 0u;
                let is_subdivided = (cflags & CLUSTER_FLAG_SUBDIVIDED) != 0u;
                let is_tree_lod = (cflags & CLUSTER_FLAG_TREE_LOD) != 0u;

                let inst_len = arrayLength(&instances);
                let inst_valid = c.instance_idx < inst_len;
                let inst = instances[select(0u, c.instance_idx, inst_valid)];
                let prev_word = vis_prev[cid >> 5u];
                let was_vis = ((prev_word >> (cid & 31u)) & 1u) != 0u;
                let inst_active = inst_valid
                    && ((inst.entity_id_flags.z & 1u) != 0u)
                    && eval_cluster_tree_cut(
                        c,
                        inst,
                        is_subdivided,
                        is_tree_lod,
                        was_vis && !force_all_p1,
                        tree_lod_enabled,
                        forced_lod_plus1,
                    );

                if (inst_active && count > 0u) {
                    var frustum_vis = true;
                    var straddles_near = true;
                    var lod_k = f32(count);

                    if (!is_dyn) {
                        let pb = project_cluster_bounds(c, inst);
                        frustum_vis = pb.frustum_vis;
                        straddles_near = pb.straddles_near;

                        if (frustum_vis && !has_vol) {
                            let is_world_live = (inst.entity_id_flags.z & 2u) != 0u;
                            var inst_scale = 1.0;
                            if (!is_world_live) {
                                inst_scale = max(
                                    length(inst.model[0].xyz),
                                    max(length(inst.model[1].xyz), length(inst.model[2].xyz))
                                );
                            }
                            let world_r = c.max_scale * inst_scale * max(cfg.params.x, 1.0);
                            let f_max = max(cam.viewport_focal.z, cam.viewport_focal.w);
                            let max_px_r = select(
                                world_r * f_max / max(pb.min_depth, 1e-4),
                                world_r * f_max,
                                cam.params.x > 0.5
                            );
                            if (max_px_r < cfg.params.y) {
                                frustum_vis = false;
                            } else if (lod_enabled && count >= 64u && !straddles_near) {
                                let vw = cam.viewport_focal.x;
                                let vh = cam.viewport_focal.y;
                                let sw = max((pb.ndc_max.x - pb.ndc_min.x) * 0.5 * vw, 1.0);
                                let sh = max((pb.ndc_max.y - pb.ndc_min.y) * 0.5 * vh, 1.0);
                                let area_px = sw * sh;
                                lod_k = clamp(area_px * cfg.params.z, 8.0, f32(count));
                            }
                        }
                    }

                    if (frustum_vis) {
                        let p1_keep = force_all_p1 || was_vis || is_dyn || straddles_near;
                        let lod_fp16 = clamp(u32(round(lod_k * 128.0)), 1u, 65535u);
                        eval_word = select(2u, 1u, p1_keep)
                            | select(0u, 8u, straddles_near || is_dyn)
                            | (fade_12 << 4u)
                            | (lod_fp16 << 16u);
                        keep_bit = select(0u, 1u, p1_keep);
                    }
                }
            }
            cluster_eval[tid] = vec2<u32>(eval_word, cid);
        } else {
            // Phase 2: Reuse resolved `cid` from Phase 1 without binary search!
            let prev = cluster_eval[tid];
            let prev_eval = prev.x;
            let cid = prev.y;
            let was_p1 = (prev_eval & 1u) != 0u;
            let was_p2_cand = (prev_eval & 2u) != 0u;
            let bypass_hiz = (prev_eval & 8u) != 0u;
            var new_eval = prev_eval & (~4u);

            if ((was_p1 || was_p2_cand) && cid < cluster_count) {
                let c = clusters[cid];
                let inst_len = arrayLength(&instances);
                let inst_valid = c.instance_idx < inst_len;
                let inst = instances[select(0u, c.instance_idx, inst_valid)];
                let inst_active = inst_valid && ((inst.entity_id_flags.z & 1u) != 0u);

                var hiz_vis = true;
                if (!bypass_hiz && inst_active) {
                    let pb = project_cluster_bounds(c, inst);
                    if (!pb.frustum_vis) {
                        hiz_vis = false;
                    } else if (!pb.straddles_near) {
                        hiz_vis = test_hiz_visible(pb.ndc_min, pb.ndc_max, pb.min_depth);
                    }
                }
                if (was_p2_cand && hiz_vis) {
                    keep_bit = 1u;
                    new_eval = new_eval | 4u;
                }
                if (hiz_vis && !freeze_vis) {
                    let word_idx = cid >> 5u;
                    if (word_idx < arrayLength(&vis_curr)) {
                        atomicOr(&vis_curr[word_idx], 1u << (cid & 31u));
                    }
                }
            }
            cluster_eval[tid] = vec2<u32>(new_eval, cid);
        }
    }

    wg_scan[lid] = keep_bit;
    workgroupBarrier();
    var offset = 1u;
    for (var d_step = 128u; d_step > 0u; d_step = d_step >> 1u) {
        if (lid < d_step) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_scan[bi] = wg_scan[bi] + wg_scan[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }
    if (lid == 0u && wg_id.x < arrayLength(&wg_counts)) {
        wg_counts[wg_id.x] = wg_scan[255];
    }
}
