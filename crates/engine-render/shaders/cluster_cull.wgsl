// GPU-Driven Two-Phase 256-Splat Cluster Frustum + Conservative Hi-Z Occlusion Culling
// + Deterministic Distance LOD (WebGPU Core 8/8 storage buffers, Perspective & Ortho parity).
//
// Phase 1 (`phase == 0u`): Frustum + sub-pixel cull + `vis_prev` filter -> deterministic compaction
//   of `vis_clusters[0..p1_clusters)` in strictly increasing `cluster_id` order.
// Phase 2 (`phase == 1u`): Conservative 4-Tap Hi-Z test against current-frame `Depth32Float` pyramid ->
//   catches newly disoccluded clusters on the SAME frame (zero 1-frame popping!) and appends them
//   to `vis_clusters[p1_clusters..p1_clusters+p2_clusters)`, updating `vis_curr` bitset lock-free.

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>, // x = is_ortho, y = near, z = far, w = pixel_snap
};

struct ClusterCullUniform {
    // x = cluster_count, y = num_wgs, z = phase (0 = P1, 1 = P2),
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

struct CullMetaDispatch {
    // Indirect dispatch slots (each 16-byte aligned for WebGPU dispatch_workgroups_indirect):
    // Offset 0:  P1 clusters [p1_clusters, 1, 1, 0]
    p1_dispatch: vec4<u32>,
    // Offset 16: P2 clusters [p2_clusters, 1, 1, 0]
    p2_dispatch: vec4<u32>,
    // Offset 32: Total P1+P2 clusters [total_clusters, 1, 1, 0]
    total_dispatch: vec4<u32>,
    // Offset 48: Metadata [p1_clusters, p2_clusters, total_clusters, _pad]
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> cfg: ClusterCullUniform;
// Exact 8/8 WebGPU Core storage buffers:
@group(0) @binding(2) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> vis_prev: array<u32>;
@group(0) @binding(5) var<storage, read_write> vis_curr: array<u32>;
@group(0) @binding(6) var<storage, read_write> cluster_eval: array<u32>;
@group(0) @binding(7) var<storage, read_write> wg_counts: array<u32>;
@group(0) @binding(8) var<storage, read_write> vis_clusters: array<SplatClusterGpu>;
@group(0) @binding(9) var<storage, read_write> cull_meta: CullMetaDispatch;
@group(0) @binding(10) var hiz_tex: texture_2d<f32>;

const CLUSTER_FLAG_DYNAMIC: u32 = 1u;
const CLUSTER_FLAG_HAS_VOL: u32 = 2u;
const CLUSTER_FLAG_SUBDIVIDED: u32 = 8u;
const CLUSTER_FLAG_TREE_LOD: u32 = 64u;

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
        // If requested LOD isn't resident yet, fall back to finest resident ancestor.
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
var<workgroup> wg_vis_bits: array<u32, 256>;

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

    // Inflate AABB slightly if splat_scale_mult > 1.0 so scaled splats never clip.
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

    // Generous NDC margin (1.15) matches project_splats frustum bounds without false edge clipping.
    if (ndc_max.x < -1.15 || ndc_min.x > 1.15 || ndc_max.y < -1.15 || ndc_min.y > 1.15) {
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

    // Pad footprint by ±0.75 Hi-Z texel so sub-pixel temporal jitter never causes boundary oscillation.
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

    // Guarantee <= 2x2 texel footprint even across mip texel boundaries (100% conservative!)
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

// Pass 1: Evaluate clusters (Phase 1 = Frustum + vis_prev; Phase 2 = Conservative Hi-Z + vis_curr update)
@compute @workgroup_size(256)
fn cs_cluster_cull_eval(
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

    let lid = lid_v.x;
    let cid = wg_id.x * 256u + lid;
    var keep_bit = 0u;
    var vis_next_bit = 0u;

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
        let inst_base_active = inst_valid && ((inst.entity_id_flags.z & 1u) != 0u);

        if (phase == 0u) {
            let prev_word = vis_prev[cid >> 5u];
            let was_vis = ((prev_word >> (cid & 31u)) & 1u) != 0u;
            let cut_pass = inst_base_active && eval_cluster_tree_cut(
                c,
                inst,
                is_subdivided,
                is_tree_lod,
                was_vis && !force_all_p1,
                tree_lod_enabled,
                forced_lod_plus1,
            );
            var eval_word = 0u;
            if (cut_pass && count > 0u) {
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
                        | (lod_fp16 << 16u);
                    keep_bit = select(0u, 1u, p1_keep);
                }
            }
            cluster_eval[cid] = eval_word;
        } else {
            // Phase 2: Test frustum-visible clusters against current-frame Hi-Z pyramid
            let prev_eval = cluster_eval[cid];
            let was_p1 = (prev_eval & 1u) != 0u;
            let was_p2_cand = (prev_eval & 2u) != 0u;
            let bypass_hiz = (prev_eval & 8u) != 0u;
            var new_eval = prev_eval & (~4u);

            if (was_p1 || was_p2_cand) {
                var hiz_vis = true;
                if (!bypass_hiz && inst_base_active) {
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
                vis_next_bit = select(0u, 1u, hiz_vis);
            }
            cluster_eval[cid] = new_eval;
        }
    }

    // Lock-free deterministic bitset pack into `vis_curr` during Phase 2
    if (phase == 1u && !freeze_vis) {
        wg_vis_bits[lid] = vis_next_bit;
        workgroupBarrier();
        if (lid < 8u) {
            var packed = 0u;
            let base = lid * 32u;
            for (var b = 0u; b < 32u; b = b + 1u) {
                packed = packed | (wg_vis_bits[base + b] << b);
            }
            let word_idx = wg_id.x * 8u + lid;
            if (word_idx < arrayLength(&vis_curr)) {
                vis_curr[word_idx] = packed;
            }
        }
    }

    // Workgroup-local sum of `keep_bit` -> `wg_counts[wg_id.x]`
    wg_scan[lid] = keep_bit;
    workgroupBarrier();
    var offset = 1u;
    for (var d = 128u; d > 0u; d = d >> 1u) {
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_scan[bi] = wg_scan[bi] + wg_scan[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }
    if (lid == 0u) {
        wg_counts[wg_id.x] = wg_scan[255];
    }
}

// Pass 2: Single-workgroup spine scan over `wg_counts[0..num_wgs)` (<= 65 wgs for 4.2M splats = 1 iter!)
@compute @workgroup_size(256)
fn cs_cluster_scan_spine(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let num_wgs = cfg.counts_flags.y;
    let phase = cfg.counts_flags.z;
    let num_iters = (num_wgs + 255u) / 256u;

    var running = 0u;
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let idx = it * 256u + lid;
        wg_scan[lid] = select(0u, wg_counts[idx], idx < num_wgs);
        workgroupBarrier();

        var offset = 1u;
        for (var d = 128u; d > 0u; d = d >> 1u) {
            if (lid < d) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                wg_scan[bi] = wg_scan[bi] + wg_scan[ai];
            }
            offset = offset << 1u;
            workgroupBarrier();
        }
        let iter_total = wg_scan[255];
        workgroupBarrier();
        if (lid == 0u) {
            wg_scan[255] = 0u;
        }
        workgroupBarrier();
        for (var d = 1u; d < 256u; d = d << 1u) {
            offset = offset >> 1u;
            if (lid < d) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                let t = wg_scan[ai];
                wg_scan[ai] = wg_scan[bi];
                wg_scan[bi] = wg_scan[bi] + t;
            }
            workgroupBarrier();
        }
        if (idx < num_wgs) {
            wg_counts[idx] = wg_scan[lid] + running;
        }
        running = running + iter_total;
        workgroupBarrier();
    }

    if (lid == 0u) {
        let max_vis = arrayLength(&vis_clusters);
        if (phase == 0u) {
            let p1 = min(running, max_vis);
            cull_meta.p1_dispatch = vec4<u32>(p1, 1u, 1u, 0u);
            cull_meta.p2_dispatch = vec4<u32>(0u, 1u, 1u, 0u);
            cull_meta.total_dispatch = vec4<u32>(p1, 1u, 1u, 0u);
            cull_meta.counts = vec4<u32>(p1, 0u, p1, 0u);
        } else {
            let p1 = cull_meta.counts.x;
            let p2_avail = select(0u, max_vis - p1, max_vis > p1);
            let p2 = min(running, p2_avail);
            let tot = p1 + p2;
            cull_meta.p2_dispatch = vec4<u32>(p2, 1u, 1u, 0u);
            cull_meta.total_dispatch = vec4<u32>(tot, 1u, 1u, 0u);
            cull_meta.counts = vec4<u32>(p1, p2, tot, 0u);
        }
    }
}

// Pass 3: Deterministic Blelloch scatter of surviving `SplatClusterGpu` (with `lod_budget` stamped!)
@compute @workgroup_size(256)
fn cs_cluster_scatter(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let cluster_count = cfg.counts_flags.x;
    let phase = cfg.counts_flags.z;
    let lid = lid_v.x;
    let cid = wg_id.x * 256u + lid;

    var keep = 0u;
    var eval_word = 0u;
    if (cid < cluster_count) {
        eval_word = cluster_eval[cid];
        keep = select(
            select(0u, 1u, (eval_word & 1u) != 0u),
            select(0u, 1u, (eval_word & 4u) != 0u),
            phase == 1u
        );
    }

    wg_scan[lid] = keep;
    workgroupBarrier();
    var offset = 1u;
    for (var d = 128u; d > 0u; d = d >> 1u) {
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_scan[bi] = wg_scan[bi] + wg_scan[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }
    if (lid == 0u) {
        wg_scan[255] = 0u;
    }
    workgroupBarrier();
    for (var d = 1u; d < 256u; d = d << 1u) {
        offset = offset >> 1u;
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            let t = wg_scan[ai];
            wg_scan[ai] = wg_scan[bi];
            wg_scan[bi] = wg_scan[bi] + t;
        }
        workgroupBarrier();
    }

    if (keep == 1u) {
        let base_out = select(0u, cull_meta.counts.x, phase == 1u);
        let dst = base_out + wg_counts[wg_id.x] + wg_scan[lid];
        if (dst < arrayLength(&vis_clusters)) {
            var c = clusters[cid];
            c.lod_budget = f32(eval_word >> 16u) / 128.0;
            // Clear `parent_sphere` in `vis_clusters` so `project_splats_clustered` reads clean default fade (1.0, off).
            c.parent_sphere = vec4<f32>(1.0, 0.0, 0.0, 0.0);
            vis_clusters[dst] = c;
        }
    }
}
