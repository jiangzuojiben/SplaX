// GPU-Driven Two-Level Culling Stage 0: Per-Instance Frustum + Sub-Pixel Coarse Culling
// with 4-Bucket Front-to-Back Distance-Prioritized Blelloch Compaction.
//
// Strictly <= 5/8 WebGPU Core storage buffers.
// Output `surviving_insts[0]` is a 32-byte header whose first 12 bytes are exact
// `DispatchWorkgroupsIndirect` arguments `[cand_wgs, 1, 1]` for `cluster_cull_indirect.wgsl`,
// followed by compacted `SurvivingInstance` entries at `[1 ..= surviving_inst_count]`
// ordered front-to-back across 4 distance buckets so foreground instances ALWAYS claim
// `vis_clusters` first AND maximize Hardware Early-Z rejection!

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>, // x = is_ortho, y = near, z = far, w = pixel_snap
};

struct InstanceCullUniform {
    // x = inst_desc_count, y = num_wgs, z = max_surviving_insts, w = max_cand_clusters
    counts_flags: vec4<u32>,
    // x = splat_scale_mult, y = subpixel_px_thresh, z = global_lod_bias, w = bitcast(lod_hlod_flags)
    // lod_hlod_flags: bit0 = lod_enabled, bit1 = hlod_enabled, bits2..4 = forced_lod_plus1
    params: vec4<f32>,
};

struct InstanceCullDesc {
    aabb_min: vec3<f32>,
    max_scale: f32,
    aabb_max: vec3<f32>,
    flags: u32,
    chunk_list_offset: u32,
    chunk_count: u32,
    inst_local_rank: u32,
    instance_idx: u32,
    lod_min_thresh: f32,
    lod_max_thresh: f32,
    lod_fade_width: f32,
    lod_meta: u32,
};

struct GpuInstance {
    model: mat4x4<f32>,
    entity_id_flags: vec4<u32>,
    tint_material: vec4<f32>,
};

struct WgBucketSums {
    inst_cnt: vec4<u32>,
    clust_cnt: vec4<u32>,
};

struct SurvivingInstance {
    // Header (index 0):
    //   prefix_start      = cand_wgs (dispatch_x, clamped <= 65535)
    //   prefix_end        = 1u (dispatch_y)
    //   chunk_list_offset = 1u (dispatch_z)
    //   inst_local_rank   = surviving_inst_count
    //   flags             = total_cand_clusters
    //   instance_idx      = 0u
    // Payload (index 1..=surviving_inst_count):
    //   prefix_start      = inclusive candidate cluster start
    //   prefix_end        = exclusive candidate cluster end (prefix_start + chunk_count)
    //   chunk_list_offset = base offset into source_chunk_base_cids (or first_cid if !CID_LIST)
    //   inst_local_rank   = rank k inside instanced source (0 if !CID_LIST)
    //   flags             = InstanceCullDesc.flags
    //   instance_idx      = InstanceCullDesc.instance_idx
    prefix_start: u32,
    prefix_end: u32,
    chunk_list_offset: u32,
    inst_local_rank: u32,
    flags: u32,
    instance_idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> cfg: InstanceCullUniform;
// 5/8 WebGPU Core storage buffers:
@group(0) @binding(2) var<storage, read> inst_descs: array<InstanceCullDesc>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read_write> inst_eval: array<u32>;
@group(0) @binding(5) var<storage, read_write> inst_wg_sums: array<WgBucketSums>;
@group(0) @binding(6) var<storage, read_write> surviving_insts: array<SurvivingInstance>;

const INST_CULL_FLAG_DYNAMIC: u32 = 1u;
const INST_CULL_FLAG_HAS_VOL: u32 = 4u;
const INST_CULL_FLAG_LOD_RANGE: u32 = 8u;
const INST_CULL_FLAG_DISTANCE_RANGE: u32 = 16u;
const INST_CULL_FLAG_HLOD_PROXY: u32 = 32u;
const INST_CULL_FLAG_HLOD_SOURCE: u32 = 64u;

var<workgroup> wg_scan_inst: array<vec4<u32>, 256>;
var<workgroup> wg_scan_clust: array<vec4<u32>, 256>;

fn bucket_mask(b: u32, v: u32) -> vec4<u32> {
    return vec4<u32>(
        select(0u, v, b == 0u),
        select(0u, v, b == 1u),
        select(0u, v, b == 2u),
        select(0u, v, b == 3u)
    );
}

fn bucket_get(v: vec4<u32>, b: u32) -> u32 {
    if (b == 0u) {
        return v.x;
    } else if (b == 1u) {
        return v.y;
    } else if (b == 2u) {
        return v.z;
    }
    return v.w;
}

// Evaluate entity-level LOD screen-height / distance range + HLOD switch.
// Returns `vec2<u32>(pass_0_or_1, fade_packed_12b)`.
fn eval_instance_lod_hlod(
    d: InstanceCullDesc,
    inst_scale: f32,
    safe_min_d: f32,
) -> vec2<u32> {
    let has_lod = (d.flags & INST_CULL_FLAG_LOD_RANGE) != 0u;
    let has_dist = (d.flags & INST_CULL_FLAG_DISTANCE_RANGE) != 0u;
    if (!has_lod && !has_dist) {
        return vec2<u32>(1u, 0u);
    }

    let cfg_flags = bitcast<u32>(cfg.params.w);
    let lod_enabled = (cfg_flags & 1u) != 0u;
    let hlod_enabled = (cfg_flags & 2u) != 0u;
    let forced_lod_plus1 = (cfg_flags >> 2u) & 7u;
    let is_hlod_proxy = (d.flags & INST_CULL_FLAG_HLOD_PROXY) != 0u;
    let is_hlod_source = (d.flags & INST_CULL_FLAG_HLOD_SOURCE) != 0u;

    if (is_hlod_proxy && !hlod_enabled) {
        return vec2<u32>(0u, 0u);
    }

    let lod_lvl = d.lod_meta & 0xFu;
    let fade_mode = (d.lod_meta >> 4u) & 3u;
    let local_bias = max(f32((d.lod_meta >> 9u) & 0xFFu) * (1.0 / 64.0), 0.1);
    let global_bias = max(cfg.params.z, 0.1);
    let fw = max(d.lod_fade_width, 0.0);

    if (has_dist) {
        // World-distance range (used by distance-mode LodGroupComp & HLOD Proxy/Source switching).
        let eff_d = safe_min_d / (global_bias * local_bias);
        let d_min = d.lod_min_thresh;
        let d_max = select(d.lod_max_thresh, 1e30, is_hlod_source && !hlod_enabled);
        let lo_bound = max(d_min - fw, 0.0);
        let hi_bound = select(d_max + fw, 1e30, d_max > 1e20);
        if (eff_d < lo_bound || eff_d >= hi_bound) {
            return vec2<u32>(0u, 0u);
        }
        if (fade_mode != 0u && fw > 1e-4) {
            if (d_min > 0.0 && eff_d < d_min) {
                let a = clamp((eff_d - lo_bound) / fw, 0.0, 1.0);
                let a8 = u32(round(a * 255.0)) & 0xFFu;
                return vec2<u32>(1u, a8 | (fade_mode << 8u) | (1u << 10u) | (1u << 11u));
            }
            if (d_max < 1e20 && eff_d > d_max) {
                let a = clamp((hi_bound - eff_d) / fw, 0.0, 1.0);
                let a8 = u32(round(a * 255.0)) & 0xFFu;
                return vec2<u32>(1u, a8 | (fade_mode << 8u) | (1u << 11u));
            }
        }
        return vec2<u32>(1u, 0u);
    }

    // Screen-height LOD range (Phase 2 `LodGroupComp`).
    if (!lod_enabled) {
        return vec2<u32>(select(0u, 1u, lod_lvl == 0u), 0u);
    }
    if (forced_lod_plus1 != 0u) {
        let target_lod = forced_lod_plus1 - 1u;
        return vec2<u32>(select(0u, 1u, lod_lvl == target_lod), 0u);
    }
    let is_ortho = cam.params.x > 0.5;
    let vh = max(cam.viewport_focal.y, 1.0);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let world_r = 0.5 * length(d.aabb_max - d.aabb_min) * inst_scale;
    let screen_h = select(
        (2.0 * world_r * fy) / (max(safe_min_d, 1e-4) * vh),
        (2.0 * world_r * fy) / vh,
        is_ortho
    ) * global_bias * local_bias;

    let lo = max(d.lod_min_thresh - fw, 0.0);
    let hi = select(d.lod_max_thresh + fw, 1e30, d.lod_max_thresh > 1e20);
    if (screen_h < lo || screen_h >= hi) {
        return vec2<u32>(0u, 0u);
    }
    if (fade_mode != 0u && fw > 1e-4) {
        if (d.lod_min_thresh > 0.0 && screen_h < d.lod_min_thresh) {
            let a = clamp((screen_h - lo) / fw, 0.0, 1.0);
            let a8 = u32(round(a * 255.0)) & 0xFFu;
            return vec2<u32>(1u, a8 | (fade_mode << 8u) | (1u << 11u));
        }
        if (d.lod_max_thresh < 1e20 && screen_h > d.lod_max_thresh) {
            let a = clamp((hi - screen_h) / fw, 0.0, 1.0);
            let a8 = u32(round(a * 255.0)) & 0xFFu;
            return vec2<u32>(1u, a8 | (fade_mode << 8u) | (1u << 10u) | (1u << 11u));
        }
    }
    return vec2<u32>(1u, 0u);
}

// Returns `vec3<u32>(visible_0_or_1, distance_bucket_0_to_3, fade_packed_12b)`.
fn test_instance_visible(d: InstanceCullDesc, inst: GpuInstance) -> vec3<u32> {
    let is_world_live = (inst.entity_id_flags.z & 2u) != 0u;
    let is_ortho = cam.params.x > 0.5;
    let near = cam.params.y;
    let far = cam.params.z;

    let extra_scale = max(cfg.params.x - 1.0, 0.0) * 3.0 * d.max_scale;
    let bmin = d.aabb_min - vec3<f32>(extra_scale);
    let bmax = d.aabb_max + vec3<f32>(extra_scale);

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
        let depth = -vp.z;
        min_d = min(min_d, depth);
        max_d = max(max_d, depth);

        if (!is_ortho && depth <= near * 1.02) {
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
        return vec3<u32>(0u, 0u, 0u);
    }
    var inst_scale = 1.0;
    if (!is_world_live) {
        inst_scale = max(
            length(inst.model[0].xyz),
            max(length(inst.model[1].xyz), length(inst.model[2].xyz))
        );
    }
    if (any_behind_near) {
        let lod_res = eval_instance_lod_hlod(d, inst_scale, near);
        return vec3<u32>(lod_res.x, 0u, lod_res.y);
    }
    // Tight 1.04 NDC guardband (AABBs are already 3-sigma inflated) avoids pulling in kilometers of offscreen horizon!
    if (ndc_max.x < -1.04 || ndc_min.x > 1.04 || ndc_max.y < -1.04 || ndc_min.y > 1.04) {
        return vec3<u32>(0u, 0u, 0u);
    }

    let safe_min_d = max(min_d, near);
    let lod_res = eval_instance_lod_hlod(d, inst_scale, safe_min_d);
    if (lod_res.x == 0u) {
        return vec3<u32>(0u, 0u, 0u);
    }

    // Strictly conservative sub-pixel reject: `d.max_scale >= c.max_scale` and `min_d <= c.min_d`.
    if ((d.flags & INST_CULL_FLAG_HAS_VOL) == 0u) {
        let world_r = d.max_scale * inst_scale * max(cfg.params.x, 1.0);
        let f_max = max(cam.viewport_focal.z, cam.viewport_focal.w);
        let max_px_r = select(
            world_r * f_max / max(safe_min_d, 1e-4),
            world_r * f_max,
            is_ortho
        );
        if (max_px_r < cfg.params.y) {
            return vec3<u32>(0u, 0u, 0u);
        }
    }

    // 4-band front-to-back distance priority:
    //   0: < 140m (foreground) | 1: 140..380m (midground) | 2: 380..900m (far) | 3: >= 900m (horizon)
    var bucket = 3u;
    if (safe_min_d < 140.0) {
        bucket = 0u;
    } else if (safe_min_d < 380.0) {
        bucket = 1u;
    } else if (safe_min_d < 900.0) {
        bucket = 2u;
    }
    return vec3<u32>(1u, bucket, lod_res.y);
}

// Pass 0A: Evaluate per-instance frustum + sub-pixel visibility -> 4-bucket workgroup sums.
@compute @workgroup_size(256)
fn cs_instance_cull_eval(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let desc_count = cfg.counts_flags.x;
    let lid = lid_v.x;
    let iid = wg_id.x * 256u + lid;
    var vis_inst_v = vec4<u32>(0u);
    var vis_clust_v = vec4<u32>(0u);

    if (iid < desc_count) {
        let d = inst_descs[iid];
        var eval_word = 0u;
        if (d.chunk_count > 0u) {
            let inst_len = arrayLength(&instances);
            let inst_valid = d.instance_idx < inst_len;
            let inst = instances[select(0u, d.instance_idx, inst_valid)];
            let inst_active = inst_valid && ((inst.entity_id_flags.z & 1u) != 0u);
            if (inst_active) {
                let is_dyn = (d.flags & INST_CULL_FLAG_DYNAMIC) != 0u;
                var res = vec3<u32>(1u, 0u, 0u);
                if (!is_dyn) {
                    res = test_instance_visible(d, inst);
                }
                if (res.x != 0u) {
                    let b = res.y & 3u;
                    let c_cnt = min(d.chunk_count, 0x3FFFFu);
                    let fade_12 = res.z & 0xFFFu;
                    eval_word = c_cnt | (b << 18u) | (fade_12 << 20u);
                    vis_inst_v = bucket_mask(b, 1u);
                    vis_clust_v = bucket_mask(b, c_cnt);
                }
            }
        }
        inst_eval[iid] = eval_word;
    }

    wg_scan_inst[lid] = vis_inst_v;
    wg_scan_clust[lid] = vis_clust_v;
    workgroupBarrier();
    var offset = 1u;
    for (var d_step = 128u; d_step > 0u; d_step = d_step >> 1u) {
        if (lid < d_step) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_scan_inst[bi] = wg_scan_inst[bi] + wg_scan_inst[ai];
            wg_scan_clust[bi] = wg_scan_clust[bi] + wg_scan_clust[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }
    if (lid == 0u) {
        inst_wg_sums[wg_id.x] = WgBucketSums(wg_scan_inst[255], wg_scan_clust[255]);
    }
}

// Pass 0B: Single-workgroup 4-bucket exclusive prefix sum + global bucket base offsets
// + indirect dispatch header written to `surviving_insts[0]`.
@compute @workgroup_size(256)
fn cs_instance_cull_spine(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let num_wgs = cfg.counts_flags.y;
    let num_iters = (num_wgs + 255u) / 256u;

    var run_inst = vec4<u32>(0u);
    var run_clust = vec4<u32>(0u);
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let idx = it * 256u + lid;
        let has = idx < num_wgs;
        var v = WgBucketSums(vec4<u32>(0u), vec4<u32>(0u));
        if (has) {
            v = inst_wg_sums[idx];
        }
        wg_scan_inst[lid] = v.inst_cnt;
        wg_scan_clust[lid] = v.clust_cnt;
        workgroupBarrier();

        var offset = 1u;
        for (var d_step = 128u; d_step > 0u; d_step = d_step >> 1u) {
            if (lid < d_step) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                wg_scan_inst[bi] = wg_scan_inst[bi] + wg_scan_inst[ai];
                wg_scan_clust[bi] = wg_scan_clust[bi] + wg_scan_clust[ai];
            }
            offset = offset << 1u;
            workgroupBarrier();
        }
        let iter_inst = wg_scan_inst[255];
        let iter_clust = wg_scan_clust[255];
        workgroupBarrier();
        if (lid == 0u) {
            wg_scan_inst[255] = vec4<u32>(0u);
            wg_scan_clust[255] = vec4<u32>(0u);
        }
        workgroupBarrier();
        for (var d_step = 1u; d_step < 256u; d_step = d_step << 1u) {
            offset = offset >> 1u;
            if (lid < d_step) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                let ti = wg_scan_inst[ai];
                wg_scan_inst[ai] = wg_scan_inst[bi];
                wg_scan_inst[bi] = wg_scan_inst[bi] + ti;
                let tc = wg_scan_clust[ai];
                wg_scan_clust[ai] = wg_scan_clust[bi];
                wg_scan_clust[bi] = wg_scan_clust[bi] + tc;
            }
            workgroupBarrier();
        }
        if (has) {
            inst_wg_sums[idx] = WgBucketSums(
                wg_scan_inst[lid] + run_inst,
                wg_scan_clust[lid] + run_clust
            );
        }
        run_inst = run_inst + iter_inst;
        run_clust = run_clust + iter_clust;
        workgroupBarrier();
    }

    if (lid == 0u) {
        let b_inst_base = vec4<u32>(
            0u,
            run_inst.x,
            run_inst.x + run_inst.y,
            run_inst.x + run_inst.y + run_inst.z
        );
        let b_clust_base = vec4<u32>(
            0u,
            run_clust.x,
            run_clust.x + run_clust.y,
            run_clust.x + run_clust.y + run_clust.z
        );
        // Trailing slot `num_wgs` stores global bucket base offsets for `cs_instance_cull_scatter`.
        inst_wg_sums[num_wgs] = WgBucketSums(b_inst_base, b_clust_base);

        let tot_inst = run_inst.x + run_inst.y + run_inst.z + run_inst.w;
        let tot_clust = run_clust.x + run_clust.y + run_clust.z + run_clust.w;
        let max_surv = cfg.counts_flags.z;
        let max_cand = cfg.counts_flags.w;
        let surv_n = min(tot_inst, max_surv);
        let cand_n = min(tot_clust, max_cand);
        let cand_wgs = select(0u, min((cand_n + 255u) / 256u, 65535u), cand_n > 0u && surv_n > 0u);
        surviving_insts[0] = SurvivingInstance(
            cand_wgs,
            1u,
            1u,
            surv_n,
            cand_n,
            0u,
            0u,
            0u,
        );
    }
}

// Pass 0C: Deterministic front-to-back 4-bucket Blelloch scatter of surviving instances.
@compute @workgroup_size(256)
fn cs_instance_cull_scatter(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let desc_count = cfg.counts_flags.x;
    let num_wgs = cfg.counts_flags.y;
    let max_surv = cfg.counts_flags.z;
    let lid = lid_v.x;
    let iid = wg_id.x * 256u + lid;

    var c_cnt = 0u;
    var bucket = 0u;
    var fade_12 = 0u;
    if (iid < desc_count) {
        let ev = inst_eval[iid];
        c_cnt = ev & 0x3FFFFu;
        bucket = (ev >> 18u) & 3u;
        fade_12 = (ev >> 20u) & 0xFFFu;
    }
    let is_vis = c_cnt > 0u;

    wg_scan_inst[lid] = select(vec4<u32>(0u), bucket_mask(bucket, 1u), is_vis);
    wg_scan_clust[lid] = select(vec4<u32>(0u), bucket_mask(bucket, c_cnt), is_vis);
    workgroupBarrier();
    var offset = 1u;
    for (var d_step = 128u; d_step > 0u; d_step = d_step >> 1u) {
        if (lid < d_step) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_scan_inst[bi] = wg_scan_inst[bi] + wg_scan_inst[ai];
            wg_scan_clust[bi] = wg_scan_clust[bi] + wg_scan_clust[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }
    if (lid == 0u) {
        wg_scan_inst[255] = vec4<u32>(0u);
        wg_scan_clust[255] = vec4<u32>(0u);
    }
    workgroupBarrier();
    for (var d_step = 1u; d_step < 256u; d_step = d_step << 1u) {
        offset = offset >> 1u;
        if (lid < d_step) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            let ti = wg_scan_inst[ai];
            wg_scan_inst[ai] = wg_scan_inst[bi];
            wg_scan_inst[bi] = wg_scan_inst[bi] + ti;
            let tc = wg_scan_clust[ai];
            wg_scan_clust[ai] = wg_scan_clust[bi];
            wg_scan_clust[bi] = wg_scan_clust[bi] + tc;
        }
        workgroupBarrier();
    }

    if (is_vis && iid < desc_count) {
        let wg_base = inst_wg_sums[wg_id.x];
        let global_base = inst_wg_sums[num_wgs];
        let slot = bucket_get(global_base.inst_cnt, bucket)
            + bucket_get(wg_base.inst_cnt, bucket)
            + bucket_get(wg_scan_inst[lid], bucket);
        let p_start = bucket_get(global_base.clust_cnt, bucket)
            + bucket_get(wg_base.clust_cnt, bucket)
            + bucket_get(wg_scan_clust[lid], bucket);
        let p_end = p_start + c_cnt;
        if (slot < max_surv && (1u + slot) < arrayLength(&surviving_insts)) {
            let d = inst_descs[iid];
            surviving_insts[1u + slot] = SurvivingInstance(
                p_start,
                p_end,
                d.chunk_list_offset,
                d.inst_local_rank,
                d.flags,
                d.instance_idx,
                fade_12,
                0u,
            );
        }
    }
}
