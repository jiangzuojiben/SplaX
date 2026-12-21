// GPU-Driven Two-Level Culling Stage 1B: Indirect Spine Scan + Deterministic Blelloch Scatter
// (strictly 6/8 WebGPU Core storage buffers; reads `(eval_word, cid)` from `cluster_eval` without binary search!).

struct ClusterCullUniform {
    counts_flags: vec4<u32>,
    hiz_dims: vec4<u32>,
    params: vec4<f32>,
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

@group(0) @binding(0) var<uniform> cfg: ClusterCullUniform;
// 6/8 WebGPU Core storage buffers:
@group(0) @binding(1) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(2) var<storage, read> cluster_eval: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> wg_counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> vis_clusters: array<SplatClusterGpu>;
@group(0) @binding(5) var<storage, read_write> cull_meta: CullMetaDispatch;
@group(0) @binding(6) var<storage, read> surviving_insts: array<SurvivingInstance>;

var<workgroup> wg_scan: array<u32, 256>;

// Pass 2 (Indirect): Single-workgroup spine scan over `wg_counts[0..cand_wgs)`.
// Always runs with `(1, 1, 1)` so `cand_wgs == 0` cleanly zeroes `cull_meta`!
@compute @workgroup_size(256)
fn cs_cluster_scan_spine_indirect(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let phase = cfg.counts_flags.z;
    let cand_wgs = min(surviving_insts[0].prefix_start, arrayLength(&wg_counts));
    let num_iters = (cand_wgs + 255u) / 256u;

    var running = 0u;
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let idx = it * 256u + lid;
        wg_scan[lid] = select(0u, wg_counts[idx], idx < cand_wgs);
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
        let iter_total = wg_scan[255];
        workgroupBarrier();
        if (lid == 0u) {
            wg_scan[255] = 0u;
        }
        workgroupBarrier();
        for (var d_step = 1u; d_step < 256u; d_step = d_step << 1u) {
            offset = offset >> 1u;
            if (lid < d_step) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                let t = wg_scan[ai];
                wg_scan[ai] = wg_scan[bi];
                wg_scan[bi] = wg_scan[bi] + t;
            }
            workgroupBarrier();
        }
        if (idx < cand_wgs) {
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

// Pass 3 (Indirect): Deterministic Blelloch scatter of surviving `SplatClusterGpu` with stamped `lod_budget`.
@compute @workgroup_size(256)
fn cs_cluster_scatter_indirect(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let cluster_count = cfg.counts_flags.x;
    let phase = cfg.counts_flags.z;
    let total_cand = surviving_insts[0].flags;
    let lid = lid_v.x;
    let tid = wg_id.x * 256u + lid;

    var keep = 0u;
    var eval_word = 0u;
    var cid = 0xFFFFFFFFu;
    if (tid < total_cand && tid < arrayLength(&cluster_eval)) {
        let ev = cluster_eval[tid];
        eval_word = ev.x;
        cid = ev.y;
        keep = select(
            select(0u, 1u, (eval_word & 1u) != 0u),
            select(0u, 1u, (eval_word & 4u) != 0u),
            phase == 1u
        );
    }

    wg_scan[lid] = keep;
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
    if (lid == 0u) {
        wg_scan[255] = 0u;
    }
    workgroupBarrier();
    for (var d_step = 1u; d_step < 256u; d_step = d_step << 1u) {
        offset = offset >> 1u;
        if (lid < d_step) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            let t = wg_scan[ai];
            wg_scan[ai] = wg_scan[bi];
            wg_scan[bi] = wg_scan[bi] + t;
        }
        workgroupBarrier();
    }

    if (keep != 0u && cid < cluster_count) {
        let base_out = select(0u, cull_meta.counts.x, phase == 1u);
        let dst_idx = base_out + wg_counts[wg_id.x] + wg_scan[lid];
        if (dst_idx < arrayLength(&vis_clusters)) {
            var c = clusters[cid];
            c.lod_budget = f32(eval_word >> 16u) * (1.0 / 128.0);
            let fade_12 = (eval_word >> 4u) & 0xFFFu;
            if ((fade_12 & 0x800u) != 0u) {
                let fade_a = f32(fade_12 & 0xFFu) * (1.0 / 255.0);
                let fade_mode = f32((fade_12 >> 8u) & 3u);
                let fade_sign = f32((fade_12 >> 10u) & 1u);
                c.parent_sphere = vec4<f32>(fade_a, fade_mode, fade_sign, 1.0);
            } else {
                c.parent_sphere = vec4<f32>(1.0, 0.0, 0.0, 0.0);
            }
            vis_clusters[dst_idx] = c;
        }
    }
}
