// Pure WebGPU Core 3-Level Exclusive Prefix Sum for `engine-fit` dynamic tile-pair allocation.
// Supports arbitrary projected-splat counts via 2D workgroup dispatch (`wg_x <= 65535`), ZERO CPU sync!

const BLOCK_SIZE: u32 = 256u;
const MAX_DISPATCH_X: u32 = 65535u;

struct ScanUniform {
    // [count, num_blocks, num_l2, pair_cap]
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> scan_u: ScanUniform;
@group(0) @binding(1) var<storage, read_write> scan_data: array<u32>;
@group(0) @binding(2) var<storage, read_write> scan_block_sums: array<u32>;
@group(0) @binding(3) var<storage, read_write> scan_l2_sums: array<u32>;
@group(0) @binding(4) var<storage, read_write> scan_meta: array<u32>;
@group(0) @binding(5) var<storage, read_write> scan_indirect: array<u32>;

var<workgroup> wg_s: array<u32, 256>;

fn linear_wg_id(wg_id: vec3<u32>, num_wgs: vec3<u32>) -> u32 {
    return wg_id.y * num_wgs.x + wg_id.x;
}

fn write_2d_indirect(slot_u32: u32, total_wgs: u32) {
    if (total_wgs == 0u) {
        scan_indirect[slot_u32 + 0u] = 0u;
        scan_indirect[slot_u32 + 1u] = 1u;
        scan_indirect[slot_u32 + 2u] = 1u;
        scan_indirect[slot_u32 + 3u] = 0u;
    } else if (total_wgs <= MAX_DISPATCH_X) {
        scan_indirect[slot_u32 + 0u] = total_wgs;
        scan_indirect[slot_u32 + 1u] = 1u;
        scan_indirect[slot_u32 + 2u] = 1u;
        scan_indirect[slot_u32 + 3u] = 0u;
    } else {
        let wg_x = MAX_DISPATCH_X;
        let wg_y = (total_wgs + wg_x - 1u) / wg_x;
        scan_indirect[slot_u32 + 0u] = wg_x;
        scan_indirect[slot_u32 + 1u] = wg_y;
        scan_indirect[slot_u32 + 2u] = 1u;
        scan_indirect[slot_u32 + 3u] = 0u;
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_scan_blocks(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let blk = linear_wg_id(wg_id, num_wgs);
    if (blk >= scan_u.dims.y) {
        return;
    }
    let lid = lid_v.x;
    let gid = blk * BLOCK_SIZE + lid;
    wg_s[lid] = select(0u, scan_data[gid], gid < scan_u.dims.x);
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d = d >> 1u) {
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_s[bi] = wg_s[bi] + wg_s[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }
    if (lid == 0u) {
        scan_block_sums[blk] = wg_s[255];
        wg_s[255] = 0u;
    }
    workgroupBarrier();
    for (var d = 1u; d < 256u; d = d << 1u) {
        offset = offset >> 1u;
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            let t = wg_s[ai];
            wg_s[ai] = wg_s[bi];
            wg_s[bi] = wg_s[bi] + t;
        }
        workgroupBarrier();
    }
    if (gid < scan_u.dims.x) {
        scan_data[gid] = wg_s[lid];
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_scan_l2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let l2 = linear_wg_id(wg_id, num_wgs);
    if (l2 >= scan_u.dims.z) {
        return;
    }
    let lid = lid_v.x;
    let gid = l2 * BLOCK_SIZE + lid;
    wg_s[lid] = select(0u, scan_block_sums[gid], gid < scan_u.dims.y);
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d = d >> 1u) {
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_s[bi] = wg_s[bi] + wg_s[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }
    if (lid == 0u) {
        scan_l2_sums[l2] = wg_s[255];
        wg_s[255] = 0u;
    }
    workgroupBarrier();
    for (var d = 1u; d < 256u; d = d << 1u) {
        offset = offset >> 1u;
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            let t = wg_s[ai];
            wg_s[ai] = wg_s[bi];
            wg_s[bi] = wg_s[bi] + t;
        }
        workgroupBarrier();
    }
    if (gid < scan_u.dims.y) {
        scan_block_sums[gid] = wg_s[lid];
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_scan_spine(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let num_l2 = scan_u.dims.z;
    let num_iters = (num_l2 + 255u) / 256u;
    var running = 0u;
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let idx = it * 256u + lid;
        wg_s[lid] = select(0u, scan_l2_sums[idx], idx < num_l2);
        workgroupBarrier();

        var offset = 1u;
        for (var d = 128u; d > 0u; d = d >> 1u) {
            if (lid < d) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                wg_s[bi] = wg_s[bi] + wg_s[ai];
            }
            offset = offset << 1u;
            workgroupBarrier();
        }
        let iter_tot = wg_s[255];
        workgroupBarrier();
        if (lid == 0u) {
            wg_s[255] = 0u;
        }
        workgroupBarrier();
        for (var d = 1u; d < 256u; d = d << 1u) {
            offset = offset >> 1u;
            if (lid < d) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                let t = wg_s[ai];
                wg_s[ai] = wg_s[bi];
                wg_s[bi] = wg_s[bi] + t;
            }
            workgroupBarrier();
        }
        if (idx < num_l2) {
            scan_l2_sums[idx] = wg_s[lid] + running;
        }
        running = running + iter_tot;
        workgroupBarrier();
    }

    if (lid == 0u) {
        let pair_cap = scan_u.dims.w;
        let clamped_pairs = min(running, pair_cap);
        let num_sort_blocks = (clamped_pairs + 255u) / 256u;
        let hist_len = 256u * num_sort_blocks;
        let num_chunks = (hist_len + 255u) / 256u;
        let num_l2_hist = (num_chunks + 255u) / 256u;
        let overflow = select(0u, running - pair_cap, running > pair_cap);

        scan_meta[0] = clamped_pairs;
        scan_meta[1] = running;
        scan_meta[2] = num_sort_blocks;
        scan_meta[3] = hist_len;
        scan_meta[4] = num_chunks;
        scan_meta[5] = num_l2_hist;
        scan_meta[6] = pair_cap;
        scan_meta[7] = overflow;

        write_2d_indirect(0u, num_sort_blocks);
        write_2d_indirect(4u, num_chunks);
        write_2d_indirect(8u, num_l2_hist);
        write_2d_indirect(12u, select(0u, 1u, num_sort_blocks > 0u));
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_scan_add_l2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let l2 = linear_wg_id(wg_id, num_wgs);
    if (l2 >= scan_u.dims.z) {
        return;
    }
    let gid = l2 * BLOCK_SIZE + lid_v.x;
    if (gid < scan_u.dims.y) {
        scan_block_sums[gid] = scan_block_sums[gid] + scan_l2_sums[l2];
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_scan_add_blocks(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let blk = linear_wg_id(wg_id, num_wgs);
    if (blk >= scan_u.dims.y) {
        return;
    }
    let gid = blk * BLOCK_SIZE + lid_v.x;
    if (gid < scan_u.dims.x) {
        scan_data[gid] = scan_data[gid] + scan_block_sums[blk];
    }
}
