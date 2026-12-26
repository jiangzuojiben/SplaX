// Pure WebGPU Core 4-Pass 8-bit LSD Radix Sort for `engine-fit` dynamic `(tile_id << 16 | depth16, proj_id)` pairs.
// Supports arbitrary pair counts via 2D indirect workgroup dispatch (`wg_x <= 65535`, `8/8` Storage Buffers).

struct SortPassUniform {
    shift: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> sort_u: SortPassUniform;
@group(0) @binding(1) var<storage, read> keys_in: array<u32>;
@group(0) @binding(2) var<storage, read> vals_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> block_hist: array<u32>;
@group(0) @binding(6) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(7) var<storage, read_write> l2_sums: array<u32>;
@group(0) @binding(8) var<storage, read> sort_meta: array<u32>;

var<workgroup> wg_s: array<u32, 256>;
var<workgroup> wg_hist: array<atomic<u32>, 256>;
var<workgroup> wg_keys: array<u32, 256>;
var<workgroup> wg_vals: array<u32, 256>;
var<workgroup> wg_d9: array<u32, 256>;
var<workgroup> wg_bin_start: array<u32, 257>;
var<workgroup> wg_num_l2: u32;

fn linear_wg_id(wg_id: vec3<u32>, num_wgs: vec3<u32>) -> u32 {
    return wg_id.y * num_wgs.x + wg_id.x;
}

@compute @workgroup_size(256, 1, 1)
fn cs_radix_histogram(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let n = sort_meta[0];
    let num_blocks = sort_meta[2];
    let block = linear_wg_id(wg_id, num_wgs);
    if (block >= num_blocks) {
        return;
    }
    let lid = lid_v.x;
    atomicStore(&wg_hist[lid], 0u);
    workgroupBarrier();

    let gid = block * 256u + lid;
    if (gid < n) {
        let d = (keys_in[gid] >> sort_u.shift) & 0xFFu;
        atomicAdd(&wg_hist[d], 1u);
    }
    workgroupBarrier();

    block_hist[lid * num_blocks + block] = atomicLoad(&wg_hist[lid]);
}

@compute @workgroup_size(256, 1, 1)
fn cs_radix_scan_blocks(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let hist_len = sort_meta[3];
    let num_chunks = sort_meta[4];
    let chunk = linear_wg_id(wg_id, num_wgs);
    if (chunk >= num_chunks) {
        return;
    }
    let lid = lid_v.x;
    let gid = chunk * 256u + lid;
    wg_s[lid] = select(0u, block_hist[gid], gid < hist_len);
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
        block_sums[chunk] = wg_s[255];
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
    if (gid < hist_len) {
        block_hist[gid] = wg_s[lid];
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_radix_scan_l2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let num_chunks = sort_meta[4];
    let num_l2 = sort_meta[5];
    let l2 = linear_wg_id(wg_id, num_wgs);
    if (l2 >= num_l2) {
        return;
    }
    let lid = lid_v.x;
    let gid = l2 * 256u + lid;
    wg_s[lid] = select(0u, block_sums[gid], gid < num_chunks);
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
        l2_sums[l2] = wg_s[255];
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
    if (gid < num_chunks) {
        block_sums[gid] = wg_s[lid];
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_radix_scan_l2_spine(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    if (lid == 0u) {
        wg_num_l2 = sort_meta[5];
    }
    let num_l2 = workgroupUniformLoad(&wg_num_l2);
    let num_iters = (num_l2 + 255u) / 256u;
    var running = 0u;
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let idx = it * 256u + lid;
        wg_s[lid] = select(0u, l2_sums[idx], idx < num_l2);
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
            l2_sums[idx] = wg_s[lid] + running;
        }
        running = running + iter_tot;
        workgroupBarrier();
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_radix_add_l2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let num_chunks = sort_meta[4];
    let num_l2 = sort_meta[5];
    let l2 = linear_wg_id(wg_id, num_wgs);
    if (l2 >= num_l2) {
        return;
    }
    let gid = l2 * 256u + lid_v.x;
    if (gid < num_chunks) {
        block_sums[gid] = block_sums[gid] + l2_sums[l2];
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_radix_add_spine(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let hist_len = sort_meta[3];
    let num_chunks = sort_meta[4];
    let chunk = linear_wg_id(wg_id, num_wgs);
    if (chunk >= num_chunks) {
        return;
    }
    let gid = chunk * 256u + lid_v.x;
    if (gid < hist_len) {
        block_hist[gid] = block_hist[gid] + block_sums[chunk];
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_radix_scatter(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let n = sort_meta[0];
    let num_blocks = sort_meta[2];
    let block = linear_wg_id(wg_id, num_wgs);
    if (block >= num_blocks) {
        return;
    }
    let lid = lid_v.x;
    let block_base = block * 256u;
    let gid = block_base + lid;
    let valid_in_block = min(256u, n - block_base);

    var cur_k = 0u;
    var cur_v = 0u;
    var cur_d9 = 256u;
    if (gid < n) {
        cur_k = keys_in[gid];
        cur_v = vals_in[gid];
        cur_d9 = (cur_k >> sort_u.shift) & 0xFFu;
    }

    let bits_to_sort = select(8u, 9u, valid_in_block < 256u);
    for (var bit = 0u; bit < bits_to_sort; bit = bit + 1u) {
        let is_zero = select(0u, 1u, ((cur_d9 >> bit) & 1u) == 0u);
        wg_s[lid] = is_zero;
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
        let total_zeros = wg_s[255];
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

        let zero_rank = wg_s[lid];
        let dst_slot = select(total_zeros + (lid - zero_rank), zero_rank, is_zero == 1u);
        wg_keys[dst_slot] = cur_k;
        wg_vals[dst_slot] = cur_v;
        wg_d9[dst_slot] = cur_d9;
        workgroupBarrier();

        cur_k = wg_keys[lid];
        cur_v = wg_vals[lid];
        cur_d9 = wg_d9[lid];
        workgroupBarrier();
    }

    if (lid < valid_in_block) {
        if (lid == 0u || wg_d9[lid - 1u] != cur_d9) {
            wg_bin_start[cur_d9] = lid;
        }
    }
    workgroupBarrier();

    if (lid < valid_in_block) {
        let local_rank = lid - wg_bin_start[cur_d9];
        let dst = block_hist[cur_d9 * num_blocks + block] + local_rank;
        keys_out[dst] = cur_k;
        vals_out[dst] = cur_v;
    }
}
