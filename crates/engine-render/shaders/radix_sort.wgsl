// Pure-WGSL 8-bit LSD GPU Radix Sort (256 buckets, 4 passes for full 32-bit keys).
// Deterministic, 100% stable across passes, zero subgroup extensions required.

struct SortParams {
    num_elements: u32, // Padded to multiple of 256
    num_blocks: u32,   // num_elements / 256
    shift: u32,        // 0u, 8u, 16u, 24u across the 4 LSD passes
    hist_len: u32,     // 256 * num_blocks
};

@group(0) @binding(0) var<uniform> params: SortParams;
@group(0) @binding(1) var<storage, read> keys_in: array<u32>;
@group(0) @binding(2) var<storage, read> vals_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> block_hist: array<u32>;
@group(0) @binding(6) var<storage, read_write> block_sums: array<u32>;

var<workgroup> wg_hist: array<atomic<u32>, 256>;
var<workgroup> wg_scan: array<u32, 256>;
var<workgroup> wg_digits: array<u32, 256>;

// Pass A: Compute per-block 256-bin histogram in transposed layout [digit * num_blocks + block_id]
@compute @workgroup_size(256)
fn cs_histogram(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let block = wg_id.x;
    let gid = block * 256u + lid;

    atomicStore(&wg_hist[lid], 0u);
    workgroupBarrier();

    if (gid < params.num_elements) {
        let digit = (keys_in[gid] >> params.shift) & 0xFFu;
        atomicAdd(&wg_hist[digit], 1u);
    }
    workgroupBarrier();

    block_hist[lid * params.num_blocks + block] = atomicLoad(&wg_hist[lid]);
}

// Pass B1: Exclusive prefix sum of each 256-element chunk of block_hist, writing chunk totals to block_sums
@compute @workgroup_size(256)
fn cs_scan_blocks(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let chunk = wg_id.x;
    let gid = chunk * 256u + lid;

    let val = select(0u, block_hist[gid], gid < params.hist_len);
    wg_scan[lid] = val;
    workgroupBarrier();

    // Up-sweep (Blelloch reduction)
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
        block_sums[chunk] = wg_scan[255];
        wg_scan[255] = 0u;
    }
    workgroupBarrier();

    // Down-sweep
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

    if (gid < params.hist_len) {
        block_hist[gid] = wg_scan[lid];
    }
}

// Pass B2: Single-workgroup exclusive prefix sum across all block_sums chunks
@compute @workgroup_size(256)
fn cs_scan_spine(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let num_chunks = (params.hist_len + 255u) / 256u;
    let num_iters = (num_chunks + 255u) / 256u;

    var running = 0u;
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let idx = it * 256u + lid;
        let v = select(0u, block_sums[idx], idx < num_chunks);
        wg_scan[lid] = v;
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

        if (idx < num_chunks) {
            block_sums[idx] = wg_scan[lid] + running;
        }
        running = running + iter_total;
        workgroupBarrier();
    }
}

// Pass B3: Add scanned spine offsets back into block_hist
@compute @workgroup_size(256)
fn cs_add_spine(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let chunk = wg_id.x;
    let gid = chunk * 256u + lid_v.x;
    if (gid < params.hist_len) {
        block_hist[gid] = block_hist[gid] + block_sums[chunk];
    }
}

// Pass C: Stable scatter using exact in-block rank + global scanned digit offset
@compute @workgroup_size(256)
fn cs_scatter(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let block = wg_id.x;
    let gid = block * 256u + lid;

    var key = 0u;
    var val = 0u;
    var digit = 256u;
    if (gid < params.num_elements) {
        key = keys_in[gid];
        val = vals_in[gid];
        digit = (key >> params.shift) & 0xFFu;
    }
    wg_digits[lid] = digit;
    workgroupBarrier();

    if (gid < params.num_elements) {
        var local_rank = 0u;
        for (var i = 0u; i < lid; i = i + 1u) {
            if (wg_digits[i] == digit) {
                local_rank = local_rank + 1u;
            }
        }
        let dst = block_hist[digit * params.num_blocks + block] + local_rank;
        keys_out[dst] = key;
        vals_out[dst] = val;
    }
}
