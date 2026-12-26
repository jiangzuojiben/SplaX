// Pure-WGSL 8-bit LSD GPU Radix Sort (256 buckets, 4 passes for full 32-bit keys).
// Upgraded for multi-million-splat showcase scenes:
//   - Visibility-compacted indirect dispatch (reads live `visible_count` from `sort_meta`)
//   - Two-level parallel prefix scan (eliminates single-workgroup spine bottleneck)
//   - Zero O(256) serial loop in `cs_scatter`: in-workgroup stable bit-split radix sort
//     gives O(1) local_rank + coalesced global scatter writes!
// Deterministic, 100% stable across passes, zero subgroup extensions required (WebGPU Core 8/8 storage buffers).

struct SortPassUniform {
    shift: u32,        // 0u, 8u, 16u, 24u across the 4 LSD passes
    max_elements: u32,
    mode: u32,         // Compaction mode: 0u = sortable (< 0xFFFFFFFEu), 1u = opaque_earlyz (== 0xFFFFFFFEu)
    _pad1: u32,
};

struct SortMeta {
    num_elements: u32,    // Compacted visible count (0..=capacity)
    num_blocks: u32,      // ceil(num_elements / 256)
    hist_len: u32,        // 256 * num_blocks
    num_chunks: u32,      // ceil(hist_len / 256)
    src_block_base: u32,  // Starting 256-slot block for indirect clustered compaction
    src_block_count: u32, // Number of 256-slot blocks for indirect clustered compaction
    dst_val_base: u32,    // Starting destination offset in vals_out (p1_opaque_count for Phase 2)
    compact_l2: u32,      // ceil(src_block_count / 256)
};

@group(0) @binding(0) var<uniform> params: SortPassUniform;
@group(0) @binding(1) var<storage, read> keys_in: array<u32>;
@group(0) @binding(2) var<storage, read> vals_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> block_hist: array<u32>;
@group(0) @binding(6) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(7) var<storage, read_write> l2_sums: array<u32>;
@group(0) @binding(8) var<storage, read> sort_meta: SortMeta;

var<workgroup> wg_hist: array<atomic<u32>, 256>;
var<workgroup> wg_scan: array<u32, 256>;
var<workgroup> wg_keys: array<u32, 256>;
var<workgroup> wg_vals: array<u32, 256>;
var<workgroup> wg_d9: array<u32, 256>;
var<workgroup> wg_bin_start: array<u32, 256>;

// Pass A: Compute per-block 256-bin histogram in transposed layout [digit * num_blocks + block_id]
@compute @workgroup_size(256)
fn cs_histogram(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let vis_n = sort_meta.num_elements;
    let num_blocks = sort_meta.num_blocks;
    let block = wg_id.x;
    if (block >= num_blocks) {
        return;
    }
    let lid = lid_v.x;
    let gid = block * 256u + lid;

    atomicStore(&wg_hist[lid], 0u);
    workgroupBarrier();

    if (gid < vis_n) {
        let digit = (keys_in[gid] >> params.shift) & 0xFFu;
        atomicAdd(&wg_hist[digit], 1u);
    }
    workgroupBarrier();

    block_hist[lid * num_blocks + block] = atomicLoad(&wg_hist[lid]);
}

// Pass B1: Exclusive prefix sum of each 256-element chunk of block_hist, writing chunk totals to block_sums
@compute @workgroup_size(256)
fn cs_scan_blocks(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let hist_len = sort_meta.hist_len;
    let num_chunks = sort_meta.num_chunks;
    let chunk = wg_id.x;
    if (chunk >= num_chunks) {
        return;
    }
    let lid = lid_v.x;
    let gid = chunk * 256u + lid;

    let val = select(0u, block_hist[gid], gid < hist_len);
    wg_scan[lid] = val;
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
        block_sums[chunk] = wg_scan[255];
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

    if (gid < hist_len) {
        block_hist[gid] = wg_scan[lid];
    }
}

// Pass B2a: Parallel L2 exclusive prefix sum of each 256-element chunk of block_sums -> l2_sums
@compute @workgroup_size(256)
fn cs_scan_l2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let num_chunks = sort_meta.num_chunks;
    let num_l2 = (num_chunks + 255u) / 256u;
    let l2_chunk = wg_id.x;
    if (l2_chunk >= num_l2) {
        return;
    }
    let lid = lid_v.x;
    let gid = l2_chunk * 256u + lid;

    wg_scan[lid] = select(0u, block_sums[gid], gid < num_chunks);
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
        l2_sums[l2_chunk] = wg_scan[255];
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

    if (gid < num_chunks) {
        block_sums[gid] = wg_scan[lid];
    }
}

// Pass B2b: Single-workgroup spine scan over l2_sums (<= 65 elements even at 4.2M splats = 1 iter!)
@compute @workgroup_size(256)
fn cs_scan_l2_spine(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let num_l2 = (sort_meta.num_chunks + 255u) / 256u;
    let num_iters = (num_l2 + 255u) / 256u;

    var running = 0u;
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let idx = it * 256u + lid;
        wg_scan[lid] = select(0u, l2_sums[idx], idx < num_l2);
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

        if (idx < num_l2) {
            l2_sums[idx] = wg_scan[lid] + running;
        }
        running = running + iter_total;
        workgroupBarrier();
    }
}

// Pass B3a: Add scanned l2_sums back into block_sums
@compute @workgroup_size(256)
fn cs_add_l2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let l2_chunk = wg_id.x;
    let gid = l2_chunk * 256u + lid_v.x;
    if (gid < sort_meta.num_chunks) {
        block_sums[gid] = block_sums[gid] + l2_sums[l2_chunk];
    }
}

// Pass B3b: Add scanned block_sums back into block_hist
@compute @workgroup_size(256)
fn cs_add_spine(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let chunk = wg_id.x;
    let gid = chunk * 256u + lid_v.x;
    if (gid < sort_meta.hist_len) {
        block_hist[gid] = block_hist[gid] + block_sums[chunk];
    }
}

// Pass C: Coalesced stable scatter using in-workgroup 8/9-bit Blelloch bit-split radix sort (ZERO O(256) loop!)
@compute @workgroup_size(256)
fn cs_scatter(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let vis_n = sort_meta.num_elements;
    let num_blocks = sort_meta.num_blocks;
    let block = wg_id.x;
    if (block >= num_blocks) {
        return;
    }
    let lid = lid_v.x;
    let block_base = block * 256u;
    let gid = block_base + lid;
    let valid_in_block = min(256u, vis_n - block_base);

    var cur_k = 0u;
    var cur_v = 0u;
    var cur_d9 = 256u;
    if (gid < vis_n) {
        cur_k = keys_in[gid];
        cur_v = vals_in[gid];
        cur_d9 = (cur_k >> params.shift) & 0xFFu;
    }

    // Uniform across the workgroup: 8 bits for full blocks, 9 bits for the tail partial block
    let bits_to_sort = select(8u, 9u, valid_in_block < 256u);
    for (var bit = 0u; bit < bits_to_sort; bit = bit + 1u) {
        let is_zero = select(0u, 1u, ((cur_d9 >> bit) & 1u) == 0u);
        wg_scan[lid] = is_zero;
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
        let total_zeros = wg_scan[255];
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

        let zero_rank = wg_scan[lid];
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

// Pass C0 (2-Pass Single-Key Fast Path, shift = 16): Coalesced key-only scatter (ZERO vals R/W!)
@compute @workgroup_size(256)
fn cs_scatter_key_only(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let vis_n = sort_meta.num_elements;
    let num_blocks = sort_meta.num_blocks;
    let block = wg_id.x;
    if (block >= num_blocks) {
        return;
    }
    let lid = lid_v.x;
    let block_base = block * 256u;
    let gid = block_base + lid;
    let valid_in_block = min(256u, vis_n - block_base);

    var cur_k = 0u;
    var cur_d9 = 256u;
    if (gid < vis_n) {
        cur_k = keys_in[gid];
        cur_d9 = (cur_k >> params.shift) & 0xFFu;
    }

    let bits_to_sort = select(8u, 9u, valid_in_block < 256u);
    for (var bit = 0u; bit < bits_to_sort; bit = bit + 1u) {
        let is_zero = select(0u, 1u, ((cur_d9 >> bit) & 1u) == 0u);
        wg_scan[lid] = is_zero;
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
        let total_zeros = wg_scan[255];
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

        let zero_rank = wg_scan[lid];
        let dst_slot = select(total_zeros + (lid - zero_rank), zero_rank, is_zero == 1u);
        wg_keys[dst_slot] = cur_k;
        wg_d9[dst_slot] = cur_d9;
        workgroupBarrier();

        cur_k = wg_keys[lid];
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
    }
}

// Pass C1 (2-Pass Single-Key Fast Path, shift = 24): Coalesced scatter unpacking `gid` directly to `vals_out`!
@compute @workgroup_size(256)
fn cs_scatter_unpack_2pass(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let vis_n = sort_meta.num_elements;
    let num_blocks = sort_meta.num_blocks;
    let block = wg_id.x;
    if (block >= num_blocks) {
        return;
    }
    let lid = lid_v.x;
    let block_base = block * 256u;
    let gid = block_base + lid;
    let valid_in_block = min(256u, vis_n - block_base);

    var cur_k = 0u;
    var cur_d9 = 256u;
    if (gid < vis_n) {
        cur_k = keys_in[gid];
        cur_d9 = (cur_k >> params.shift) & 0xFFu;
    }

    let bits_to_sort = select(8u, 9u, valid_in_block < 256u);
    for (var bit = 0u; bit < bits_to_sort; bit = bit + 1u) {
        let is_zero = select(0u, 1u, ((cur_d9 >> bit) & 1u) == 0u);
        wg_scan[lid] = is_zero;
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
        let total_zeros = wg_scan[255];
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

        let zero_rank = wg_scan[lid];
        let dst_slot = select(total_zeros + (lid - zero_rank), zero_rank, is_zero == 1u);
        wg_keys[dst_slot] = cur_k;
        wg_d9[dst_slot] = cur_d9;
        workgroupBarrier();

        cur_k = wg_keys[lid];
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
        let use_indirect = (params.mode & 2u) != 0u;
        let total_src_slots = select(
            params.max_elements,
            (sort_meta.src_block_base + sort_meta.src_block_count) * 256u,
            use_indirect
        );
        var out_gid = 0u;
        if (total_src_slots <= 65536u) {
            out_gid = cur_k & 0xFFFFu;
        } else if (vis_n <= 65536u) {
            out_gid = vals_in[cur_k & 0xFFFFu];
        } else if (total_src_slots <= 4194304u) {
            out_gid = cur_k & 0x3FFFFFu;
        } else {
            out_gid = cur_k & 0xFFFFFFu;
        }
        let local_rank = lid - wg_bin_start[cur_d9];
        let dst = block_hist[cur_d9 * num_blocks + block] + local_rank;
        vals_out[dst] = out_gid;
    }
}

// Pack 32-bit `(part << 31) | inv_dist_31` into 16 bits `(part << 15) | inv_d15`
// covering 32 octaves `[2^-15 m (0.03 mm) .. 2^+17 m (131 km)]` with 10-bit mantissa (0.097% step!).
fn pack_radial_key16(k: u32) -> u32 {
    let part = (k >> 31u) & 1u;
    let dist_bits = (~k) & 0x7FFFFFFFu;
    let exp8 = (dist_bits >> 23u) & 0xFFu;
    let mant10 = (dist_bits >> 13u) & 0x3FFu;
    var d15 = 0u;
    if (exp8 > 143u) {
        d15 = 0x7FFFu;
    } else if (exp8 >= 112u) {
        let e5 = exp8 - 112u;
        d15 = (e5 << 10u) | mant10;
    }
    let inv_d15 = (~d15) & 0x7FFFu;
    return (part << 15u) | inv_d15;
}

// ─── Deterministic Stream Compaction (preserves strictly increasing `idx` order -> 100% zero-shimmer) ─

@compute @workgroup_size(256)
fn cs_compact_count(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let use_indirect = (params.mode & 2u) != 0u;
    let opaque_only = (params.mode & 1u) != 0u;
    let total_blocks = select((params.max_elements + 255u) / 256u, sort_meta.src_block_count, use_indirect);
    let block = wg_id.x;
    if (block >= total_blocks) {
        return;
    }
    let src_base = select(0u, sort_meta.src_block_base, use_indirect);
    let lid = lid_v.x;
    let gid = (src_base + block) * 256u + lid;
    let in_bounds = use_indirect || (gid < params.max_elements);
    let k = select(0xFFFFFFFFu, keys_in[gid], in_bounds);
    let is_vis = select(
        select(0u, 1u, k < 0xFFFFFFFEu),
        select(0u, 1u, k == 0xFFFFFFFEu),
        opaque_only
    );
    wg_scan[lid] = is_vis;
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
        block_sums[block] = wg_scan[255];
    }
}

@compute @workgroup_size(256)
fn cs_compact_scan_l2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let use_indirect = (params.mode & 2u) != 0u;
    let total_blocks = select((params.max_elements + 255u) / 256u, sort_meta.src_block_count, use_indirect);
    let l2_chunk = wg_id.x;
    let lid = lid_v.x;
    let gid = l2_chunk * 256u + lid;

    wg_scan[lid] = select(0u, block_sums[gid], gid < total_blocks);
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
        l2_sums[l2_chunk] = wg_scan[255];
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
    if (gid < total_blocks) {
        block_sums[gid] = wg_scan[lid];
    }
}

@compute @workgroup_size(256)
fn cs_compact_add_l2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let use_indirect = (params.mode & 2u) != 0u;
    let total_blocks = select((params.max_elements + 255u) / 256u, sort_meta.src_block_count, use_indirect);
    let l2_chunk = wg_id.x;
    let gid = l2_chunk * 256u + lid_v.x;
    if (gid < total_blocks) {
        block_sums[gid] = block_sums[gid] + l2_sums[l2_chunk];
    }
}

@compute @workgroup_size(256)
fn cs_compact_scatter(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let use_indirect = (params.mode & 2u) != 0u;
    let opaque_only = (params.mode & 1u) != 0u;
    let implicit_gid = (params.mode & 4u) != 0u;
    let pack_2pass = (params.mode & 8u) != 0u;
    let total_blocks = select((params.max_elements + 255u) / 256u, sort_meta.src_block_count, use_indirect);
    let block = wg_id.x;
    if (block >= total_blocks) {
        return;
    }
    let src_base = select(0u, sort_meta.src_block_base, use_indirect);
    let lid = lid_v.x;
    let gid = (src_base + block) * 256u + lid;
    let in_bounds = use_indirect || (gid < params.max_elements);
    var k = 0xFFFFFFFFu;
    var v = gid;
    if (in_bounds) {
        k = keys_in[gid];
        if (!implicit_gid) {
            v = vals_in[gid];
        }
    }
    let is_vis = select(
        select(0u, 1u, k < 0xFFFFFFFEu),
        select(0u, 1u, k == 0xFFFFFFFEu),
        opaque_only
    );
    wg_scan[lid] = is_vis;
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

    if (is_vis == 1u) {
        let dst_base = select(0u, sort_meta.dst_val_base, use_indirect);
        let dst = dst_base + block_sums[block] + wg_scan[lid];
        if (opaque_only) {
            vals_out[dst] = v;
        } else if (pack_2pass) {
            let total_src_slots = select(
                params.max_elements,
                (sort_meta.src_block_base + sort_meta.src_block_count) * 256u,
                use_indirect
            );
            let vis_n = sort_meta.num_elements;
            let k16 = pack_radial_key16(k);
            if (total_src_slots <= 65536u) {
                keys_out[dst] = (k16 << 16u) | (v & 0xFFFFu);
            } else if (vis_n <= 65536u) {
                keys_out[dst] = (k16 << 16u) | (dst & 0xFFFFu);
                vals_out[dst] = v;
            } else if (total_src_slots <= 4194304u) {
                let k10 = (k16 >> 6u) & 0x3FFu;
                keys_out[dst] = (k10 << 22u) | (v & 0x3FFFFFu);
            } else {
                let k8 = (k16 >> 8u) & 0xFFu;
                keys_out[dst] = (k8 << 24u) | (v & 0xFFFFFFu);
            }
        } else {
            keys_out[dst] = k;
            vals_out[dst] = v;
        }
    }
}

@compute @workgroup_size(256)
fn cs_compact_copy_back(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let gid = wg_id.x * 256u + lid_v.x;
    if (gid < sort_meta.num_elements) {
        keys_out[gid] = keys_in[gid];
        vals_out[gid] = vals_in[gid];
    }
}
