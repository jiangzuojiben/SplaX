// Prepended with `common/projected_splat.wgsl` (64B `ProjectedSplat` SSOT).
// InstantGS-inspired 16x8 Closed-Form Scanline Tile-Walk + Log-Bucket Heavy-First
// Front-to-Back Early-Transmittance-Stop Compute Forward Rasterizer (`<= 8` Storage Buffers, `<= 4 KB` LDS).

const TILE_W: u32 = 16u;
const TILE_H: u32 = 8u;
const TILE_THREADS: u32 = 128u;
const LOG2_E: f32 = 1.44269504089;

struct TileRasterUniform {
    // [width, height, tiles_x, tiles_y]
    dims: vec4<u32>,
    // [splat_count, max_pairs, num_tiles, _pad]
    counts: vec4<u32>,
    // [bg_r, bg_g, bg_b, min_transmittance]
    bg_color_t: vec4<f32>,
};

// Shared-memory unpacked splat record (`32 B * 128 = 4,096 B = 4 KB` LDS << 16 KB WebGPU Core limit!).
struct TileSplatShared {
    center_opacity: vec4<f32>, // [cx, cy, opacity, 0]
    conic_pad: vec4<f32>,      // [conic.x, conic.y, conic.z, 0]
};

struct TileWalkPrep {
    valid: bool,
    a: f32,
    b: f32,
    c: f32,
    inv_a: f32,
    det: f32,
    two_tau: f32,
    dy_star: f32,
    ty_min: u32,
    ty_max: u32,
};

@group(0) @binding(0) var<uniform> cfg: TileRasterUniform;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat>;
// Sorted front-to-back splat slot indices (`0..splat_count` -> `proj_slot`).
@group(0) @binding(2) var<storage, read> front_to_back_slots: array<u32>;
@group(0) @binding(3) var<storage, read_write> splat_tile_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> pair_tiles: array<u32>;
@group(0) @binding(5) var<storage, read_write> pair_splats: array<u32>;
@group(0) @binding(6) var<storage, read_write> tile_ranges: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> ordered_tiles: array<u32>;
@group(0) @binding(8) var<storage, read_write> out_rgba: array<vec4<f32>>;

// Exact closed-form 2D Gaussian ellipse scanline setup (ported from InstantGS `tile_walk.cuh`).
// Solves `a dx^2 + 2 b dx dy + c dy^2 <= 2 tau` across `16x8` pixel-center strips without AABB bloat!
fn prepare_tile_walk(
    cx: f32,
    cy: f32,
    conic: vec3<f32>,
    opacity: f32,
    tiles_x: u32,
    tiles_y: u32,
) -> TileWalkPrep {
    var out: TileWalkPrep;
    out.valid = false;
    let a = conic.x;
    let b = conic.y;
    let c = conic.z;
    let det = a * c - b * b;
    if (opacity < (1.0 / 255.0) || a <= 1e-8 || c <= 1e-8 || det <= 1e-12 || tiles_x == 0u || tiles_y == 0u) {
        return out;
    }
    let two_tau = min(2.0 * log(max(opacity * 255.0, 1.0)), 18.0);
    if (two_tau <= 0.0) {
        return out;
    }
    let dy_max = sqrt(max(0.0, two_tau * a / det));
    let y_lo_px = ceil(cy - dy_max - 0.5);
    let y_hi_px = floor(cy + dy_max - 0.5);
    if (y_hi_px < 0.0 || y_lo_px >= f32(tiles_y * TILE_H) || y_lo_px > y_hi_px) {
        return out;
    }
    let ty0 = clamp(i32(floor(max(y_lo_px, 0.0) / f32(TILE_H))), 0, i32(tiles_y) - 1);
    let ty1 = clamp(i32(floor(min(y_hi_px, f32(tiles_y * TILE_H - 1u)) / f32(TILE_H))), 0, i32(tiles_y) - 1);
    if (ty0 > ty1) {
        return out;
    }
    out.valid = true;
    out.a = a;
    out.b = b;
    out.c = c;
    out.inv_a = 1.0 / a;
    out.det = det;
    out.two_tau = two_tau;
    out.dy_star = -b * sqrt(max(0.0, two_tau / max(c * det, 1e-12)));
    out.ty_min = u32(ty0);
    out.ty_max = u32(ty1);
    return out;
}

// Closed-form horizontal `[tx_min, tx_max]` intersection of the ellipse with `16x8` tile row `ty`.
// Returns `vec2<i32>(1, 0)` (empty span) if no pixel centers in row `ty` intersect the ellipse!
fn scanline_tile_span(prep: TileWalkPrep, cx: f32, cy: f32, ty: u32, tiles_x: u32) -> vec2<i32> {
    let dy_lo = (f32(ty * TILE_H) + 0.5) - cy;
    let dy_hi = (f32(ty * TILE_H + (TILE_H - 1u)) + 0.5) - cy;

    // Right boundary concave peak at `dy_star`, left boundary convex trough at `-dy_star`:
    let dy_r = clamp(prep.dy_star, dy_lo, dy_hi);
    let disc_r = prep.two_tau * prep.a - prep.det * dy_r * dy_r;
    let dy_l = clamp(-prep.dy_star, dy_lo, dy_hi);
    let disc_l = prep.two_tau * prep.a - prep.det * dy_l * dy_l;
    if (disc_r < 0.0 || disc_l < 0.0) {
        return vec2<i32>(1, 0);
    }

    let x_max = cx + (-prep.b * dy_r + sqrt(max(0.0, disc_r))) * prep.inv_a;
    let x_min = cx + (-prep.b * dy_l - sqrt(max(0.0, disc_l))) * prep.inv_a;
    let px_lo = ceil(x_min - 0.5);
    let px_hi = floor(x_max - 0.5);
    let max_px = f32(tiles_x * TILE_W) - 1.0;
    if (px_hi < 0.0 || px_lo > max_px || px_lo > px_hi) {
        return vec2<i32>(1, 0);
    }
    let tx0 = clamp(i32(floor(max(px_lo, 0.0) / f32(TILE_W))), 0, i32(tiles_x) - 1);
    let tx1 = clamp(i32(floor(min(px_hi, max_px) / f32(TILE_W))), 0, i32(tiles_x) - 1);
    return vec2<i32>(tx0, tx1);
}

// Kernel 1: Count exact intersected `16x8` tiles per front-to-back splat.
@compute @workgroup_size(256, 1, 1)
fn cs_count_splat_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rank = gid.x;
    if (rank >= cfg.counts.x) {
        return;
    }
    let slot = front_to_back_slots[rank];
    let ps = projected[slot];
    var count = 0u;
    if (ps.center_depth_radius.w > 0.0 && (ps.entity_meta.w & (1u << 19u)) == 0u) {
        let co = proj_unpack_conic_opacity(ps);
        let conic = co.xyz;
        let opacity = co.w;
        let prep = prepare_tile_walk(
            ps.center_depth_radius.x,
            ps.center_depth_radius.y,
            conic,
            opacity,
            cfg.dims.z,
            cfg.dims.w,
        );
        if (prep.valid) {
            for (var ty = prep.ty_min; ty <= prep.ty_max; ty = ty + 1u) {
                let span = scanline_tile_span(
                    prep,
                    ps.center_depth_radius.x,
                    ps.center_depth_radius.y,
                    ty,
                    cfg.dims.z,
                );
                if (span.x <= span.y) {
                    count = count + u32(span.y - span.x + 1);
                }
            }
        }
    }
    splat_tile_offsets[rank] = count;
}

// Kernel 2: Emit `(tile_id, proj_slot)` pairs using exclusive prefix-summed `splat_tile_offsets`.
// Because `rank` is already sorted front-to-back, a stable radix sort by `tile_id` produces
// per-tile splat lists in exact front-to-back order without needing 64-bit `(tile << 32) | depth` keys!
@compute @workgroup_size(256, 1, 1)
fn cs_emit_splat_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rank = gid.x;
    if (rank >= cfg.counts.x) {
        return;
    }
    var write_idx = splat_tile_offsets[rank];
    if (write_idx >= cfg.counts.y) {
        return;
    }
    let slot = front_to_back_slots[rank];
    let ps = projected[slot];
    if (ps.center_depth_radius.w <= 0.0 || (ps.entity_meta.w & (1u << 19u)) != 0u) {
        return;
    }
    let co = proj_unpack_conic_opacity(ps);
    let conic = co.xyz;
    let opacity = co.w;
    let prep = prepare_tile_walk(
        ps.center_depth_radius.x,
        ps.center_depth_radius.y,
        conic,
        opacity,
        cfg.dims.z,
        cfg.dims.w,
    );
    if (!prep.valid) {
        return;
    }
    let tiles_x = cfg.dims.z;
    let max_pairs = cfg.counts.y;
    for (var ty = prep.ty_min; ty <= prep.ty_max; ty = ty + 1u) {
        let span = scanline_tile_span(
            prep,
            ps.center_depth_radius.x,
            ps.center_depth_radius.y,
            ty,
            tiles_x,
        );
        if (span.x <= span.y) {
            for (var tx = span.x; tx <= span.y; tx = tx + 1) {
                if (write_idx < max_pairs) {
                    pair_tiles[write_idx] = ty * tiles_x + u32(tx);
                    pair_splats[write_idx] = slot;
                    write_idx = write_idx + 1u;
                }
            }
        }
    }
}

// Kernel 3: Build `[start, end)` ranges in `tile_ranges` from tile-sorted `pair_tiles[0..total_pairs)`.
@compute @workgroup_size(256, 1, 1)
fn cs_build_tile_ranges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total_pairs = cfg.counts.y;
    if (i >= total_pairs) {
        return;
    }
    let cur_t = pair_tiles[i];
    if (cur_t >= cfg.counts.z) {
        return;
    }
    if (i == 0u || pair_tiles[i - 1u] != cur_t) {
        tile_ranges[cur_t].x = i;
    }
    if (i + 1u == total_pairs || pair_tiles[i + 1u] != cur_t) {
        tile_ranges[cur_t].y = i + 1u;
    }
}

var<workgroup> wg_bucket_counts: array<atomic<u32>, 32>;
var<workgroup> wg_bucket_offsets: array<atomic<u32>, 32>;

fn tile_heavy_bucket(splat_count: u32) -> u32 {
    if (splat_count == 0u) {
        return 31u; // Empty tiles last
    }
    // Descending log2 bucket (`0` = heaviest tiles >= 2^30, `30` = 1 splat, `31` = 0 splats)
    let lg = min(30u, 31u - countLeadingZeros(splat_count));
    return 30u - lg;
}

// Kernel 4: Single-workgroup Heavy-First Log-Bucket Tile Scheduler (eliminates tail-wave GPU starvation!).
@compute @workgroup_size(256, 1, 1)
fn cs_schedule_tiles_heavy_first(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let num_tiles = cfg.counts.z;
    if (lid < 32u) {
        atomicStore(&wg_bucket_counts[lid], 0u);
    }
    workgroupBarrier();

    for (var t = lid; t < num_tiles; t = t + 256u) {
        let r = tile_ranges[t];
        let cnt = select(0u, r.y - r.x, r.y > r.x);
        let b = tile_heavy_bucket(cnt);
        atomicAdd(&wg_bucket_counts[b], 1u);
    }
    workgroupBarrier();

    if (lid == 0u) {
        var sum = 0u;
        for (var b = 0u; b < 32u; b = b + 1u) {
            let c = atomicLoad(&wg_bucket_counts[b]);
            atomicStore(&wg_bucket_offsets[b], sum);
            sum = sum + c;
        }
    }
    workgroupBarrier();

    // Deterministic heavy-first scatter (preserves spatial tile order within each log bucket)
    let num_iters = (num_tiles + 255u) / 256u;
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let t = it * 256u + lid;
        if (t < num_tiles) {
            let r = tile_ranges[t];
            let cnt = select(0u, r.y - r.x, r.y > r.x);
            let b = tile_heavy_bucket(cnt);
            let dst = atomicAdd(&wg_bucket_offsets[b], 1u);
            ordered_tiles[dst] = t;
        }
        workgroupBarrier();
    }
}

var<workgroup> wg_tile_splats: array<TileSplatShared, 128>;
var<workgroup> wg_tile_rgb: array<vec3<f32>, 128>;
var<workgroup> wg_alive_count: atomic<u32>;

// Kernel 5: `16x8` Cooperative Shared-Memory Front-to-Back Early-Stop Forward Blending!
@compute @workgroup_size(16, 8, 1)
fn cs_tile_raster_forward(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let sched_idx = wg_id.x;
    if (sched_idx >= cfg.counts.z) {
        return;
    }
    let tile_id = ordered_tiles[sched_idx];
    let tiles_x = cfg.dims.z;
    let tx = tile_id % tiles_x;
    let ty = tile_id / tiles_x;
    let px_u = tx * TILE_W + lid_v.x;
    let py_u = ty * TILE_H + lid_v.y;
    let in_frame = px_u < cfg.dims.x && py_u < cfg.dims.y;
    let p_center = vec2<f32>(f32(px_u) + 0.5, f32(py_u) + 0.5);

    let range = tile_ranges[tile_id];
    let r_start = range.x;
    let r_end = select(r_start, range.y, range.y > r_start);
    let min_t = max(cfg.bg_color_t.w, 1.0 / 255.0);

    var accum_rgb = vec3<f32>(0.0);
    var trans = 1.0;
    var done = !in_frame;

    var batch_base = r_start;
    loop {
        if (batch_base >= r_end) {
            break;
        }
        if (lidx == 0u) {
            atomicStore(&wg_alive_count, 0u);
        }
        workgroupBarrier();
        let pair_idx = batch_base + lidx;
        if (pair_idx < r_end) {
            let slot = pair_splats[pair_idx];
            let ps = projected[slot];
            let co = proj_unpack_conic_opacity(ps);
            wg_tile_splats[lidx] = TileSplatShared(
                vec4<f32>(ps.center_depth_radius.x, ps.center_depth_radius.y, co.w, 0.0),
                vec4<f32>(co.xyz, 0.0),
            );
            wg_tile_rgb[lidx] = proj_unpack_color(ps);
        }
        if (!done) {
            atomicAdd(&wg_alive_count, 1u);
        }
        workgroupBarrier();

        if (atomicLoad(&wg_alive_count) == 0u) {
            break;
        }

        let batch_len = min(TILE_THREADS, r_end - batch_base);
        if (!done) {
            for (var k = 0u; k < batch_len; k = k + 1u) {
                let s = wg_tile_splats[k];
                let d = p_center - s.center_opacity.xy;
                let power = -0.5 * (
                    s.conic_pad.x * d.x * d.x
                    + 2.0 * s.conic_pad.y * d.x * d.y
                    + s.conic_pad.z * d.y * d.y
                );
                if (power <= 0.0 && power > -9.0) {
                    let alpha = min(0.99, s.center_opacity.z * exp2(power * LOG2_E));
                    if (alpha >= (1.0 / 255.0)) {
                        accum_rgb = accum_rgb + (trans * alpha) * wg_tile_rgb[k];
                        trans = trans * (1.0 - alpha);
                        if (trans < min_t) {
                            done = true;
                            break;
                        }
                    }
                }
            }
        }
        workgroupBarrier();
        batch_base = batch_base + TILE_THREADS;
    }

    if (in_frame) {
        let final_rgb = accum_rgb + trans * cfg.bg_color_t.xyz;
        let out_idx = py_u * cfg.dims.x + px_u;
        out_rgba[out_idx] = vec4<f32>(final_rgb, 1.0 - trans);
    }
}
