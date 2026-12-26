// InstantGS (`arXiv:2612.29510`)-inspired Unlimited-Depth Segmented Tile Forward Rasterizer.
// Identifies per-tile ranges from globally sorted `(tile_id << 16 | depth16, proj_id)` pairs
// and alpha-blends arbitrarily many front-to-back splats per `16x8` tile with ZERO truncation!
// Strictly `7/8` WebGPU Core Storage Buffers, `< 3 KB` LDS, and 2D workgroup dispatch `<= 65535`.

const TILE_W: u32 = 16u;
const TILE_H: u32 = 8u;
const SEG_SIZE: u32 = 32u;
const CP_STRIDE: u32 = 32u;
const MAX_EXACT_CP_SEGS: u32 = 30u;
const LOG2_E: f32 = 1.44269504089;

struct FitStepUniform {
    dims: vec4<u32>,
    counts: vec4<u32>,
    view_indices: vec4<u32>,
    misc: vec4<u32>,
    bg_rgb: vec4<f32>,
    lrs_a: vec4<f32>,
    lrs_b: vec4<f32>,
    loss_reg: vec4<f32>,
};

struct FitProjSplat {
    center_depth_op: vec4<f32>,
    conic_mip: vec4<f32>,
    rgb_invz: vec4<f32>,
    cam_xy_t: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cfg: FitStepUniform;
@group(0) @binding(1) var<storage, read> fwd_proj_splats: array<FitProjSplat>;
@group(0) @binding(2) var<storage, read> sorted_pair_keys: array<u32>;
@group(0) @binding(3) var<storage, read> sorted_pair_vals: array<u32>;
@group(0) @binding(4) var<storage, read> fwd_sort_meta: array<u32>;
@group(0) @binding(5) var<storage, read_write> tile_ranges: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> checkpoints: array<f32>;
@group(0) @binding(7) var<storage, read_write> rendered_rgb: array<vec4<f32>>;

var<workgroup> wg_seg_ps: array<FitProjSplat, 32>;
var<workgroup> wg_alive: atomic<u32>;

fn linear_wg_id(wg_id: vec3<u32>, num_wgs: vec3<u32>) -> u32 {
    return wg_id.y * num_wgs.x + wg_id.x;
}

@compute @workgroup_size(256, 1, 1)
fn cs_clear_tile_ranges(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let tid = linear_wg_id(wg_id, num_wgs) * 256u + lid_v.x;
    if (tid < cfg.counts.z) {
        tile_ranges[tid] = vec4<u32>(0u, 0u, 0u, 0u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_identify_tile_ranges(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let n = fwd_sort_meta[0];
    let idx = linear_wg_id(wg_id, num_wgs) * 256u + lid_v.x;
    if (idx >= n) {
        return;
    }
    let tid = sorted_pair_keys[idx] >> 16u;
    if (tid >= cfg.counts.z) {
        return;
    }
    if (idx == 0u) {
        tile_ranges[tid].x = 0u;
    } else {
        let prev_tid = sorted_pair_keys[idx - 1u] >> 16u;
        if (prev_tid != tid) {
            tile_ranges[tid].x = idx;
            if (prev_tid < cfg.counts.z) {
                tile_ranges[prev_tid].y = idx;
                tile_ranges[prev_tid].z = idx;
            }
        }
    }
    if (idx + 1u == n) {
        tile_ranges[tid].y = n;
        tile_ranges[tid].z = n;
    }
}

@compute @workgroup_size(16, 8, 1)
fn cs_forward_tile(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let tid = linear_wg_id(wg_id, num_wgs);
    if (tid >= cfg.counts.z) {
        return;
    }
    let tr = tile_ranges[tid];
    let r_start = tr.x;
    let r_end = select(r_start, tr.y, tr.y > r_start);
    let cnt = r_end - r_start;

    let view_w = cfg.dims.x;
    let view_h = cfg.dims.y;
    let tiles_x = cfg.dims.z;
    let tiles_y = cfg.dims.w;
    let tiles_per_view = tiles_x * tiles_y;
    let v_slot = tid / tiles_per_view;
    let local_tid = tid % tiles_per_view;
    let tx = local_tid % tiles_x;
    let ty = local_tid / tiles_x;
    let px = tx * TILE_W + lid_v.x;
    let py = ty * TILE_H + lid_v.y;
    let in_view = px < view_w && py < view_h;
    let atlas_y = v_slot * view_h + py;
    let px_global = atlas_y * view_w + px;
    let p_center = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let min_t = max(cfg.bg_rgb.w, 1.0 / 255.0);
    let store_cp = cfg.misc.y != 0u;

    var accum_rgb = vec3<f32>(0.0);
    var trans = 1.0;
    var done = !in_view;
    var last_contrib = 0u;
    let num_segs = (cnt + SEG_SIZE - 1u) / SEG_SIZE;
    var executed_end = r_start;

    for (var seg = 0u; seg < num_segs; seg = seg + 1u) {
        if (store_cp && in_view && seg < MAX_EXACT_CP_SEGS) {
            checkpoints[px_global * CP_STRIDE + seg] = trans;
        }
        if (lidx == 0u) {
            atomicStore(&wg_alive, 0u);
        }
        workgroupBarrier();

        let seg_base = seg * SEG_SIZE;
        let seg_len = min(SEG_SIZE, cnt - seg_base);
        if (lidx < seg_len) {
            let pid = sorted_pair_vals[r_start + seg_base + lidx];
            wg_seg_ps[lidx] = fwd_proj_splats[pid];
        }
        if (!done) {
            atomicAdd(&wg_alive, 1u);
        }
        workgroupBarrier();

        if (atomicLoad(&wg_alive) == 0u) {
            break;
        }
        executed_end = r_start + seg_base + seg_len;

        if (!done) {
            for (var s = 0u; s < seg_len; s = s + 1u) {
                let ps = wg_seg_ps[s];
                let d = p_center - ps.center_depth_op.xy;
                let power = -0.5 * (
                    ps.conic_mip.x * d.x * d.x
                    + 2.0 * ps.conic_mip.y * d.x * d.y
                    + ps.conic_mip.z * d.y * d.y
                );
                if (power <= 0.0 && power > -9.0) {
                    let alpha = min(0.99, ps.center_depth_op.w * exp2(power * LOG2_E));
                    if (alpha >= (1.0 / 255.0)) {
                        accum_rgb = accum_rgb + (trans * alpha) * ps.rgb_invz.xyz;
                        trans = trans * (1.0 - alpha);
                        last_contrib = seg_base + s + 1u;
                        if (trans < min_t) {
                            done = true;
                            break;
                        }
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (lidx == 0u) {
        tile_ranges[tid].z = executed_end;
    }
    if (in_view) {
        if (store_cp) {
            checkpoints[px_global * CP_STRIDE + 30u] = trans;
            checkpoints[px_global * CP_STRIDE + 31u] = bitcast<f32>(last_contrib);
        }
        rendered_rgb[px_global] = vec4<f32>(accum_rgb + trans * cfg.bg_rgb.xyz, 1.0 - trans);
    }
}
