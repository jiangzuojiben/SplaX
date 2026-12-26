// InstantGS (`arXiv:2612.29510`)-inspired Segmented Reverse Tile Walk (`@workgroup_size(16, 8, 1)`).
// Zero `atomic<f32>` extensions required: workgroup-reduces gradients in `f32`/fixed-point across all 128 pixels
// of each `16x8` tile, then flushes ONE deterministic fixed-point `i32` `atomicAdd` per `(splat, tile)`!
// Strictly `7/8` WebGPU Core Storage Buffers and `< 4 KB` LDS.

const TILE_W: u32 = 16u;
const TILE_H: u32 = 8u;
const TILE_THREADS: u32 = 128u;
const MAX_TILE_SPLATS: u32 = 256u;
const SEG_SIZE: u32 = 32u;
const MAX_SEGMENTS: u32 = 8u;
const LOG2_E: f32 = 1.44269504089;
const GRAD_FIXED_SCALE: f32 = 4096.0;
const PROJ_GRAD_STRIDE: u32 = 10u;

struct FitStepUniform {
    dims: vec4<u32>,
    counts: vec4<u32>,
    view_indices: vec4<u32>,
    bg_rgb: vec4<f32>,
    lrs_a: vec4<f32>,
    lrs_b: vec4<f32>,
    loss_reg: vec4<f32>,
};

struct FitCameraGpu {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    intrinsics: vec4<f32>,
    clip: vec4<f32>,
};

struct FitProjSplat {
    center_depth_op: vec4<f32>,
    conic_mip: vec4<f32>,
    rgb_invz: vec4<f32>,
    cam_xy_t: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cfg: FitStepUniform;
@group(0) @binding(1) var<storage, read> cameras: array<FitCameraGpu>;
@group(0) @binding(2) var<storage, read> proj_splats: array<FitProjSplat>;
@group(0) @binding(3) var<storage, read> tile_counts: array<u32>;
@group(0) @binding(4) var<storage, read> tile_entries: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> checkpoints: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> dl_dimg: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> proj_grads: array<atomic<i32>>;

fn to_fixed_i32(v: f32) -> i32 {
    if (v != v) {
        return 0;
    }
    return i32(round(clamp(v * GRAD_FIXED_SCALE, -2000000.0, 2000000.0)));
}

@compute @workgroup_size(256, 1, 1)
fn cs_clear_proj_grads(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_words = cfg.counts.x * cfg.counts.y * PROJ_GRAD_STRIDE;
    if (gid.x < total_words) {
        atomicStore(&proj_grads[gid.x], 0);
    }
}

var<workgroup> wg_seg_ids: array<u32, 32>;
var<workgroup> wg_seg_ps: array<FitProjSplat, 32>;
var<workgroup> wg_grad_acc: array<atomic<i32>, 320>;

@compute @workgroup_size(16, 8, 1)
fn cs_tile_backward(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let tid = wg_id.x;
    if (tid >= cfg.counts.z) {
        return;
    }
    let cnt = min(tile_counts[tid], MAX_TILE_SPLATS);
    if (cnt == 0u) {
        return;
    }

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

    var dL_dC = vec3<f32>(0.0);
    var px_l1 = 0.0;
    if (in_view) {
        let g4 = dl_dimg[px_global];
        dL_dC = g4.xyz;
        px_l1 = g4.w;
    }

    var c_suffix = cfg.bg_rgb.xyz;
    let num_segs = (cnt + SEG_SIZE - 1u) / SEG_SIZE;
    let base_entry = tid * MAX_TILE_SPLATS;

    var seg_rev = num_segs;
    loop {
        if (seg_rev == 0u) {
            break;
        }
        seg_rev = seg_rev - 1u;
        let seg_base = seg_rev * SEG_SIZE;
        let seg_len = min(SEG_SIZE, cnt - seg_base);

        var ci = lidx;
        loop {
            if (ci >= 320u) {
                break;
            }
            atomicStore(&wg_grad_acc[ci], 0);
            ci = ci + TILE_THREADS;
        }
        if (lidx < seg_len) {
            let pid = tile_entries[base_entry + seg_base + lidx].y;
            wg_seg_ids[lidx] = pid;
            wg_seg_ps[lidx] = proj_splats[pid];
        }
        workgroupBarrier();

        if (in_view) {
            let cp = checkpoints[px_global * MAX_SEGMENTS + seg_rev];
            var cur_t = cp.w;
            if (cur_t >= min_t) {
                var local_t: array<f32, 32>;
                var local_a: array<f32, 32>;
                var active_end = 0u;
                for (var s = 0u; s < seg_len; s = s + 1u) {
                    local_t[s] = cur_t;
                    var a_val = 0.0;
                    if (cur_t >= min_t) {
                        let ps = wg_seg_ps[s];
                        let d = p_center - ps.center_depth_op.xy;
                        let power = -0.5 * (
                            ps.conic_mip.x * d.x * d.x
                            + 2.0 * ps.conic_mip.y * d.x * d.y
                            + ps.conic_mip.z * d.y * d.y
                        );
                        if (power <= 0.0 && power > -9.0) {
                            let cand = min(0.99, ps.center_depth_op.w * exp2(power * LOG2_E));
                            if (cand >= (1.0 / 255.0)) {
                                a_val = cand;
                                cur_t = cur_t * (1.0 - cand);
                            }
                        }
                        active_end = s + 1u;
                    }
                    local_a[s] = a_val;
                }

                var sr = active_end;
                loop {
                    if (sr == 0u) {
                        break;
                    }
                    sr = sr - 1u;
                    let alpha = local_a[sr];
                    if (alpha >= (1.0 / 255.0)) {
                        let t_before = local_t[sr];
                        let ps = wg_seg_ps[sr];
                        let col = ps.rgb_invz.xyz;
                        let w_vis = t_before * alpha;

                        let g_rgb = w_vis * dL_dC;
                        let g_alpha = dot(dL_dC, t_before * (col - c_suffix));
                        c_suffix = alpha * col + (1.0 - alpha) * c_suffix;

                        let base_w = sr * PROJ_GRAD_STRIDE;
                        atomicAdd(&wg_grad_acc[base_w + 6u], to_fixed_i32(g_rgb.x));
                        atomicAdd(&wg_grad_acc[base_w + 7u], to_fixed_i32(g_rgb.y));
                        atomicAdd(&wg_grad_acc[base_w + 8u], to_fixed_i32(g_rgb.z));
                        atomicAdd(&wg_grad_acc[base_w + 9u], to_fixed_i32(w_vis * px_l1));

                        if (alpha < 0.99) {
                            let eff_op = max(ps.center_depth_op.w, 1e-5);
                            let g_op = g_alpha * (alpha / eff_op);
                            let g_p = g_alpha * alpha;
                            let d = p_center - ps.center_depth_op.xy;
                            let ca = ps.conic_mip.x;
                            let cb = ps.conic_mip.y;
                            let cc = ps.conic_mip.z;

                            let g_cx = g_p * (ca * d.x + cb * d.y);
                            let g_cy = g_p * (cb * d.x + cc * d.y);
                            let g_ca = -0.5 * g_p * d.x * d.x;
                            let g_cb = -g_p * d.x * d.y;
                            let g_cc = -0.5 * g_p * d.y * d.y;

                            atomicAdd(&wg_grad_acc[base_w + 0u], to_fixed_i32(g_cx));
                            atomicAdd(&wg_grad_acc[base_w + 1u], to_fixed_i32(g_cy));
                            atomicAdd(&wg_grad_acc[base_w + 2u], to_fixed_i32(g_ca));
                            atomicAdd(&wg_grad_acc[base_w + 3u], to_fixed_i32(g_cb));
                            atomicAdd(&wg_grad_acc[base_w + 4u], to_fixed_i32(g_cc));
                            atomicAdd(&wg_grad_acc[base_w + 5u], to_fixed_i32(g_op));
                        }
                    }
                }
            }
        }
        workgroupBarrier();

        var fi = lidx;
        let active_words = seg_len * PROJ_GRAD_STRIDE;
        loop {
            if (fi >= active_words) {
                break;
            }
            let val = atomicLoad(&wg_grad_acc[fi]);
            if (val != 0) {
                let s_local = fi / PROJ_GRAD_STRIDE;
                let comp = fi % PROJ_GRAD_STRIDE;
                let pid = wg_seg_ids[s_local];
                atomicAdd(&proj_grads[pid * PROJ_GRAD_STRIDE + comp], val);
            }
            fi = fi + TILE_THREADS;
        }
        workgroupBarrier();
    }
}
