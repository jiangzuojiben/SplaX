// InstantGS (`arXiv:2612.29510`)-inspired Unlimited-Depth Segmented Reverse Tile Walk (`@workgroup_size(16, 8, 1)`).
// Uses IEEE-754 `f32` CAS atomic reduction in LDS and global memory:
// - ZERO `i32` fixed-point wraparound / sign-flip overflow at ANY splat radius (`1 px .. 2000 px`)!
// - ZERO small-gradient quantization truncation!
// - ZERO `MAX_TILE_SPLATS = 256` cap (processes arbitrarily deep sorted tiles)!
// - Accumulates per-splat weighted `(dx, dy)` residual centroid for `3x3x3` Selective Child Creation!
// Strictly `6/8` WebGPU Core Storage Buffers, `< 4 KB` LDS, and 2D workgroup dispatch `<= 65535`.

const TILE_W: u32 = 16u;
const TILE_H: u32 = 8u;
const TILE_THREADS: u32 = 128u;
const SEG_SIZE: u32 = 32u;
const CP_STRIDE: u32 = 32u;
const MAX_EXACT_CP_SEGS: u32 = 30u;
const LOG2_E: f32 = 1.44269504089;
const PROJ_GRAD_STRIDE: u32 = 12u; // [cx, cy, ca, cb, cc, op, r, g, b, probe_err, probe_dx, probe_dy]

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
@group(0) @binding(1) var<storage, read> proj_splats: array<FitProjSplat>;
@group(0) @binding(2) var<storage, read> sorted_pair_vals: array<u32>;
@group(0) @binding(3) var<storage, read> tile_ranges: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> checkpoints: array<f32>;
@group(0) @binding(5) var<storage, read> dl_dimg: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> proj_grads: array<atomic<u32>>;

var<workgroup> wg_seg_ids: array<u32, 32>;
var<workgroup> wg_seg_ps: array<FitProjSplat, 32>;
var<workgroup> wg_grad_acc: array<atomic<u32>, 384>; // 32 * 12 = 384 f32 bit-slots (1,536 B)

fn linear_wg_id(wg_id: vec3<u32>, num_wgs: vec3<u32>) -> u32 {
    return wg_id.y * num_wgs.x + wg_id.x;
}

fn atomic_add_f32_wg(slot: u32, delta_in: f32) {
    if (delta_in == 0.0 || delta_in != delta_in) {
        return;
    }
    let delta = clamp(delta_in, -1e18, 1e18);
    var expected = atomicLoad(&wg_grad_acc[slot]);
    loop {
        let cur_f = bitcast<f32>(expected);
        let next_f = clamp(cur_f + delta, -1e20, 1e20);
        let next_u = bitcast<u32>(next_f);
        let res = atomicCompareExchangeWeak(&wg_grad_acc[slot], expected, next_u);
        if (res.exchanged) {
            break;
        }
        expected = res.old_value;
    }
}

fn atomic_add_f32_global(idx: u32, delta_in: f32) {
    if (delta_in == 0.0 || delta_in != delta_in) {
        return;
    }
    let delta = clamp(delta_in, -1e18, 1e18);
    var expected = atomicLoad(&proj_grads[idx]);
    loop {
        let cur_f = bitcast<f32>(expected);
        let next_f = clamp(cur_f + delta, -1e20, 1e20);
        let next_u = bitcast<u32>(next_f);
        let res = atomicCompareExchangeWeak(&proj_grads[idx], expected, next_u);
        if (res.exchanged) {
            break;
        }
        expected = res.old_value;
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_clear_proj_grads(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let total_words = cfg.counts.x * cfg.counts.y * PROJ_GRAD_STRIDE;
    let gid = linear_wg_id(wg_id, num_wgs) * 256u + lid_v.x;
    if (gid < total_words) {
        atomicStore(&proj_grads[gid], 0u);
    }
}

@compute @workgroup_size(16, 8, 1)
fn cs_tile_backward(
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
    let r_active_end = select(r_start, tr.z, tr.z > r_start);
    let cnt = r_active_end - r_start;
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
    var tail_t = 1.0;
    var last_contrib = 0u;
    if (in_view) {
        let g4 = dl_dimg[px_global];
        dL_dC = g4.xyz;
        px_l1 = g4.w;
        tail_t = checkpoints[px_global * CP_STRIDE + 30u];
        last_contrib = bitcast<u32>(checkpoints[px_global * CP_STRIDE + 31u]);
    }

    var c_suffix = cfg.bg_rgb.xyz;
    let num_segs = (cnt + SEG_SIZE - 1u) / SEG_SIZE;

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
            if (ci >= 384u) {
                break;
            }
            atomicStore(&wg_grad_acc[ci], 0u);
            ci = ci + TILE_THREADS;
        }
        if (lidx < seg_len) {
            let pid = sorted_pair_vals[r_start + seg_base + lidx];
            wg_seg_ids[lidx] = pid;
            wg_seg_ps[lidx] = proj_splats[pid];
        }
        workgroupBarrier();

        if (in_view && seg_base < last_contrib) {
            if (seg_rev < MAX_EXACT_CP_SEGS) {
                // Division-free exact forward checkpoint replay for segments `0..29` (frontmost 960 splats!)
                var cur_t = checkpoints[px_global * CP_STRIDE + seg_rev];
                if (cur_t >= min_t) {
                    var local_t: array<f32, 32>;
                    var local_a: array<f32, 32>;
                    var active_end = 0u;
                    for (var s = 0u; s < seg_len; s = s + 1u) {
                        local_t[s] = cur_t;
                        var a_val = 0.0;
                        if (cur_t >= min_t && (seg_base + s) < last_contrib) {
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

                            let d = p_center - ps.center_depth_op.xy;
                            let err_w = w_vis * px_l1;
                            let base_w = sr * PROJ_GRAD_STRIDE;
                            atomic_add_f32_wg(base_w + 6u, g_rgb.x);
                            atomic_add_f32_wg(base_w + 7u, g_rgb.y);
                            atomic_add_f32_wg(base_w + 8u, g_rgb.z);
                            atomic_add_f32_wg(base_w + 9u, err_w);
                            atomic_add_f32_wg(base_w + 10u, err_w * d.x);
                            atomic_add_f32_wg(base_w + 11u, err_w * d.y);

                            if (alpha < 0.99) {
                                let eff_op = max(ps.center_depth_op.w, 1e-5);
                                let g_op = g_alpha * (alpha / eff_op);
                                let g_p = g_alpha * alpha;
                                let ca = ps.conic_mip.x;
                                let cb = ps.conic_mip.y;
                                let cc = ps.conic_mip.z;

                                let g_cx = g_p * (ca * d.x + cb * d.y);
                                let g_cy = g_p * (cb * d.x + cc * d.y);
                                let g_ca = -0.5 * g_p * d.x * d.x;
                                let g_cb = -g_p * d.x * d.y;
                                let g_cc = -0.5 * g_p * d.y * d.y;

                                atomic_add_f32_wg(base_w + 0u, g_cx);
                                atomic_add_f32_wg(base_w + 1u, g_cy);
                                atomic_add_f32_wg(base_w + 2u, g_ca);
                                atomic_add_f32_wg(base_w + 3u, g_cb);
                                atomic_add_f32_wg(base_w + 4u, g_cc);
                                atomic_add_f32_wg(base_w + 5u, g_op);
                            }
                        }
                    }
                }
            } else {
                // Deep translucent tail (`seg >= 30`, beyond splat 960): exact reverse transmittance unrolling from `final_t`.
                var sr = min(seg_len, last_contrib - seg_base);
                loop {
                    if (sr == 0u) {
                        break;
                    }
                    sr = sr - 1u;
                    let ps = wg_seg_ps[sr];
                    let d = p_center - ps.center_depth_op.xy;
                    let power = -0.5 * (
                        ps.conic_mip.x * d.x * d.x
                        + 2.0 * ps.conic_mip.y * d.x * d.y
                        + ps.conic_mip.z * d.y * d.y
                    );
                    if (power <= 0.0 && power > -9.0) {
                        let alpha = min(0.99, ps.center_depth_op.w * exp2(power * LOG2_E));
                        if (alpha >= (1.0 / 255.0)) {
                            let t_before = tail_t / max(1.0 - alpha, 1e-4);
                            tail_t = t_before;
                            let col = ps.rgb_invz.xyz;
                            let w_vis = t_before * alpha;

                            let g_rgb = w_vis * dL_dC;
                            let g_alpha = dot(dL_dC, t_before * (col - c_suffix));
                            c_suffix = alpha * col + (1.0 - alpha) * c_suffix;

                            let err_w = w_vis * px_l1;
                            let base_w = sr * PROJ_GRAD_STRIDE;
                            atomic_add_f32_wg(base_w + 6u, g_rgb.x);
                            atomic_add_f32_wg(base_w + 7u, g_rgb.y);
                            atomic_add_f32_wg(base_w + 8u, g_rgb.z);
                            atomic_add_f32_wg(base_w + 9u, err_w);
                            atomic_add_f32_wg(base_w + 10u, err_w * d.x);
                            atomic_add_f32_wg(base_w + 11u, err_w * d.y);

                            if (alpha < 0.99) {
                                let eff_op = max(ps.center_depth_op.w, 1e-5);
                                let g_op = g_alpha * (alpha / eff_op);
                                let g_p = g_alpha * alpha;
                                let ca = ps.conic_mip.x;
                                let cb = ps.conic_mip.y;
                                let cc = ps.conic_mip.z;

                                atomic_add_f32_wg(base_w + 0u, g_p * (ca * d.x + cb * d.y));
                                atomic_add_f32_wg(base_w + 1u, g_p * (cb * d.x + cc * d.y));
                                atomic_add_f32_wg(base_w + 2u, -0.5 * g_p * d.x * d.x);
                                atomic_add_f32_wg(base_w + 3u, -g_p * d.x * d.y);
                                atomic_add_f32_wg(base_w + 4u, -0.5 * g_p * d.y * d.y);
                                atomic_add_f32_wg(base_w + 5u, g_op);
                            }
                        }
                    }
                }
            }
        }
        workgroupBarrier();

        // Flush ONE IEEE-754 `f32` partial sum per `(splat, component)` per tile to global `proj_grads`!
        var fi = lidx;
        let active_words = seg_len * PROJ_GRAD_STRIDE;
        loop {
            if (fi >= active_words) {
                break;
            }
            let raw_u = atomicLoad(&wg_grad_acc[fi]);
            if (raw_u != 0u) {
                let val_f = bitcast<f32>(raw_u);
                if (val_f != 0.0) {
                    let s_local = fi / PROJ_GRAD_STRIDE;
                    let comp = fi % PROJ_GRAD_STRIDE;
                    let pid = wg_seg_ids[s_local];
                    atomic_add_f32_global(pid * PROJ_GRAD_STRIDE + comp, val_f);
                }
            }
            fi = fi + TILE_THREADS;
        }
        workgroupBarrier();
    }
}
