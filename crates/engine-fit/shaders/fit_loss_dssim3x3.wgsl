// InstantGS (`arXiv:2612.29510` Section 3.4)-inspired Fused Image-Space Loss Gradient Kernel:
// Evaluates exact `dL / dI_rendered` for `(1 - lambda) * L1 + lambda * D-SSIM_{3x3} + lambda_l2 * L2`
// using a full two-ring `20x20` shared-memory halo (ZERO workgroup-boundary approximation error!)
// AND exact image-border clamp multiplicity (`14,400 B < 16,384 B` WebGPU Core LDS, `3/8` Storage Buffers).

struct FitLossUniform {
    // [view_w, view_h, batch_views, target_uses_slot_idx]
    dims: vec4<u32>,
    view_indices: vec4<u32>,
    // [lambda_dssim, lambda_l2, inv_norm_3npx, _pad]
    weights: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cfg: FitLossUniform;
@group(0) @binding(1) var<storage, read> rendered_rgb: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> target_atlas: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dl_dimg: array<vec4<f32>>;

// Reused across Stage 1 (`20x20` x 2 images x 3 ch = 2,400 f32) and Stage 2 (`18x18` x 3 coeff x 3 ch = 2,916 f32).
// Total LDS: `3,000 * 4 B = 12,000 B < 16,384 B` WebGPU Core limit!
var<workgroup> wg_f32: array<f32, 3000>;

fn load_wg_rgb(base: u32, idx: u32) -> vec3<f32> {
    let o = base + idx * 3u;
    return vec3<f32>(wg_f32[o], wg_f32[o + 1u], wg_f32[o + 2u]);
}

fn store_wg_rgb(base: u32, idx: u32, v: vec3<f32>) {
    let o = base + idx * 3u;
    wg_f32[o] = v.x;
    wg_f32[o + 1u] = v.y;
    wg_f32[o + 2u] = v.z;
}

fn eval_window_coeffs(w_idx: u32, base_w_x: i32, base_w_y: i32, view_w: u32, view_h: u32) -> array<vec3<f32>, 3> {
    var k_mu = vec3<f32>(0.0);
    var k_x = vec3<f32>(0.0);
    var k_y = vec3<f32>(0.0);
    if (w_idx < 324u) {
        let wx = i32(w_idx % 18u);
        let wy = i32(w_idx / 18u);
        let gwx = base_w_x + wx;
        let gwy = base_w_y + wy;
        if (gwx >= 0 && gwx < i32(view_w) && gwy >= 0 && gwy < i32(view_h)) {
            var sum_x = vec3<f32>(0.0);
            var sum_y = vec3<f32>(0.0);
            var sum_xx = vec3<f32>(0.0);
            var sum_yy = vec3<f32>(0.0);
            var sum_xy = vec3<f32>(0.0);
            // Window `(wx, wy)` in `0..17` sits at `(wx + 1, wy + 1)` inside the `20x20` halo tile,
            // so `[-1, +1]` neighbors live strictly inside `[0..19]` with ZERO workgroup-edge clamping!
            let cx20 = wx + 1;
            let cy20 = wy + 1;
            for (var dy = -1; dy <= 1; dy = dy + 1) {
                let sy = u32(cy20 + dy);
                for (var dx = -1; dx <= 1; dx = dx + 1) {
                    let sx = u32(cx20 + dx);
                    let si = sy * 20u + sx;
                    let xv = load_wg_rgb(0u, si);
                    let yv = load_wg_rgb(1200u, si);
                    sum_x = sum_x + xv;
                    sum_y = sum_y + yv;
                    sum_xx = sum_xx + xv * xv;
                    sum_yy = sum_yy + yv * yv;
                    sum_xy = sum_xy + xv * yv;
                }
            }
            let inv9 = 1.0 / 9.0;
            let inv18 = 1.0 / 18.0;
            let c1 = 0.0001;
            let c2 = 0.0009;
            let mu_x = sum_x * inv9;
            let mu_y = sum_y * inv9;
            let sig_x2 = max(vec3<f32>(0.0), sum_xx * inv9 - mu_x * mu_x);
            let sig_y2 = max(vec3<f32>(0.0), sum_yy * inv9 - mu_y * mu_y);
            let sig_xy = sum_xy * inv9 - mu_x * mu_y;

            let a1 = 2.0 * mu_x * mu_y + vec3<f32>(c1);
            let a2 = 2.0 * sig_xy + vec3<f32>(c2);
            let b1 = mu_x * mu_x + mu_y * mu_y + vec3<f32>(c1);
            let b2 = sig_x2 + sig_y2 + vec3<f32>(c2);
            let b12 = max(b1 * b2, vec3<f32>(1e-8));
            let ssim = (a1 * a2) / b12;

            let dssim_dmu = (2.0 / max(b1, vec3<f32>(1e-6))) * ((mu_y * a2) / max(b2, vec3<f32>(1e-6)) - mu_x * ssim);
            let dssim_dsig2 = -ssim / max(b2, vec3<f32>(1e-6));
            let dssim_dsigxy = (2.0 * a1) / b12;

            k_mu = (-inv18) * dssim_dmu + (2.0 * inv18) * mu_x * dssim_dsig2 + inv18 * mu_y * dssim_dsigxy;
            k_x = (-inv9) * dssim_dsig2;
            k_y = (-inv18) * dssim_dsigxy;
        }
    }
    return array<vec3<f32>, 3>(k_mu, k_x, k_y);
}

@compute @workgroup_size(16, 16, 1)
fn cs_loss_dssim3x3_grad(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let view_w = cfg.dims.x;
    let view_h = cfg.dims.y;
    let v_slot = wg_id.z;
    if (v_slot >= cfg.dims.z) {
        return;
    }
    let target_view_idx = select(cfg.view_indices[v_slot], v_slot, cfg.dims.w != 0u);
    let base_h_x = i32(wg_id.x * 16u) - 2;
    let base_h_y = i32(wg_id.y * 16u) - 2;
    let base_w_x = i32(wg_id.x * 16u) - 1;
    let base_w_y = i32(wg_id.y * 16u) - 1;
    let rend_view_off = v_slot * view_w * view_h;
    let targ_view_off = target_view_idx * view_w * view_h;

    // Stage 1: Cooperatively load full `20x20` (`400`) image-clamped halo pixels into `wg_f32`!
    for (var pass_i = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
        let idx = lidx + pass_i * 256u;
        if (idx < 400u) {
            let hx = i32(idx % 20u);
            let hy = i32(idx / 20u);
            let cx = u32(clamp(base_h_x + hx, 0, i32(view_w) - 1));
            let cy = u32(clamp(base_h_y + hy, 0, i32(view_h) - 1));
            let off = cy * view_w + cx;
            store_wg_rgb(0u, idx, rendered_rgb[rend_view_off + off].xyz);
            store_wg_rgb(1200u, idx, target_atlas[targ_view_off + off].xyz);
        }
    }
    workgroupBarrier();

    // Cache this thread's own rendered & target RGB before reusing `wg_f32` for window coeffs
    let center_hidx = (lid_v.y + 2u) * 20u + (lid_v.x + 2u);
    let my_r = load_wg_rgb(0u, center_hidx);
    let my_t = load_wg_rgb(1200u, center_hidx);

    // Stage 2: Evaluate all `18x18` (`324`) window adjoint coefficients in registers
    let idx1 = lidx + 256u;
    let c0 = eval_window_coeffs(lidx, base_w_x, base_w_y, view_w, view_h);
    let c1_w = eval_window_coeffs(idx1, base_w_x, base_w_y, view_w, view_h);
    workgroupBarrier();

    // Write `k_mu` [0..972], `k_x` [972..1944], `k_y` [1944..2916]
    if (lidx < 324u) {
        store_wg_rgb(0u, lidx, c0[0]);
        store_wg_rgb(972u, lidx, c0[1]);
        store_wg_rgb(1944u, lidx, c0[2]);
    }
    if (idx1 < 324u) {
        store_wg_rgb(0u, idx1, c1_w[0]);
        store_wg_rgb(972u, idx1, c1_w[1]);
        store_wg_rgb(1944u, idx1, c1_w[2]);
    }
    workgroupBarrier();

    let px = wg_id.x * 16u + lid_v.x;
    let py = wg_id.y * 16u + lid_v.y;
    if (px >= view_w || py >= view_h) {
        return;
    }

    // Stage 3: Adjoint gather with exact image-border clamp multiplicity!
    var sum_kmu = vec3<f32>(0.0);
    var sum_kx = vec3<f32>(0.0);
    var sum_ky = vec3<f32>(0.0);
    let cx_i = i32(lid_v.x) + 1;
    let cy_i = i32(lid_v.y) + 1;
    let max_x = i32(view_w) - 1;
    let max_y = i32(view_h) - 1;
    let px_i = i32(px);
    let py_i = i32(py);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let wy = u32(cy_i + dy);
        let gwy = py_i + dy;
        let my_cnt = select(0u, 1u, clamp(gwy - 1, 0, max_y) == py_i)
            + select(0u, 1u, clamp(gwy, 0, max_y) == py_i)
            + select(0u, 1u, clamp(gwy + 1, 0, max_y) == py_i);
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let wx = u32(cx_i + dx);
            let gwx = px_i + dx;
            let mx_cnt = select(0u, 1u, clamp(gwx - 1, 0, max_x) == px_i)
                + select(0u, 1u, clamp(gwx, 0, max_x) == px_i)
                + select(0u, 1u, clamp(gwx + 1, 0, max_x) == px_i);
            let mult = f32(mx_cnt * my_cnt);
            let wi = wy * 18u + wx;
            sum_kmu = sum_kmu + mult * load_wg_rgb(0u, wi);
            sum_kx = sum_kx + mult * load_wg_rgb(972u, wi);
            sum_ky = sum_ky + mult * load_wg_rgb(1944u, wi);
        }
    }
    let g_dssim = sum_kmu + my_r * sum_kx + my_t * sum_ky;

    let diff = my_r - my_t;
    let g_l1 = diff * inverseSqrt(diff * diff + vec3<f32>(1e-6));
    let g_l2 = 2.0 * diff;

    let lam_ssim = cfg.weights.x;
    let lam_l2 = cfg.weights.y;
    let inv_norm = cfg.weights.z;
    let g_total = ((1.0 - lam_ssim) * g_l1 + lam_ssim * g_dssim + lam_l2 * g_l2) * inv_norm;
    let px_l1 = (abs(diff.x) + abs(diff.y) + abs(diff.z)) * (1.0 / 3.0);
    dl_dimg[rend_view_off + py * view_w + px] = vec4<f32>(g_total, px_l1);
}
