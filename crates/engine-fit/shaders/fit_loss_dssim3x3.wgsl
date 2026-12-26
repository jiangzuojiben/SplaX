// InstantGS (`arXiv:2612.29510` Section 3.4)-inspired Fused Image-Space Loss Gradient Kernel:
// Evaluates `dL / dI_rendered` directly for `(1 - lambda) * L1 + lambda * D-SSIM_{3x3} + lambda_l2 * L2`
// inside an `18x18` halo shared-memory tile (`15,552 B < 16,384 B` WebGPU limit, `3/8` Storage Buffers,
// 16B-aligned `vec4<f32>` workgroup arrays & zero dynamic local-array indexing for DX12 DXC safety!).

struct FitLossUniform {
    // [view_w, view_h, batch_views, _pad]
    dims: vec4<u32>,
    view_indices: vec4<u32>,
    // [lambda_dssim, lambda_l2, inv_norm_3npx, _pad]
    weights: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cfg: FitLossUniform;
@group(0) @binding(1) var<storage, read> rendered_rgb: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> target_atlas: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dl_dimg: array<vec4<f32>>;

// `3 * 324 * 16 B = 15,552 B` (< 16,384 B WebGPU Core `max_compute_workgroup_storage_size`!)
var<workgroup> wg_a: array<vec4<f32>, 324>;
var<workgroup> wg_b: array<vec4<f32>, 324>;
var<workgroup> wg_ky: array<vec4<f32>, 324>;

fn eval_window_coeffs(w_idx: u32, base_x: i32, base_y: i32, view_w: u32, view_h: u32) -> array<vec3<f32>, 3> {
    var k_mu = vec3<f32>(0.0);
    var k_x = vec3<f32>(0.0);
    var k_y = vec3<f32>(0.0);
    if (w_idx < 324u) {
        let wx = i32(w_idx % 18u);
        let wy = i32(w_idx / 18u);
        let gwx = base_x + wx;
        let gwy = base_y + wy;
        if (gwx >= 0 && gwx < i32(view_w) && gwy >= 0 && gwy < i32(view_h)) {
            var sum_x = vec3<f32>(0.0);
            var sum_y = vec3<f32>(0.0);
            var sum_xx = vec3<f32>(0.0);
            var sum_yy = vec3<f32>(0.0);
            var sum_xy = vec3<f32>(0.0);
            for (var dy = -1; dy <= 1; dy = dy + 1) {
                let sy = u32(clamp(wy + dy, 0, 17));
                for (var dx = -1; dx <= 1; dx = dx + 1) {
                    let sx = u32(clamp(wx + dx, 0, 17));
                    let si = sy * 18u + sx;
                    let xv = wg_a[si].xyz;
                    let yv = wg_b[si].xyz;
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
    let target_view_idx = cfg.view_indices[v_slot];
    let base_x = i32(wg_id.x * 16u) - 1;
    let base_y = i32(wg_id.y * 16u) - 1;
    let rend_view_off = v_slot * view_w * view_h;
    let targ_view_off = target_view_idx * view_w * view_h;

    if (lidx < 324u) {
        let hx0 = i32(lidx % 18u);
        let hy0 = i32(lidx / 18u);
        let cx0 = u32(clamp(base_x + hx0, 0, i32(view_w) - 1));
        let cy0 = u32(clamp(base_y + hy0, 0, i32(view_h) - 1));
        let off0 = cy0 * view_w + cx0;
        wg_a[lidx] = vec4<f32>(rendered_rgb[rend_view_off + off0].xyz, 0.0);
        wg_b[lidx] = vec4<f32>(target_atlas[targ_view_off + off0].xyz, 0.0);
    }
    let idx1 = lidx + 256u;
    if (idx1 < 324u) {
        let hx1 = i32(idx1 % 18u);
        let hy1 = i32(idx1 / 18u);
        let cx1 = u32(clamp(base_x + hx1, 0, i32(view_w) - 1));
        let cy1 = u32(clamp(base_y + hy1, 0, i32(view_h) - 1));
        let off1 = cy1 * view_w + cx1;
        wg_a[idx1] = vec4<f32>(rendered_rgb[rend_view_off + off1].xyz, 0.0);
        wg_b[idx1] = vec4<f32>(target_atlas[targ_view_off + off1].xyz, 0.0);
    }
    workgroupBarrier();

    let center_hidx = (lid_v.y + 1u) * 18u + (lid_v.x + 1u);
    let my_r = wg_a[center_hidx].xyz;
    let my_t = wg_b[center_hidx].xyz;

    let c0 = eval_window_coeffs(lidx, base_x, base_y, view_w, view_h);
    let c1_w = eval_window_coeffs(idx1, base_x, base_y, view_w, view_h);
    workgroupBarrier();

    if (lidx < 324u) {
        wg_a[lidx] = vec4<f32>(c0[0], 0.0);
        wg_b[lidx] = vec4<f32>(c0[1], 0.0);
        wg_ky[lidx] = vec4<f32>(c0[2], 0.0);
    }
    if (idx1 < 324u) {
        wg_a[idx1] = vec4<f32>(c1_w[0], 0.0);
        wg_b[idx1] = vec4<f32>(c1_w[1], 0.0);
        wg_ky[idx1] = vec4<f32>(c1_w[2], 0.0);
    }
    workgroupBarrier();

    let px = wg_id.x * 16u + lid_v.x;
    let py = wg_id.y * 16u + lid_v.y;
    if (px >= view_w || py >= view_h) {
        return;
    }

    var sum_kmu = vec3<f32>(0.0);
    var sum_kx = vec3<f32>(0.0);
    var sum_ky = vec3<f32>(0.0);
    let cx_i = i32(lid_v.x) + 1;
    let cy_i = i32(lid_v.y) + 1;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let wy = u32(cy_i + dy);
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let wx = u32(cx_i + dx);
            let wi = wy * 18u + wx;
            sum_kmu = sum_kmu + wg_a[wi].xyz;
            sum_kx = sum_kx + wg_b[wi].xyz;
            sum_ky = sum_ky + wg_ky[wi].xyz;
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
