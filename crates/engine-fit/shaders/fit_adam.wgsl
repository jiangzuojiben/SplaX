// InstantGS (`arXiv:2612.29510`)-inspired Fused 2D->3D EWA Chain Rule + In-Kernel Sparse AdamW:
// - Direct IEEE-754 `f32` gradients (zero fixed-point overflow or small-grad quantization!)
// - Exact `dSigma_2D / d(x_c, y_c, z_c)` via projection Jacobian `J` (matching Inria `backward.cu:220-248`)
// - Exact `d(mip_comp) / d(a0, b, c0)` when mip compensation is unsaturated (`0.05 < det_raw/det < 1.0`)
// - 3D local principal-frame error probe centroid accumulator for `3x3x3` Selective Child Creation
// - Strictly `6/8` WebGPU Core Storage Buffers and 2D workgroup dispatch `<= 65535`!

const PROJ_GRAD_STRIDE: u32 = 12u;

struct FitStepUniform {
    dims: vec4<u32>,
    counts: vec4<u32>,
    view_indices: vec4<u32>,
    misc: vec4<u32>,
    bg_rgb: vec4<f32>,
    lrs_a: vec4<f32>,    // [lr_pos, lr_logit_op, lr_log_scale, lr_rot]
    lrs_b: vec4<f32>,    // [lr_rgb, beta1, beta2, eps]
    loss_reg: vec4<f32>, // [lambda_dssim, lambda_l2, reg_scale, reg_entropy]
};

struct FitCameraGpu {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    intrinsics: vec4<f32>,
    clip: vec4<f32>,
};

struct TrainSplat {
    pos_logit_op: vec4<f32>,
    log_scale_pad: vec4<f32>,
    rot_quat: vec4<f32>,
    rgb_probe: vec4<f32>,
};

struct FitProjSplat {
    center_depth_op: vec4<f32>,
    conic_mip: vec4<f32>,
    rgb_invz: vec4<f32>,
    cam_xy_t: vec4<f32>,
};

@group(0) @binding(0) var<uniform> adam_cfg: FitStepUniform;
@group(0) @binding(1) var<storage, read> adam_cameras: array<FitCameraGpu>;
@group(0) @binding(2) var<storage, read> adam_proj_splats: array<FitProjSplat>;
@group(0) @binding(3) var<storage, read> adam_proj_grads_ro: array<f32>;
@group(0) @binding(4) var<storage, read_write> train_splats: array<TrainSplat>;
@group(0) @binding(5) var<storage, read_write> adam_moments: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> probe_stats: array<vec4<f32>>;

fn linear_wg_id(wg_id: vec3<u32>, num_wgs: vec3<u32>) -> u32 {
    return wg_id.y * num_wgs.x + wg_id.x;
}

fn adam_quat_to_mat3(q_in: vec4<f32>) -> mat3x3<f32> {
    let len2 = dot(q_in, q_in);
    let q = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), q_in * inverseSqrt(len2), len2 > 1e-12);
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    return mat3x3<f32>(
        vec3<f32>(1.0 - (y * y2 + z * z2), x * y2 + w * z2, x * z2 - w * y2),
        vec3<f32>(x * y2 - w * z2, 1.0 - (x * x2 + z * z2), y * z2 + w * x2),
        vec3<f32>(x * z2 + w * y2, y * z2 - w * x2, 1.0 - (x * x2 + y * y2)),
    );
}

fn select_view_idx(v_idx: vec4<u32>, slot: u32) -> u32 {
    return select(
        select(v_idx.x, v_idx.y, slot == 1u),
        select(v_idx.z, v_idx.w, slot == 3u),
        slot >= 2u,
    );
}

@compute @workgroup_size(256, 1, 1)
fn cs_fused_sparse_adamw(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let sid = linear_wg_id(wg_id, num_wgs) * 256u + lid_v.x;
    let n_splats = adam_cfg.counts.x;
    if (sid >= n_splats) {
        return;
    }

    let sp = train_splats[sid];
    let logit_op = clamp(sp.pos_logit_op.w, -12.0, 12.0);
    let raw_op = 1.0 / (1.0 + exp(-logit_op));
    let dsig_op = raw_op * (1.0 - raw_op);
    let s = exp(clamp(sp.log_scale_pad.xyz, vec3<f32>(-7.5), vec3<f32>(2.5)));
    let q_len2 = dot(sp.rot_quat, sp.rot_quat);
    let q = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), sp.rot_quat * inverseSqrt(q_len2), q_len2 > 1e-12);
    let rot = adam_quat_to_mat3(q);
    let m_col0 = rot[0] * s.x;
    let m_col1 = rot[1] * s.y;
    let m_col2 = rot[2] * s.z;
    let m_mat = mat3x3<f32>(m_col0, m_col1, m_col2);
    let sigma3d = m_mat * transpose(m_mat);

    var g_pos = vec3<f32>(0.0);
    var g_logit_op = 0.0;
    var gs_c0 = vec3<f32>(0.0);
    var gs_c1 = vec3<f32>(0.0);
    var gs_c2 = vec3<f32>(0.0);
    var g_rgb = vec3<f32>(0.0);
    var probe_add = 0.0;
    var probe_dir_local = vec3<f32>(0.0);
    var any_vis = false;

    let batch_v = adam_cfg.counts.y;
    let batch_px_f = max(f32(adam_cfg.dims.x * adam_cfg.dims.y * batch_v), 1.0);
    let grad_scale = 1.0 / (3.0 * batch_px_f);
    let probe_scale = 1.0 / batch_px_f;

    for (var v = 0u; v < batch_v; v = v + 1u) {
        let pid = v * n_splats + sid;
        let ps = adam_proj_splats[pid];
        if (ps.center_depth_op.w <= 0.0) {
            continue;
        }
        let gbase = pid * PROJ_GRAD_STRIDE;
        let raw0 = adam_proj_grads_ro[gbase + 0u];
        let raw1 = adam_proj_grads_ro[gbase + 1u];
        let raw2 = adam_proj_grads_ro[gbase + 2u];
        let raw3 = adam_proj_grads_ro[gbase + 3u];
        let raw4 = adam_proj_grads_ro[gbase + 4u];
        let raw5 = adam_proj_grads_ro[gbase + 5u];
        let raw6 = adam_proj_grads_ro[gbase + 6u];
        let raw7 = adam_proj_grads_ro[gbase + 7u];
        let raw8 = adam_proj_grads_ro[gbase + 8u];
        let raw9 = adam_proj_grads_ro[gbase + 9u];
        let raw10 = adam_proj_grads_ro[gbase + 10u];
        let raw11 = adam_proj_grads_ro[gbase + 11u];

        let mag_sum = abs(raw0) + abs(raw1) + abs(raw2) + abs(raw3) + abs(raw4)
            + abs(raw5) + abs(raw6) + abs(raw7) + abs(raw8);
        if (mag_sum <= 0.0 || mag_sum != mag_sum) {
            continue;
        }
        any_vis = true;

        let g_cx = raw0 * grad_scale;
        let g_cy = raw1 * grad_scale;
        let g_ca = raw2 * grad_scale;
        let g_cb = raw3 * grad_scale;
        let g_cc = raw4 * grad_scale;
        let g_eff_op = raw5 * grad_scale;
        g_rgb = g_rgb + vec3<f32>(raw6, raw7, raw8) * grad_scale;
        let p_w = raw9 * probe_scale;
        probe_add = probe_add + p_w;

        let mip_comp = ps.conic_mip.w;
        g_logit_op = g_logit_op + g_eff_op * mip_comp * dsig_op;

        let cam_idx = select_view_idx(adam_cfg.view_indices, v);
        let cam = adam_cameras[cam_idx];
        let fx = cam.intrinsics.x;
        let fy = cam.intrinsics.y;
        let z_c = ps.center_depth_op.z;
        let inv_z = ps.rgb_invz.w;
        let inv_z2 = inv_z * inv_z;
        let x_c = ps.cam_xy_t.x;
        let y_c = ps.cam_xy_t.y;
        let tx = ps.cam_xy_t.z;
        let ty = ps.cam_xy_t.w;

        let w_t = mat3x3<f32>(cam.row0.xyz, cam.row1.xyz, cam.row2.xyz);
        let w_mat = transpose(w_t);
        let cov_cam = w_mat * sigma3d * w_t;

        // Back-project weighted image-space error centroid into local 3D principal frame (`3x3x3` probe!)
        if (raw9 > 1e-8) {
            let mean_dx = clamp(raw10 / raw9, -64.0, 64.0);
            let mean_dy = clamp(raw11 / raw9, -64.0, 64.0);
            let off_cam = vec3<f32>((mean_dx / max(fx, 1.0)) * z_c, (mean_dy / max(fy, 1.0)) * z_c, 0.0);
            let off_world = w_t * off_cam;
            let off_local = vec3<f32>(
                dot(rot[0], off_world) / max(s.x, 1e-4),
                dot(rot[1], off_world) / max(s.y, 1e-4),
                dot(rot[2], off_world) / max(s.z, 1e-4),
            );
            probe_dir_local = probe_dir_local + clamp(off_local, vec3<f32>(-2.0), vec3<f32>(2.0)) * p_w;
        }

        // Scalar expansion of `G_cov2d_conic = -C_inv * G_inv * C_inv` (symmetric 2x2):
        let ca = ps.conic_mip.x;
        let cb = ps.conic_mip.y;
        let cc = ps.conic_mip.z;
        let h_cb = 0.5 * g_cb;
        let t00 = g_ca * ca + h_cb * cb;
        let t01 = g_ca * cb + h_cb * cc;
        let t10 = h_cb * ca + g_cc * cb;
        let t11 = h_cb * cb + g_cc * cc;
        var g00 = -(ca * t00 + cb * t10);
        var g_off = -(ca * t01 + cb * t11);
        var g11 = -(cb * t01 + cc * t11);

        let j0 = vec3<f32>(fx * inv_z, 0.0, -fx * tx * inv_z);
        let j1 = vec3<f32>(0.0, fy * inv_z, -fy * ty * inv_z);
        let cj0 = cov_cam * j0;
        let cj1 = cov_cam * j1;

        // Exact derivative of unsaturated `mip_comp = sqrt(det_raw / det)` wrt `(a0, b, c0)`!
        let a0 = dot(j0, cj0);
        let b0 = dot(j0, cj1);
        let c0 = dot(j1, cj1);
        let det_raw = max(a0 * c0 - b0 * b0, 0.0);
        let a_reg = a0 + 0.3;
        let c_reg = c0 + 0.3;
        let det_reg = max(a_reg * c_reg - b0 * b0, 1e-8);
        let ratio = det_raw / det_reg;
        if (det_raw > 0.0 && ratio > 0.05 && ratio < 1.0) {
            let dm = (g_eff_op * raw_op) / (2.0 * max(mip_comp, 1e-4) * det_reg);
            g00 = g00 + dm * (c0 - ratio * c_reg);
            g11 = g11 + dm * (a0 - ratio * a_reg);
            g_off = g_off - dm * b0 * (1.0 - ratio);
        }

        // Exact `dL / dJ = 2 * G_cov2d * J * cov_cam` -> propagate `dJ / d(x_c, y_c, z_c)` into `g_pos`!
        let dj0 = 2.0 * (g00 * cj0 + g_off * cj1);
        let dj1 = 2.0 * (g_off * cj0 + g11 * cj1);
        let lim_x = 1.3 * max(cam.clip.z, 0.1);
        let lim_y = 1.3 * max(cam.clip.w, 0.1);
        let unclamped_x = abs(x_c * inv_z) <= lim_x;
        let unclamped_y = abs(y_c * inv_z) <= lim_y;

        var g_xc = g_cx * fx * inv_z;
        var g_yc = g_cy * fy * inv_z;
        var g_zc = -(g_cx * fx * x_c + g_cy * fy * y_c) * inv_z2;

        g_xc = g_xc + select(0.0, -dj0.z * fx * inv_z2, unclamped_x);
        g_yc = g_yc + select(0.0, -dj1.z * fy * inv_z2, unclamped_y);
        let dz_cov = (-dj0.x * fx
            + dj0.z * (select(1.0, 2.0, unclamped_x) * fx * tx)
            - dj1.y * fy
            + dj1.z * (select(1.0, 2.0, unclamped_y) * fy * ty)) * inv_z2;
        g_zc = g_zc + dz_cov;

        g_pos = g_pos + w_t * vec3<f32>(g_xc, g_yc, g_zc);

        // Propagate `G_cov2d` into `dL / dSigma_3D = W^T * (J^T * G_cov2d * J) * W`
        let g_cov_cam = mat3x3<f32>(
            j0 * (g00 * j0.x + g_off * j1.x) + j1 * (g_off * j0.x + g11 * j1.x),
            j0 * (g00 * j0.y + g_off * j1.y) + j1 * (g_off * j0.y + g11 * j1.y),
            j0 * (g00 * j0.z + g_off * j1.z) + j1 * (g_off * j0.z + g11 * j1.z),
        );
        let ds3d = w_t * g_cov_cam * w_mat;
        gs_c0 = gs_c0 + ds3d[0];
        gs_c1 = gs_c1 + ds3d[1];
        gs_c2 = gs_c2 + ds3d[2];
    }

    if (!any_vis) {
        return;
    }

    let s01 = 0.5 * (gs_c0.y + gs_c1.x);
    let s02 = 0.5 * (gs_c0.z + gs_c2.x);
    let s12 = 0.5 * (gs_c1.z + gs_c2.y);
    let g_sig_sym = mat3x3<f32>(
        vec3<f32>(gs_c0.x, s01, s02),
        vec3<f32>(s01, gs_c1.y, s12),
        vec3<f32>(s02, s12, gs_c2.z),
    );
    let gm0 = 2.0 * (g_sig_sym * m_col0);
    let gm1 = 2.0 * (g_sig_sym * m_col1);
    let gm2 = 2.0 * (g_sig_sym * m_col2);

    let g_log_scale = vec3<f32>(dot(m_col0, gm0), dot(m_col1, gm1), dot(m_col2, gm2));

    let gr0 = gm0 * s.x;
    let gr1 = gm1 * s.y;
    let gr2 = gm2 * s.z;
    let gr00 = gr0.x; let gr10 = gr0.y; let gr20 = gr0.z;
    let gr01 = gr1.x; let gr11 = gr1.y; let gr21 = gr1.z;
    let gr02 = gr2.x; let gr12 = gr2.y; let gr22 = gr2.z;
    let qx = q.x; let qy = q.y; let qz = q.z; let qw = q.w;
    let g_qx = 2.0 * (-2.0 * qx * (gr11 + gr22) + qy * (gr10 + gr01) + qz * (gr20 + gr02) + qw * (gr21 - gr12));
    let g_qy = 2.0 * (qx * (gr10 + gr01) - 2.0 * qy * (gr00 + gr22) + qz * (gr21 + gr12) + qw * (gr02 - gr20));
    let g_qz = 2.0 * (qx * (gr20 + gr02) + qy * (gr21 + gr12) - 2.0 * qz * (gr00 + gr11) + qw * (gr10 - gr01));
    let g_qw = 2.0 * (qx * (gr21 - gr12) + qy * (gr02 - gr20) + qz * (gr10 - gr01));
    let g_q_raw = vec4<f32>(g_qx, g_qy, g_qz, g_qw);
    let g_quat = g_q_raw - q * dot(q, g_q_raw);

    let reg_ent = adam_cfg.loss_reg.w / max(f32(n_splats), 1.0);
    if (reg_ent > 0.0) {
        let o_c = clamp(raw_op, 1e-4, 1.0 - 1e-4);
        let dh_do = log((1.0 - o_c) / o_c);
        g_logit_op = g_logit_op + reg_ent * dh_do * dsig_op;
    }

    let m_base = sid * 8u;
    let m0 = adam_moments[m_base + 0u];
    let m1 = adam_moments[m_base + 1u];
    let m2 = adam_moments[m_base + 2u];
    let m3 = adam_moments[m_base + 3u];
    let v0 = max(vec4<f32>(0.0), adam_moments[m_base + 4u]);
    let v1 = max(vec4<f32>(0.0), adam_moments[m_base + 5u]);
    let v2 = max(vec4<f32>(0.0), adam_moments[m_base + 6u]);
    let v3 = max(vec4<f32>(0.0), adam_moments[m_base + 7u]);

    let beta1 = adam_cfg.lrs_b.y;
    let beta2 = adam_cfg.lrs_b.z;
    let eps = adam_cfg.lrs_b.w;
    let step_f = f32(max(adam_cfg.counts.w, 1u));
    let bc1 = 1.0 / max(1.0 - pow(beta1, step_f), 1e-6);
    let bc2 = 1.0 / max(1.0 - pow(beta2, step_f), 1e-6);
    let ob1 = 1.0 - beta1;
    let ob2 = 1.0 - beta2;

    let m_pos = beta1 * m0.xyz + ob1 * g_pos;
    let v_pos = beta2 * v0.xyz + ob2 * (g_pos * g_pos);
    let m_op = beta1 * m0.w + ob1 * g_logit_op;
    let v_op = beta2 * v0.w + ob2 * (g_logit_op * g_logit_op);

    let m_sc = beta1 * m1.xyz + ob1 * g_log_scale;
    let v_sc = beta2 * v1.xyz + ob2 * (g_log_scale * g_log_scale);
    let m_qt = beta1 * vec4<f32>(m1.w, m2.x, m2.y, m2.z) + ob1 * g_quat;
    let v_qt = beta2 * vec4<f32>(v1.w, v2.x, v2.y, v2.z) + ob2 * (g_quat * g_quat);

    let m_col = beta1 * vec3<f32>(m2.w, m3.x, m3.y) + ob1 * g_rgb;
    let v_col = beta2 * vec3<f32>(v2.w, v3.x, v3.y) + ob2 * (g_rgb * g_rgb);

    let step_pos = (m_pos * bc1) / (sqrt(v_pos * bc2) + vec3<f32>(eps));
    let step_op = (m_op * bc1) / (sqrt(v_op * bc2) + eps);
    let step_sc = (m_sc * bc1) / (sqrt(v_sc * bc2) + vec3<f32>(eps));
    let step_qt = (m_qt * bc1) / (sqrt(v_qt * bc2) + vec4<f32>(eps));
    let step_col = (m_col * bc1) / (sqrt(v_col * bc2) + vec3<f32>(eps));

    let lr_pos = adam_cfg.lrs_a.x;
    let lr_op = adam_cfg.lrs_a.y;
    let lr_sc = adam_cfg.lrs_a.z;
    let lr_rot = adam_cfg.lrs_a.w;
    let lr_rgb = adam_cfg.lrs_b.x;
    let reg_sc = adam_cfg.loss_reg.z;

    let new_pos = sp.pos_logit_op.xyz - lr_pos * step_pos;
    let new_op = clamp(sp.pos_logit_op.w - lr_op * step_op, -10.0, 10.0);
    let new_sc = clamp(
        sp.log_scale_pad.xyz - lr_sc * step_sc - (lr_sc * reg_sc) * max(sp.log_scale_pad.xyz + vec3<f32>(3.5), vec3<f32>(0.0)),
        vec3<f32>(-7.5),
        vec3<f32>(2.5),
    );
    let q_upd = q - lr_rot * step_qt;
    let q_upd_l2 = dot(q_upd, q_upd);
    let new_qt = select(q, q_upd * inverseSqrt(q_upd_l2), q_upd_l2 > 1e-12);
    let new_rgb = clamp(sp.rgb_probe.xyz - lr_rgb * step_col, vec3<f32>(0.0), vec3<f32>(1.25));

    let fisher_v = v_op * bc2;
    let probe_ema = 0.85 * sp.rgb_probe.w + 0.15 * probe_add;
    let prev_ps = probe_stats[sid];
    let norm_dir = select(vec3<f32>(0.0), probe_dir_local / max(probe_add, 1e-8), probe_add > 1e-8);
    let next_dir = 0.85 * prev_ps.xyz + 0.15 * norm_dir;

    train_splats[sid] = TrainSplat(
        vec4<f32>(new_pos, new_op),
        vec4<f32>(new_sc, fisher_v),
        new_qt,
        vec4<f32>(new_rgb, probe_ema),
    );
    probe_stats[sid] = vec4<f32>(next_dir, probe_ema);

    adam_moments[m_base + 0u] = vec4<f32>(m_pos, m_op);
    adam_moments[m_base + 1u] = vec4<f32>(m_sc, m_qt.x);
    adam_moments[m_base + 2u] = vec4<f32>(m_qt.y, m_qt.z, m_qt.w, m_col.x);
    adam_moments[m_base + 3u] = vec4<f32>(m_col.y, m_col.z, 0.0, 0.0);
    adam_moments[m_base + 4u] = vec4<f32>(v_pos, v_op);
    adam_moments[m_base + 5u] = vec4<f32>(v_sc, v_qt.x);
    adam_moments[m_base + 6u] = vec4<f32>(v_qt.y, v_qt.z, v_qt.w, v_col.x);
    adam_moments[m_base + 7u] = vec4<f32>(v_col.y, v_col.z, 0.0, 0.0);
}
