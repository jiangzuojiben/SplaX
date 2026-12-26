// InstantGS (`arXiv:2612.29510`)-inspired Differentiable 3DGS Forward Projection,
// Closed-Form `16x8` Scanline Ellipse-Tile Walk, Shared-Memory Front-to-Back Tile Sort,
// and Segmented Checkpoint Alpha Blending (`7/8` WebGPU Core Storage Buffers, `<= 4 KB` LDS).

const TILE_W: u32 = 16u;
const TILE_H: u32 = 8u;
const TILE_THREADS: u32 = 128u;
const MAX_TILE_SPLATS: u32 = 256u;
const SEG_SIZE: u32 = 32u;
const MAX_SEGMENTS: u32 = 8u; // 256 / 32 = 8 checkpoints per pixel
const LOG2_E: f32 = 1.44269504089;

struct FitStepUniform {
    // [view_w, view_h, tiles_x, tiles_y]
    dims: vec4<u32>,
    // [num_splats, batch_views, total_tiles, step_t]
    counts: vec4<u32>,
    // Active camera indices in `cameras[]` for up to 4 simultaneously batched views
    view_indices: vec4<u32>,
    // [bg_r, bg_g, bg_b, min_transmittance]
    bg_rgb: vec4<f32>,
    // [lr_pos, lr_logit_op, lr_log_scale, lr_rot]
    lrs_a: vec4<f32>,
    // [lr_rgb, beta1, beta2, eps]
    lrs_b: vec4<f32>,
    // [lambda_dssim, lambda_l2, reg_scale, reg_entropy]
    loss_reg: vec4<f32>,
};

// Y-down pinhole camera frame: `x_c = dot(row0, [p,1])`, `y_c = dot(row1, [p,1])`, `z_c = dot(row2, [p,1]) > 0`,
// `u_px = fx * (x_c / z_c) + cx`, `v_px = fy * (y_c / z_c) + cy`.
struct FitCameraGpu {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    // [fx, fy, cx, cy]
    intrinsics: vec4<f32>,
    // [near, far, tan_half_fov_x, tan_half_fov_y]
    clip: vec4<f32>,
};

struct TrainSplat {
    pos_logit_op: vec4<f32>,  // [px, py, pz, logit_opacity]
    log_scale_pad: vec4<f32>, // [lsx, lsy, lsz, fisher_v_op]
    rot_quat: vec4<f32>,      // [qx, qy, qz, qw]
    rgb_probe: vec4<f32>,     // [r, g, b, probe_err_accum]
};

struct FitProjSplat {
    center_depth_op: vec4<f32>, // [cx_px, cy_px, z_cam, eff_opacity] (`eff_opacity <= 0.0` = culled)
    conic_mip: vec4<f32>,       // [conic_a, conic_b, conic_c, mip_comp]
    rgb_invz: vec4<f32>,        // [r, g, b, inv_z]
    cam_xy_t: vec4<f32>,        // [x_c, y_c, tx_clamped, ty_clamped]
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

@group(0) @binding(0) var<uniform> cfg: FitStepUniform;
@group(0) @binding(1) var<storage, read> cameras: array<FitCameraGpu>;
@group(0) @binding(2) var<storage, read> splats: array<TrainSplat>;
@group(0) @binding(3) var<storage, read_write> proj_splats: array<FitProjSplat>;
@group(0) @binding(4) var<storage, read_write> tile_counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> tile_entries: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> checkpoints: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> rendered_rgb: array<vec4<f32>>;

fn quat_to_mat3(q_in: vec4<f32>) -> mat3x3<f32> {
    let len2 = dot(q_in, q_in);
    let q = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), q_in * inverseSqrt(len2), len2 > 1e-12);
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;
    // Column-major in WGSL: col0, col1, col2
    return mat3x3<f32>(
        vec3<f32>(1.0 - (yy + zz), xy + wz, xz - wy),
        vec3<f32>(xy - wz, 1.0 - (xx + zz), yz + wx),
        vec3<f32>(xz + wy, yz - wx, 1.0 - (xx + yy)),
    );
}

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
    let max_py = f32(tiles_y * TILE_H) - 1.0;
    if (y_hi_px < 0.0 || y_lo_px > max_py || y_lo_px > y_hi_px) {
        return out;
    }
    let ty0 = clamp(i32(floor(max(y_lo_px, 0.0) / f32(TILE_H))), 0, i32(tiles_y) - 1);
    let ty1 = clamp(i32(floor(min(y_hi_px, max_py) / f32(TILE_H))), 0, i32(tiles_y) - 1);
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

fn scanline_tile_span(prep: TileWalkPrep, cx: f32, cy: f32, ty: u32, tiles_x: u32) -> vec2<i32> {
    let dy_lo = (f32(ty * TILE_H) + 0.5) - cy;
    let dy_hi = (f32(ty * TILE_H + (TILE_H - 1u)) + 0.5) - cy;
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

@compute @workgroup_size(256, 1, 1)
fn cs_clear_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < cfg.counts.z) {
        atomicStore(&tile_counts[gid.x], 0u);
    }
}

// Project all `(batch_view, splat)` pairs and bin into `16x8` tiles via closed-form scanline ellipse walk!
@compute @workgroup_size(256, 1, 1)
fn cs_project_and_bin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_splats = cfg.counts.x;
    let batch_v = cfg.counts.y;
    let total_proj = n_splats * batch_v;
    let proj_id = gid.x;
    if (proj_id >= total_proj) {
        return;
    }
    let v_slot = proj_id / n_splats;
    let sid = proj_id % n_splats;
    let cam_idx = cfg.view_indices[v_slot];
    let cam = cameras[cam_idx];
    let sp = splats[sid];

    var empty_ps: FitProjSplat;
    empty_ps.center_depth_op = vec4<f32>(0.0);
    empty_ps.conic_mip = vec4<f32>(0.0);
    empty_ps.rgb_invz = vec4<f32>(0.0);
    empty_ps.cam_xy_t = vec4<f32>(0.0);

    let p_hom = vec4<f32>(sp.pos_logit_op.xyz, 1.0);
    let z_c = dot(cam.row2, p_hom);
    if (!(z_c > cam.clip.x && z_c < cam.clip.y)) {
        proj_splats[proj_id] = empty_ps;
        return;
    }
    let x_c = dot(cam.row0, p_hom);
    let y_c = dot(cam.row1, p_hom);
    let inv_z = 1.0 / z_c;
    let fx = cam.intrinsics.x;
    let fy = cam.intrinsics.y;
    let cx = fx * (x_c * inv_z) + cam.intrinsics.z;
    let cy = fy * (y_c * inv_z) + cam.intrinsics.w;

    let logit_op = clamp(sp.pos_logit_op.w, -12.0, 12.0);
    let raw_op = 1.0 / (1.0 + exp(-logit_op));
    if (raw_op < (1.0 / 255.0)) {
        proj_splats[proj_id] = empty_ps;
        return;
    }

    let s = exp(clamp(sp.log_scale_pad.xyz, vec3<f32>(-7.5), vec3<f32>(2.5)));
    let rot = quat_to_mat3(sp.rot_quat);
    let m = mat3x3<f32>(rot[0] * s.x, rot[1] * s.y, rot[2] * s.z);
    let sigma3d = m * transpose(m);

    // `W` has rows `cam.row0.xyz, cam.row1.xyz, cam.row2.xyz` -> in column-major WGSL,
    // `w_t` has columns `row0.xyz, row1.xyz, row2.xyz`, so `W = transpose(w_t)`.
    let w_t = mat3x3<f32>(cam.row0.xyz, cam.row1.xyz, cam.row2.xyz);
    let w_mat = transpose(w_t);
    let cov_cam = w_mat * sigma3d * w_t;

    let lim_x = 1.3 * max(cam.clip.z, 0.1);
    let lim_y = 1.3 * max(cam.clip.w, 0.1);
    let tx = clamp(x_c * inv_z, -lim_x, lim_x);
    let ty = clamp(y_c * inv_z, -lim_y, lim_y);
    let j0 = vec3<f32>(fx * inv_z, 0.0, -fx * tx * inv_z);
    let j1 = vec3<f32>(0.0, fy * inv_z, -fy * ty * inv_z);

    let a0 = dot(j0, cov_cam * j0);
    let b = dot(j0, cov_cam * j1);
    let c0 = dot(j1, cov_cam * j1);
    let det_raw = max(a0 * c0 - b * b, 0.0);
    let a = a0 + 0.3;
    let c = c0 + 0.3;
    let det = a * c - b * b;
    if (det <= 1e-8) {
        proj_splats[proj_id] = empty_ps;
        return;
    }
    let mip_comp = sqrt(clamp(det_raw / det, 0.05, 1.0));
    let eff_op = raw_op * mip_comp;
    if (eff_op < (1.0 / 255.0)) {
        proj_splats[proj_id] = empty_ps;
        return;
    }
    let inv_det = 1.0 / det;
    let conic = vec3<f32>(c * inv_det, -b * inv_det, a * inv_det);

    let tiles_x = cfg.dims.z;
    let tiles_y = cfg.dims.w;
    let prep = prepare_tile_walk(cx, cy, conic, eff_op, tiles_x, tiles_y);
    if (!prep.valid) {
        proj_splats[proj_id] = empty_ps;
        return;
    }

    let rgb = clamp(sp.rgb_probe.xyz, vec3<f32>(0.0), vec3<f32>(1.5));
    proj_splats[proj_id] = FitProjSplat(
        vec4<f32>(cx, cy, z_c, eff_op),
        vec4<f32>(conic, mip_comp),
        vec4<f32>(rgb, inv_z),
        vec4<f32>(x_c, y_c, tx, ty),
    );

    let depth_key = bitcast<u32>(max(z_c, 1e-6));
    let view_tile_base = v_slot * (tiles_x * tiles_y);
    for (var row = prep.ty_min; row <= prep.ty_max; row = row + 1u) {
        let span = scanline_tile_span(prep, cx, cy, row, tiles_x);
        if (span.x <= span.y) {
            for (var col = span.x; col <= span.y; col = col + 1) {
                let tid = view_tile_base + row * tiles_x + u32(col);
                let slot = atomicAdd(&tile_counts[tid], 1u);
                if (slot < MAX_TILE_SPLATS) {
                    tile_entries[tid * MAX_TILE_SPLATS + slot] = vec2<u32>(depth_key, proj_id);
                }
            }
        }
    }
}

var<workgroup> wg_sort: array<vec2<u32>, 256>;
var<workgroup> wg_seg_ps: array<FitProjSplat, 32>;
var<workgroup> wg_alive: atomic<u32>;

// Parallel in-LDS front-to-back bitonic sort + segmented checkpoint forward rasterizer (`@workgroup_size(16, 8, 1)`).
@compute @workgroup_size(16, 8, 1)
fn cs_sort_and_forward_tile(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let tid = wg_id.x;
    if (tid >= cfg.counts.z) {
        return;
    }
    let raw_cnt = atomicLoad(&tile_counts[tid]);
    let cnt = min(raw_cnt, MAX_TILE_SPLATS);
    let base_entry = tid * MAX_TILE_SPLATS;

    // 1. Load up to 256 `(depth_key, proj_id)` entries into `wg_sort` (2 per thread) and sort front-to-back!
    let i0 = lidx;
    let i1 = lidx + 128u;
    wg_sort[i0] = select(vec2<u32>(0xFFFFFFFFu, 0xFFFFFFFFu), tile_entries[base_entry + i0], i0 < cnt);
    wg_sort[i1] = select(vec2<u32>(0xFFFFFFFFu, 0xFFFFFFFFu), tile_entries[base_entry + i1], i1 < cnt);
    workgroupBarrier();

    var k = 2u;
    loop {
        if (k > 256u) {
            break;
        }
        var j = k >> 1u;
        loop {
            if (j == 0u) {
                break;
            }
            for (var h = 0u; h < 2u; h = h + 1u) {
                let idx = lidx + h * 128u;
                let ixj = idx ^ j;
                if (ixj > idx) {
                    let asc = (idx & k) == 0u;
                    let a = wg_sort[idx];
                    let b = wg_sort[ixj];
                    let a_gt_b = (a.x > b.x) || (a.x == b.x && a.y > b.y);
                    if (select(!a_gt_b, a_gt_b, asc)) {
                        wg_sort[idx] = b;
                        wg_sort[ixj] = a;
                    }
                }
            }
            workgroupBarrier();
            j = j >> 1u;
        }
        k = k << 1u;
    }

    if (i0 < cnt) {
        tile_entries[base_entry + i0] = wg_sort[i0];
    }
    if (i1 < cnt) {
        tile_entries[base_entry + i1] = wg_sort[i1];
    }
    if (lidx == 0u && raw_cnt > MAX_TILE_SPLATS) {
        atomicStore(&tile_counts[tid], cnt);
    }
    workgroupBarrier();

    // 2. Compute atlas pixel coordinates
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

    var accum_rgb = vec3<f32>(0.0);
    var trans = 1.0;
    var done = !in_view;
    let num_segs = (cnt + SEG_SIZE - 1u) / SEG_SIZE;

    for (var seg = 0u; seg < num_segs; seg = seg + 1u) {
        if (in_view) {
            checkpoints[px_global * MAX_SEGMENTS + seg] = vec4<f32>(accum_rgb, trans);
        }
        if (lidx == 0u) {
            atomicStore(&wg_alive, 0u);
        }
        let seg_base = seg * SEG_SIZE;
        let seg_len = min(SEG_SIZE, cnt - seg_base);
        if (lidx < seg_len) {
            let pid = wg_sort[seg_base + lidx].y;
            wg_seg_ps[lidx] = proj_splats[pid];
        }
        if (!done) {
            atomicAdd(&wg_alive, 1u);
        }
        workgroupBarrier();

        if (atomicLoad(&wg_alive) == 0u) {
            // Fill remaining segment boundary checkpoints so backward knows `trans < min_t`
            for (var rem = seg + 1u; rem < num_segs; rem = rem + 1u) {
                if (in_view) {
                    checkpoints[px_global * MAX_SEGMENTS + rem] = vec4<f32>(accum_rgb, trans);
                }
            }
            break;
        }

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

    if (in_view) {
        rendered_rgb[px_global] = vec4<f32>(accum_rgb + trans * cfg.bg_rgb.xyz, 1.0 - trans);
    }
}
