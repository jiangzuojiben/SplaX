// Unified Cloth Projection (Parallel Jacobi-XPBD Stretch + Shear + Bend + Tearing)
// Runs directly after G2P so cloth inherits full 2-way MPM coupling (wind, water, rigid push)
// while remaining inextensible and crisp.

struct ClothUniform {
    dt: f32,
    num_sheets: u32,
    total_cloth_verts: u32,
    pad: u32,
};

struct ClothSheetGpu {
    particle_start: u32,
    cols: u32,
    rows: u32,
    pin_mode: u32,
    // x = spacing, y = stretch_stiffness, z = bend_stiffness, w = tear_stretch_ratio
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cu: ClothUniform;
@group(0) @binding(1) var<storage, read_write> pos_mass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel_jp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> rest_cov: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> sheets: array<ClothSheetGpu>;
@group(0) @binding(5) var<storage, read_write> cloth_corr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> tear_mask: array<atomic<u32>>;

fn apply_link(
    my_pos: vec3<f32>,
    nbr_p: u32,
    rest_len: f32,
    stiff: f32,
    tear_ratio: f32,
    mask: u32,
    bit: u32,
    new_tear: ptr<function, u32>,
    accum_d: ptr<function, vec3<f32>>,
    accum_w: ptr<function, f32>
) {
    if ((mask & bit) != 0u) {
        return;
    }
    let np = pos_mass[nbr_p].xyz;
    let diff = np - my_pos;
    let dist = length(diff);
    if (dist < 1e-5) { return; }
    if (tear_ratio > 1.0 && dist > rest_len * tear_ratio) {
        *new_tear = *new_tear | bit;
        return;
    }
    let err = (dist - rest_len) / dist;
    *accum_d += diff * (0.5 * stiff * err);
    *accum_w += 1.0;
}

@compute @workgroup_size(64)
fn cs_cloth_jacobi_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= cu.total_cloth_verts) { return; }

    // Locate which sheet owns local vertex index `tid`
    var local_v = tid;
    var sheet_idx = 0u;
    var found = false;
    for (var s = 0u; s < cu.num_sheets; s = s + 1u) {
        let count = sheets[s].cols * sheets[s].rows;
        if (local_v < count) {
            sheet_idx = s;
            found = true;
            break;
        }
        local_v -= count;
    }
    if (!found) { return; }

    let sh = sheets[sheet_idx];
    let p = sh.particle_start + local_v;
    let flags = (bitcast<u32>(rest_cov[p * 2u + 1u].w) >> 16u) & 0xFFu;
    if ((flags & 2u) != 0u) {
        cloth_corr[tid] = vec4<f32>(0.0);
        return;
    }

    let r = local_v / sh.cols;
    let c = local_v - r * sh.cols;
    let sp = sh.params.x;
    let diag_sp = sp * 1.41421356;
    let bend_sp = sp * 2.0;
    let stiff = sh.params.y;
    let bend = sh.params.z;
    let tear = sh.params.w;
    let my_pos = pos_mass[p].xyz;

    var d = vec3<f32>(0.0);
    var w = 0.0;
    // Load tear bitmask once per vertex instead of 12 duplicate atomicLoads
    let mask = atomicLoad(&tear_mask[tid]);
    var new_tear = 0u;

    // 4-neighbor structural stretch links
    if (c > 0u) { apply_link(my_pos, p - 1u, sp, stiff, tear, mask, 1u, &new_tear, &d, &w); }
    if (c + 1u < sh.cols) { apply_link(my_pos, p + 1u, sp, stiff, tear, mask, 2u, &new_tear, &d, &w); }
    if (r > 0u) { apply_link(my_pos, p - sh.cols, sp, stiff, tear, mask, 4u, &new_tear, &d, &w); }
    if (r + 1u < sh.rows) { apply_link(my_pos, p + sh.cols, sp, stiff, tear, mask, 8u, &new_tear, &d, &w); }

    // Diagonal shear links
    if (c > 0u && r > 0u) { apply_link(my_pos, p - sh.cols - 1u, diag_sp, stiff * 0.7, tear, mask, 16u, &new_tear, &d, &w); }
    if (c + 1u < sh.cols && r > 0u) { apply_link(my_pos, p - sh.cols + 1u, diag_sp, stiff * 0.7, tear, mask, 32u, &new_tear, &d, &w); }
    if (c > 0u && r + 1u < sh.rows) { apply_link(my_pos, p + sh.cols - 1u, diag_sp, stiff * 0.7, tear, mask, 64u, &new_tear, &d, &w); }
    if (c + 1u < sh.cols && r + 1u < sh.rows) { apply_link(my_pos, p + sh.cols + 1u, diag_sp, stiff * 0.7, tear, mask, 128u, &new_tear, &d, &w); }

    // 2-hop bending links
    if (c > 1u) { apply_link(my_pos, p - 2u, bend_sp, bend, 0.0, mask, 256u, &new_tear, &d, &w); }
    if (c + 2u < sh.cols) { apply_link(my_pos, p + 2u, bend_sp, bend, 0.0, mask, 512u, &new_tear, &d, &w); }
    if (r > 1u) { apply_link(my_pos, p - sh.cols * 2u, bend_sp, bend, 0.0, mask, 1024u, &new_tear, &d, &w); }
    if (r + 2u < sh.rows) { apply_link(my_pos, p + sh.cols * 2u, bend_sp, bend, 0.0, mask, 2048u, &new_tear, &d, &w); }

    if (new_tear != 0u) {
        atomicOr(&tear_mask[tid], new_tear);
    }

    // Damped Jacobi average guarantees race-free convergence with spectral radius < 1
    cloth_corr[tid] = vec4<f32>(d / max(w * 0.55, 1.0), bitcast<f32>(p));
}

@compute @workgroup_size(64)
fn cs_cloth_jacobi_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= cu.total_cloth_verts) { return; }
    let corr = cloth_corr[tid];
    let p = bitcast<u32>(corr.w);
    let d = corr.xyz;
    if (dot(d, d) < 1e-12) { return; }
    let pm = pos_mass[p];
    pos_mass[p] = vec4<f32>(pm.xyz + d, pm.w);
    let vj = vel_jp[p];
    let inv_dt = 1.0 / max(cu.dt, 1e-5);
    vel_jp[p] = vec4<f32>(vj.xyz + d * (0.45 * inv_dt), vj.w);
}
