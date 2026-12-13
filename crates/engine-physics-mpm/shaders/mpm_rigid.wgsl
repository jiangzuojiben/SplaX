// Unified Dynamic & Kinematic Rigid Body Shape-Matching Projection inside MLS-MPM.
// Guarantees 2-way coupling with fluid/sand/snow/elastic/cloth via the MPM grid with ZERO CFL explosion
// and razor-sharp, non-distorted pixel-art rigid bodies.

const RIGID_SCALE: f32 = 32768.0; // Fixed-point scaling for per-body atomic reductions

struct RigidUniform {
    dt: f32,
    sim_time: f32,
    num_particles: u32,
    num_bodies: u32,
};

struct RigidBodyGpu {
    com_mass: vec4<f32>,         // xyz = current COM, w = total mass
    vel_is_kinematic: vec4<f32>, // xyz = linear velocity, w = 1.0 if kinematic else 0.0
    quat: vec4<f32>,             // warm-started orientation quaternion
    osc_amp_freq: vec4<f32>,     // xyz = kinematic oscillation amplitude, w = frequency
    rest_com_pad: vec4<f32>,     // xyz = initial rest COM, w = 0
    kin_vel_pad: vec4<f32>,      // xyz = kinematic base linear velocity, w = 0
    range: vec4<u32>,            // x = particle_start, y = particle_count, z = is_kinematic, w = body_id
};

struct RigidAccumAtomic {
    sum_mx: atomic<i32>,
    sum_my: atomic<i32>,
    sum_mz: atomic<i32>,
    sum_mvx: atomic<i32>,
    sum_mvy: atomic<i32>,
    sum_mvz: atomic<i32>,
    // 9 entries of A = sum m_p * (x_p - com) * (X_p - X_bar)^T (column-major)
    a00: atomic<i32>, a10: atomic<i32>, a20: atomic<i32>,
    a01: atomic<i32>, a11: atomic<i32>, a21: atomic<i32>,
    a02: atomic<i32>, a12: atomic<i32>, a22: atomic<i32>,
    pad: atomic<i32>,
};

@group(0) @binding(0) var<uniform> ru: RigidUniform;
@group(0) @binding(1) var<storage, read_write> pos_mass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel_jp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> deform_f: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rot_norm: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> rigid_rest_offset: array<vec4<f32>>; // xyz = X_p - X_bar, w = body_id_bits (0xFFFF = not rigid)
@group(0) @binding(6) var<storage, read_write> bodies: array<RigidBodyGpu>;
@group(0) @binding(7) var<storage, read_write> accum: array<RigidAccumAtomic>;

const INVALID_BID: u32 = 0xFFFFFFFFu;
// Shared-memory reduction buffers (~3.3 KB < 16 KB WebGPU Core limit) cutting global atomic contention up to 64x.
var<workgroup> wg_bid: array<u32, 64>;
var<workgroup> wg_v0: array<vec3<i32>, 64>;
var<workgroup> wg_v1: array<vec3<i32>, 64>;
var<workgroup> wg_v2: array<vec3<i32>, 64>;
var<workgroup> wg_common_bid: u32;
var<workgroup> wg_is_uniform: u32;

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let x2 = x + x; let y2 = y + y; let z2 = z + z;
    let xx = x * x2; let xy = x * y2; let xz = x * z2;
    let yy = y * y2; let yz = y * z2; let zz = z * z2;
    let wx = w * x2; let wy = w * y2; let wz = w * z2;
    return mat3x3<f32>(
        vec3<f32>(1.0 - (yy + zz), xy + wz, xz - wy),
        vec3<f32>(xy - wz, 1.0 - (xx + zz), yz + wx),
        vec3<f32>(xz + wy, yz - wx, 1.0 - (xx + yy))
    );
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

fn extract_rotation(A: mat3x3<f32>, q_init: vec4<f32>) -> vec4<f32> {
    var q = normalize(select(vec4<f32>(0.0, 0.0, 0.0, 1.0), q_init, dot(q_init, q_init) > 1e-6));
    for (var i = 0u; i < 6u; i = i + 1u) {
        let R = quat_to_mat3(q);
        let denom = abs(dot(R[0], A[0]) + dot(R[1], A[1]) + dot(R[2], A[2])) + 1e-6;
        let omega = (cross(R[0], A[0]) + cross(R[1], A[1]) + cross(R[2], A[2])) / denom;
        let w = length(omega);
        if (w < 1e-6) { break; }
        let hw = 0.5 * w;
        let dq = vec4<f32>((omega / w) * sin(hw), cos(hw));
        q = normalize(quat_mul(dq, q));
    }
    return q;
}

@compute @workgroup_size(64)
fn cs_rigid_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= ru.num_bodies) { return; }
    atomicStore(&accum[b].sum_mx, 0);
    atomicStore(&accum[b].sum_my, 0);
    atomicStore(&accum[b].sum_mz, 0);
    atomicStore(&accum[b].sum_mvx, 0);
    atomicStore(&accum[b].sum_mvy, 0);
    atomicStore(&accum[b].sum_mvz, 0);
    atomicStore(&accum[b].a00, 0); atomicStore(&accum[b].a10, 0); atomicStore(&accum[b].a20, 0);
    atomicStore(&accum[b].a01, 0); atomicStore(&accum[b].a11, 0); atomicStore(&accum[b].a21, 0);
    atomicStore(&accum[b].a02, 0); atomicStore(&accum[b].a12, 0); atomicStore(&accum[b].a22, 0);
}

@compute @workgroup_size(64)
fn cs_rigid_accum_com(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let p = gid.x;
    let lane = lid.x;
    var bid = INVALID_BID;
    var imx = vec3<i32>(0);
    var imv = vec3<i32>(0);

    if (p < ru.num_particles) {
        let raw_bid = bitcast<u32>(rigid_rest_offset[p].w);
        if (raw_bid < ru.num_bodies && bodies[raw_bid].range.z == 0u) {
            bid = raw_bid;
            let pm = pos_mass[p];
            let v = vel_jp[p].xyz;
            let mx = clamp(pm.xyz * pm.w * RIGID_SCALE, vec3<f32>(-1e9), vec3<f32>(1e9));
            let mv = clamp(v * pm.w * RIGID_SCALE, vec3<f32>(-1e9), vec3<f32>(1e9));
            imx = vec3<i32>(i32(round(mx.x)), i32(round(mx.y)), i32(round(mx.z)));
            imv = vec3<i32>(i32(round(mv.x)), i32(round(mv.y)), i32(round(mv.z)));
        }
    }

    wg_bid[lane] = bid;
    wg_v0[lane] = imx;
    wg_v1[lane] = imv;
    workgroupBarrier();

    if (lane == 0u) {
        var first_bid = INVALID_BID;
        var uniform_flag = 1u;
        for (var i = 0u; i < 64u; i = i + 1u) {
            let b = wg_bid[i];
            if (b != INVALID_BID) {
                if (first_bid == INVALID_BID) {
                    first_bid = b;
                } else if (b != first_bid) {
                    uniform_flag = 0u;
                    break;
                }
            }
        }
        wg_common_bid = first_bid;
        wg_is_uniform = uniform_flag;
    }
    workgroupBarrier();

    let common_bid = wg_common_bid;
    let do_reduce = (wg_is_uniform == 1u) && (common_bid != INVALID_BID);

    // Strictly uniform loop & barrier control flow for Naga 24 / WebGPU Core compliance
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (do_reduce && lane < stride) {
            wg_v0[lane] = wg_v0[lane] + wg_v0[lane + stride];
            wg_v1[lane] = wg_v1[lane] + wg_v1[lane + stride];
        }
        workgroupBarrier();
    }

    if (do_reduce) {
        if (lane == 0u) {
            let s0 = wg_v0[0];
            let s1 = wg_v1[0];
            atomicAdd(&accum[common_bid].sum_mx, s0.x);
            atomicAdd(&accum[common_bid].sum_my, s0.y);
            atomicAdd(&accum[common_bid].sum_mz, s0.z);
            atomicAdd(&accum[common_bid].sum_mvx, s1.x);
            atomicAdd(&accum[common_bid].sum_mvy, s1.y);
            atomicAdd(&accum[common_bid].sum_mvz, s1.z);
        }
    } else if (bid != INVALID_BID) {
        atomicAdd(&accum[bid].sum_mx, imx.x);
        atomicAdd(&accum[bid].sum_my, imx.y);
        atomicAdd(&accum[bid].sum_mz, imx.z);
        atomicAdd(&accum[bid].sum_mvx, imv.x);
        atomicAdd(&accum[bid].sum_mvy, imv.y);
        atomicAdd(&accum[bid].sum_mvz, imv.z);
    }
}

@compute @workgroup_size(64)
fn cs_rigid_update_com(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= ru.num_bodies) { return; }
    let body = bodies[b];
    if (body.range.z != 0u) {
        // Kinematic rigid body: exact scripted translation + harmonic oscillation
        let t = ru.sim_time;
        let amp = body.osc_amp_freq.xyz;
        let freq = body.osc_amp_freq.w;
        let new_com = body.rest_com_pad.xyz + body.kin_vel_pad.xyz * t + amp * sin(freq * t);
        let new_vel = body.kin_vel_pad.xyz + amp * (freq * cos(freq * t));
        bodies[b].com_mass = vec4<f32>(new_com, body.com_mass.w);
        bodies[b].vel_is_kinematic = vec4<f32>(new_vel, 1.0);
        return;
    }
    let total_m = max(body.com_mass.w, 1e-5);
    let com = vec3<f32>(
        f32(atomicLoad(&accum[b].sum_mx)),
        f32(atomicLoad(&accum[b].sum_my)),
        f32(atomicLoad(&accum[b].sum_mz))
    ) / (RIGID_SCALE * total_m);
    let vel = vec3<f32>(
        f32(atomicLoad(&accum[b].sum_mvx)),
        f32(atomicLoad(&accum[b].sum_mvy)),
        f32(atomicLoad(&accum[b].sum_mvz))
    ) / (RIGID_SCALE * total_m);
    bodies[b].com_mass = vec4<f32>(com, total_m);
    bodies[b].vel_is_kinematic = vec4<f32>(vel, 0.0);
}

@compute @workgroup_size(64)
fn cs_rigid_accum_cov(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let p = gid.x;
    let lane = lid.x;
    var bid = INVALID_BID;
    var ic0 = vec3<i32>(0);
    var ic1 = vec3<i32>(0);
    var ic2 = vec3<i32>(0);

    if (p < ru.num_particles) {
        let ro = rigid_rest_offset[p];
        let raw_bid = bitcast<u32>(ro.w);
        if (raw_bid < ru.num_bodies && bodies[raw_bid].range.z == 0u) {
            bid = raw_bid;
            let pm = pos_mass[p];
            let q_rel = pm.xyz - bodies[raw_bid].com_mass.xyz;
            let r = ro.xyz;
            let m_s = pm.w * RIGID_SCALE;

            let c0 = clamp(q_rel * (r.x * m_s), vec3<f32>(-1e9), vec3<f32>(1e9));
            let c1 = clamp(q_rel * (r.y * m_s), vec3<f32>(-1e9), vec3<f32>(1e9));
            let c2 = clamp(q_rel * (r.z * m_s), vec3<f32>(-1e9), vec3<f32>(1e9));

            ic0 = vec3<i32>(i32(round(c0.x)), i32(round(c0.y)), i32(round(c0.z)));
            ic1 = vec3<i32>(i32(round(c1.x)), i32(round(c1.y)), i32(round(c1.z)));
            ic2 = vec3<i32>(i32(round(c2.x)), i32(round(c2.y)), i32(round(c2.z)));
        }
    }

    wg_bid[lane] = bid;
    wg_v0[lane] = ic0;
    wg_v1[lane] = ic1;
    wg_v2[lane] = ic2;
    workgroupBarrier();

    if (lane == 0u) {
        var first_bid = INVALID_BID;
        var uniform_flag = 1u;
        for (var i = 0u; i < 64u; i = i + 1u) {
            let b = wg_bid[i];
            if (b != INVALID_BID) {
                if (first_bid == INVALID_BID) {
                    first_bid = b;
                } else if (b != first_bid) {
                    uniform_flag = 0u;
                    break;
                }
            }
        }
        wg_common_bid = first_bid;
        wg_is_uniform = uniform_flag;
    }
    workgroupBarrier();

    let common_bid = wg_common_bid;
    let do_reduce = (wg_is_uniform == 1u) && (common_bid != INVALID_BID);

    // Strictly uniform loop & barrier control flow for Naga 24 / WebGPU Core compliance
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (do_reduce && lane < stride) {
            wg_v0[lane] = wg_v0[lane] + wg_v0[lane + stride];
            wg_v1[lane] = wg_v1[lane] + wg_v1[lane + stride];
            wg_v2[lane] = wg_v2[lane] + wg_v2[lane + stride];
        }
        workgroupBarrier();
    }

    if (do_reduce) {
        if (lane == 0u) {
            let s0 = wg_v0[0];
            let s1 = wg_v1[0];
            let s2 = wg_v2[0];
            atomicAdd(&accum[common_bid].a00, s0.x);
            atomicAdd(&accum[common_bid].a10, s0.y);
            atomicAdd(&accum[common_bid].a20, s0.z);
            atomicAdd(&accum[common_bid].a01, s1.x);
            atomicAdd(&accum[common_bid].a11, s1.y);
            atomicAdd(&accum[common_bid].a21, s1.z);
            atomicAdd(&accum[common_bid].a02, s2.x);
            atomicAdd(&accum[common_bid].a12, s2.y);
            atomicAdd(&accum[common_bid].a22, s2.z);
        }
    } else if (bid != INVALID_BID) {
        atomicAdd(&accum[bid].a00, ic0.x);
        atomicAdd(&accum[bid].a10, ic0.y);
        atomicAdd(&accum[bid].a20, ic0.z);
        atomicAdd(&accum[bid].a01, ic1.x);
        atomicAdd(&accum[bid].a11, ic1.y);
        atomicAdd(&accum[bid].a21, ic1.z);
        atomicAdd(&accum[bid].a02, ic2.x);
        atomicAdd(&accum[bid].a12, ic2.y);
        atomicAdd(&accum[bid].a22, ic2.z);
    }
}

@compute @workgroup_size(64)
fn cs_rigid_solve_rot(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= ru.num_bodies || bodies[b].range.z != 0u) { return; }
    let inv_s = 1.0 / RIGID_SCALE;
    let A = mat3x3<f32>(
        vec3<f32>(f32(atomicLoad(&accum[b].a00)), f32(atomicLoad(&accum[b].a10)), f32(atomicLoad(&accum[b].a20))) * inv_s,
        vec3<f32>(f32(atomicLoad(&accum[b].a01)), f32(atomicLoad(&accum[b].a11)), f32(atomicLoad(&accum[b].a21))) * inv_s,
        vec3<f32>(f32(atomicLoad(&accum[b].a02)), f32(atomicLoad(&accum[b].a12)), f32(atomicLoad(&accum[b].a22))) * inv_s
    );
    bodies[b].quat = extract_rotation(A, bodies[b].quat);
}

@compute @workgroup_size(64)
fn cs_rigid_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= ru.num_particles) { return; }
    let ro = rigid_rest_offset[p];
    let bid = bitcast<u32>(ro.w);
    if (bid >= ru.num_bodies) { return; }

    let body = bodies[bid];
    let R = quat_to_mat3(body.quat);
    let target_pos = body.com_mass.xyz + R * ro.xyz;
    let pm = pos_mass[p];

    if (body.range.z != 0u) {
        // Kinematic rigid body: exact scripted position & velocity
        pos_mass[p] = vec4<f32>(target_pos, pm.w);
        vel_jp[p] = vec4<f32>(body.vel_is_kinematic.xyz, 1.0);
    } else {
        // Dynamic rigid body: shape-matched position + velocity correction (preserves angular spin!)
        let inv_dt = 1.0 / max(ru.dt, 1e-5);
        let corr_v = (target_pos - pm.xyz) * inv_dt;
        let new_v = vel_jp[p].xyz + 0.85 * corr_v;
        pos_mass[p] = vec4<f32>(target_pos, pm.w);
        vel_jp[p] = vec4<f32>(new_v, 1.0);
    }

    // Store pure rigid rotation into particle F & quat so splats never shear
    let fb = p * 3u;
    deform_f[fb] = vec4<f32>(R[0], deform_f[fb].w);
    deform_f[fb + 1u] = vec4<f32>(R[1], deform_f[fb + 1u].w);
    deform_f[fb + 2u] = vec4<f32>(R[2], deform_f[fb + 2u].w);
    rot_norm[p * 2u] = body.quat;
}
