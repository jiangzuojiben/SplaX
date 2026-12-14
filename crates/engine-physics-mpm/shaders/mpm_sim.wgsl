// Unified 6-Material WGSL MLS-MPM Core Shaders (Clear, P2G, Grid Update + ForceFields + Colliders, G2P)
// Pure core WebGPU WGSL: fixed-point atomic<i32>/atomic<u32> P2G (zero float-atomic extension required).

const GRID_RES: u32 = 64u;
const GRID_RES_F: f32 = 64.0;
const GRID_TOTAL: u32 = 262144u; // 64^3
const MASS_SCALE: f32 = 1048576.0; // 2^20
const MOM_SCALE: f32 = 65536.0;    // 2^16

// Material kind IDs matching engine_ecs::components::MpmMaterialKind
const MAT_ELASTIC: u32 = 0u;
const MAT_FLUID: u32 = 1u;
const MAT_SAND: u32 = 2u;
const MAT_SNOW: u32 = 3u;
const MAT_DYNAMIC_RIGID: u32 = 4u;
const MAT_KINEMATIC_RIGID: u32 = 5u;
const MAT_CLOTH: u32 = 6u;
const MAT_SMOKE: u32 = 7u;

struct ForceFieldGpu {
    // xyz = world position, w = radius
    pos_radius: vec4<f32>,
    // xyz = normalized direction, w = strength
    dir_strength: vec4<f32>,
    // x = kind (0=Wind, 1=Vortex, 2=RadialExplosion, 3=GravityZone), y = enabled (0/1)
    kind_enabled: vec4<u32>,
};

struct SdfColliderGpu {
    // xyz = center, w = shape (0=PlaneY, 1=Sphere, 2=Box)
    pos_shape: vec4<f32>,
    // xyz = half_extents or (radius, 0, 0), w = friction
    ext_friction: vec4<f32>,
    // xyz = kinematic linear velocity (0 for static colliders), w = pad
    vel_pad: vec4<f32>,
};

struct FluidEmitterGpu {
    lip_center_hw: vec4<f32>,
    outflow_vel_thick: vec4<f32>,
    recycle_dir_jitter: vec4<f32>,
    range_enabled: vec4<u32>,
};

struct FluidImpulseGpu {
    pos_rad: vec4<f32>,
    vel_pad: vec4<f32>,
};

struct MpmUniform {
    // xyz = domain_min, w = dx
    domain_min_dx: vec4<f32>,
    // x = inv_dx, y = dt, z = sim_time, w = damping
    step_params: vec4<f32>,
    // xyz = gravity, w = floor_y
    gravity_floor: vec4<f32>,
    // xyz = impulse_pos, w = impulse_radius (<=0 means inactive)
    impulse_pos_rad: vec4<f32>,
    // xyz = impulse_vec, w = debug_mode
    impulse_vec_debug: vec4<f32>,
    // x = num_particles, y = num_rigid_bodies, z = num_cloth_sheets, w = num_force_fields
    counts: vec4<u32>,
    // x = num_colliders, y = substeps_per_tick, z = pad, w = pad
    counts2: vec4<u32>,
    // xyz = (min_x, min_z, inv_size_x), w = inv_size_z
    terrain_bounds: vec4<f32>,
    // x = grid_x, y = grid_z, z = friction, w = active (1.0 when TerrainComp present)
    terrain_dims_params: vec4<f32>,
    // x = water_level, y = has_water (1.0), z = flow_strength, w = pad
    terrain_water_flow: vec4<f32>,
    // xyz = wind volume origin_min, w = wind voxel_size
    wind_origin_voxel: vec4<f32>,
    // xyz = wind grid_dims (f32), w = wind drag strength (<=0 disables)
    wind_dims_drag: vec4<f32>,
    // xyz = fallback global wind direction, w = fallback global wind speed
    wind_global_dir_spd: vec4<f32>,
    fields: array<ForceFieldGpu, 8>,
    colliders: array<SdfColliderGpu, 16>,
    fluid_emitters: array<FluidEmitterGpu, 4>,
    fluid_impulses: array<FluidImpulseGpu, 8>,
};

struct GridNodeAtomic {
    mv_x: atomic<i32>,
    mv_y: atomic<i32>,
    mv_z: atomic<i32>,
    m: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: MpmUniform;
// Strictly 8/8 WebGPU storage buffers (Limits::default() budget preserved!)
@group(0) @binding(1) var<storage, read_write> pos_mass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel_jp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> deform_f: array<vec4<f32>>;   // 3 vec4 per particle
@group(0) @binding(4) var<storage, read_write> affine_c: array<vec4<f32>>;   // 3 vec4 per particle
@group(0) @binding(5) var<storage, read_write> rest_cov: array<vec4<f32>>;   // 2 vec4 per particle
@group(0) @binding(6) var<storage, read_write> rot_norm: array<vec4<f32>>;   // 2 vec4 per particle
@group(0) @binding(7) var<storage, read_write> grid_atomic: array<GridNodeAtomic>;
@group(0) @binding(8) var<storage, read_write> grid_vel: array<vec4<f32>>;
// Zero-storage-buffer terrain height+normal & flow textures + 3D Wind Field (sampled texture slots 0..3 / 16)
@group(0) @binding(9) var terrain_height_tex: texture_2d<f32>;
@group(0) @binding(10) var terrain_flow_tex: texture_2d<f32>;
@group(0) @binding(11) var wind_vel_tex: texture_3d<f32>;
@group(0) @binding(12) var wind_sampler: sampler;

fn sample_tex_bilinear(tex: texture_2d<f32>, uv: vec2<f32>, dims: vec2<f32>) -> vec4<f32> {
    let max_c = max(dims - vec2<f32>(1.0), vec2<f32>(0.0));
    let f = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * max_c;
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + vec2<i32>(1, 1), vec2<i32>(max_c));
    let frac = f - vec2<f32>(i0);
    let c00 = textureLoad(tex, i0, 0);
    let c10 = textureLoad(tex, vec2<i32>(i1.x, i0.y), 0);
    let c01 = textureLoad(tex, vec2<i32>(i0.x, i1.y), 0);
    let c11 = textureLoad(tex, i1, 0);
    let a = mix(c00, c10, frac.x);
    let b = mix(c01, c11, frac.x);
    return mix(a, b, frac.y);
}

fn grid_idx(c: vec3<u32>) -> u32 {
    return c.x + c.y * GRID_RES + c.z * (GRID_RES * GRID_RES);
}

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

// Fast branchless, inversion-safe Müller (2016) polar rotation extraction warm-started from stored quat
fn extract_rotation_muller(A: mat3x3<f32>, q_init: vec4<f32>, iters: u32) -> vec4<f32> {
    var q = normalize(select(vec4<f32>(0.0, 0.0, 0.0, 1.0), q_init, dot(q_init, q_init) > 1e-6));
    for (var i = 0u; i < iters; i = i + 1u) {
        let R = quat_to_mat3(q);
        let denom = abs(dot(R[0], A[0]) + dot(R[1], A[1]) + dot(R[2], A[2])) + 1e-6;
        let omega = (cross(R[0], A[0]) + cross(R[1], A[1]) + cross(R[2], A[2])) / denom;
        let w = length(omega);
        if (w < 1e-6) {
            break;
        }
        let half_w = 0.5 * w;
        let axis = omega / w;
        let dq = vec4<f32>(axis * sin(half_w), cos(half_w));
        q = normalize(quat_mul(dq, q));
    }
    return q;
}

fn mat3_det(m: mat3x3<f32>) -> f32 {
    return dot(m[0], cross(m[1], m[2]));
}

fn read_F(p: u32) -> mat3x3<f32> {
    let b = p * 3u;
    return mat3x3<f32>(deform_f[b].xyz, deform_f[b + 1u].xyz, deform_f[b + 2u].xyz);
}

fn write_F(p: u32, F: mat3x3<f32>) {
    let b = p * 3u;
    deform_f[b] = vec4<f32>(F[0], deform_f[b].w);
    deform_f[b + 1u] = vec4<f32>(F[1], deform_f[b + 1u].w);
    deform_f[b + 2u] = vec4<f32>(F[2], deform_f[b + 2u].w);
}

fn read_C(p: u32) -> mat3x3<f32> {
    let b = p * 3u;
    return mat3x3<f32>(affine_c[b].xyz, affine_c[b + 1u].xyz, affine_c[b + 2u].xyz);
}

fn write_C(p: u32, C: mat3x3<f32>) {
    let b = p * 3u;
    affine_c[b] = vec4<f32>(C[0], affine_c[b].w);
    affine_c[b + 1u] = vec4<f32>(C[1], affine_c[b + 1u].w);
    affine_c[b + 2u] = vec4<f32>(C[2], affine_c[b + 2u].w);
}

// Pass 1: Clear Grid
@compute @workgroup_size(64)
fn cs_clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= GRID_TOTAL) {
        return;
    }
    atomicStore(&grid_atomic[idx].mv_x, 0);
    atomicStore(&grid_atomic[idx].mv_y, 0);
    atomicStore(&grid_atomic[idx].mv_z, 0);
    atomicStore(&grid_atomic[idx].m, 0u);
    grid_vel[idx] = vec4<f32>(0.0);
}

// Pass 2: Particle-to-Grid (P2G) for ALL 6 unified materials
@compute @workgroup_size(64)
fn cs_p2g(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= u.counts.x) {
        return;
    }

    let pm = pos_mass[p];
    let pos = pm.xyz;
    let mass = pm.w;
    if (!(mass > 0.0)) {
        return;
    }

    let vj = vel_jp[p];
    let vel = vj.xyz;
    let jp = vj.w;

    let meta_bits = bitcast<u32>(rest_cov[p * 2u + 1u].w);
    let mat_kind = meta_bits & 0xFu;

    let b = p * 3u;
    let F = read_F(p);
    let C = read_C(p);
    let mu0 = deform_f[b].w;
    let lambda0 = deform_f[b + 1u].w;
    let vol0 = deform_f[b + 2u].w;

    let dx = u.domain_min_dx.w;
    let inv_dx = u.step_params.x;
    let dt = u.step_params.y;

    // Evaluate Kirchhoff stress tau = P * F^T by material archetype
    var tau = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    let I3 = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));

    if (mat_kind == MAT_FLUID) {
        // Weakly compressible fluid EOS (clamped pressure >= 0 prevents sticky clumping in splashes)
        let J = clamp(jp, 0.25, 2.0);
        let pressure = max(lambda0 * (1.0 / (J * J * J) - 1.0), 0.0);
        let visc = mu0 * 0.025;
        tau = -pressure * J * I3 + visc * (C + transpose(C));
    } else if (mat_kind == MAT_SMOKE) {
        // Track B Buoyant Volumetric Gas EOS (GauSmoke): soft outward expansion pressure + viscous swirl!
        let J = clamp(jp, 0.35, 3.5);
        let pressure = max(lambda0 * 0.22 * (1.0 / (J * J) - 0.55), 0.0);
        let visc = mu0 * 0.05;
        tau = -pressure * J * I3 + visc * (C + transpose(C));
    } else if (mat_kind == MAT_ELASTIC || mat_kind == MAT_SNOW || mat_kind == MAT_SAND) {
        // Fixed Corotated Kirchhoff stress with exponential snow hardening (for MAT_SNOW)
        var mu = mu0;
        var lam = lambda0;
        if (mat_kind == MAT_SNOW) {
            let h = exp(clamp(6.0 * (1.0 - jp), -2.0, 4.0));
            mu *= h;
            lam *= h;
        }
        let q = extract_rotation_muller(F, rot_norm[p * 2u], 3u);
        rot_norm[p * 2u] = q;
        let R = quat_to_mat3(q);
        let J = clamp(mat3_det(F), 0.15, 4.0);
        let F_minus_R = F - R;
        tau = (2.0 * mu) * (F_minus_R * transpose(F)) + (lam * (J - 1.0) * J) * I3;
        if (mat_kind == MAT_SAND && J > 1.0) {
            // Granular sand cannot sustain tensile stress
            tau = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
        }
    } else if (mat_kind == MAT_DYNAMIC_RIGID) {
        // Moderate restoring pressure keeps rigid bodies well-separated on the grid while Shape Matching enforces exact rigidity
        let q = extract_rotation_muller(F, rot_norm[p * 2u], 2u);
        let R = quat_to_mat3(q);
        let J = clamp(mat3_det(F), 0.3, 3.0);
        tau = (2.0 * mu0 * 0.5) * ((F - R) * transpose(F)) + (lambda0 * 0.5 * (J - 1.0) * J) * I3;
    } else if (mat_kind == MAT_CLOTH) {
        // Cloth momentum & aerodynamic drag coupling via grid; in-plane inextensibility enforced by Jacobi-XPBD
        let visc = 12.0;
        tau = visc * (C + transpose(C));
    }
    // MAT_KINEMATIC_RIGID injects pure high-mass scripted momentum into the grid (tau = 0)

    let stress_coeff = -dt * 4.0 * inv_dx * inv_dx * vol0;
    let affine = stress_coeff * tau + mass * C;

    // Quadratic B-spline 3x3x3 stencil
    let gx = (pos - u.domain_min_dx.xyz) * inv_dx;
    let base_i = vec3<i32>(floor(gx - vec3<f32>(0.5)));
    let fx = gx - vec3<f32>(base_i);

    let wx = array<f32, 3>(0.5 * (1.5 - fx.x) * (1.5 - fx.x), 0.75 - (fx.x - 1.0) * (fx.x - 1.0), 0.5 * (fx.x - 0.5) * (fx.x - 0.5));
    let wy = array<f32, 3>(0.5 * (1.5 - fx.y) * (1.5 - fx.y), 0.75 - (fx.y - 1.0) * (fx.y - 1.0), 0.5 * (fx.y - 0.5) * (fx.y - 0.5));
    let wz = array<f32, 3>(0.5 * (1.5 - fx.z) * (1.5 - fx.z), 0.75 - (fx.z - 1.0) * (fx.z - 1.0), 0.5 * (fx.z - 0.5) * (fx.z - 0.5));

    let mv_base = select(
        mass * vel,
        // Gentle buoyant lift counters gravity for MAT_SMOKE so plumes rise and curl smoothly!
        mass * (vel + vec3<f32>(0.0, (-u.gravity_floor.y + 1.15) * dt, 0.0)),
        mat_kind == MAT_SMOKE
    );

    for (var oz = 0; oz < 3; oz = oz + 1) {
        let nz = base_i.z + oz;
        if (nz < 0 || nz >= i32(GRID_RES)) { continue; }
        for (var oy = 0; oy < 3; oy = oy + 1) {
            let ny = base_i.y + oy;
            if (ny < 0 || ny >= i32(GRID_RES)) { continue; }
            let wyz = wy[oy] * wz[oz];
            for (var ox = 0; ox < 3; ox = ox + 1) {
                let nx = base_i.x + ox;
                if (nx < 0 || nx >= i32(GRID_RES)) { continue; }
                let w = wx[ox] * wyz;
                let dpos = (vec3<f32>(f32(ox), f32(oy), f32(oz)) - fx) * dx;
                let mv = w * (mv_base + affine * dpos);
                let dm = w * mass;

                let c_m = clamp(dm * MASS_SCALE, 0.0, 2.0e9);
                let m_q = u32(round(c_m));
                if (m_q == 0u) { continue; }
                let idx = grid_idx(vec3<u32>(u32(nx), u32(ny), u32(nz)));
                let c_mv = clamp(mv * MOM_SCALE, vec3<f32>(-1.0e9), vec3<f32>(1.0e9));

                atomicAdd(&grid_atomic[idx].mv_x, i32(round(c_mv.x)));
                atomicAdd(&grid_atomic[idx].mv_y, i32(round(c_mv.y)));
                atomicAdd(&grid_atomic[idx].mv_z, i32(round(c_mv.z)));
                atomicAdd(&grid_atomic[idx].m, m_q);
            }
        }
    }
}

fn eval_collider_sdf(col: SdfColliderGpu, p: vec3<f32>) -> vec4<f32> {
    // Returns (signed_dist, nx, ny, nz)
    let shape = u32(round(col.pos_shape.w));
    let rel = p - col.pos_shape.xyz;
    if (shape == 0u) {
        // Horizontal floor plane at y = pos.y
        return vec4<f32>(rel.y, 0.0, 1.0, 0.0);
    } else if (shape == 1u) {
        let len = length(rel);
        let n = select(vec3<f32>(0.0, 1.0, 0.0), rel / len, len > 1e-5);
        return vec4<f32>(len - col.ext_friction.x, n.x, n.y, n.z);
    } else {
        // Axis-aligned Box collider
        let b = col.ext_friction.xyz;
        let q = abs(rel) - b;
        let d = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
        // Outward normal estimate
        var n = vec3<f32>(0.0, 1.0, 0.0);
        if (d > 0.0) {
            let sgn = vec3<f32>(
                select(-1.0, 1.0, rel.x >= 0.0),
                select(-1.0, 1.0, rel.y >= 0.0),
                select(-1.0, 1.0, rel.z >= 0.0)
            );
            n = normalize(sgn * max(q, vec3<f32>(0.0)));
        } else {
            if (q.x >= q.y && q.x >= q.z) { n = vec3<f32>(select(-1.0, 1.0, rel.x >= 0.0), 0.0, 0.0); }
            else if (q.y >= q.z) { n = vec3<f32>(0.0, select(-1.0, 1.0, rel.y >= 0.0), 0.0); }
            else { n = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, rel.z >= 0.0)); }
        }
        return vec4<f32>(d, n.x, n.y, n.z);
    }
}

// Pass 3: Grid Update (Gravity + ForceFields + Impulse + Domain Bounds + SDF Colliders with Coulomb Friction)
@compute @workgroup_size(64)
fn cs_grid_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= GRID_TOTAL) {
        return;
    }

    let m_u = atomicLoad(&grid_atomic[idx].m);
    if (m_u == 0u) {
        grid_vel[idx] = vec4<f32>(0.0);
        return;
    }

    let mv = vec3<f32>(
        f32(atomicLoad(&grid_atomic[idx].mv_x)),
        f32(atomicLoad(&grid_atomic[idx].mv_y)),
        f32(atomicLoad(&grid_atomic[idx].mv_z))
    ) / MOM_SCALE;

    // Self-clear consumed grid_atomic node so subsequent substeps can skip cs_clear_grid!
    atomicStore(&grid_atomic[idx].mv_x, 0);
    atomicStore(&grid_atomic[idx].mv_y, 0);
    atomicStore(&grid_atomic[idx].mv_z, 0);
    atomicStore(&grid_atomic[idx].m, 0u);

    let mass = f32(m_u) / MASS_SCALE;
    if (mass <= 1e-7) {
        grid_vel[idx] = vec4<f32>(0.0);
        return;
    }

    let dt = u.step_params.y;
    let damp = exp(-u.step_params.w * dt);
    var v = mv / mass;

    let iz = idx / (GRID_RES * GRID_RES);
    let rem = idx - iz * (GRID_RES * GRID_RES);
    let iy = rem / GRID_RES;
    let ix = rem - iy * GRID_RES;

    let dx = u.domain_min_dx.w;
    let world_p = u.domain_min_dx.xyz + vec3<f32>(f32(ix), f32(iy), f32(iz)) * dx;

    // Gravity
    var accel = u.gravity_floor.xyz;

    // Scene ForceFields (Wind, Vortex, RadialExplosion, GravityZone)
    let nf = min(u.counts.w, 8u);
    for (var fi = 0u; fi < nf; fi = fi + 1u) {
        let f = u.fields[fi];
        if (f.kind_enabled.y == 0u) { continue; }
        let delta = world_p - f.pos_radius.xyz;
        let dist = length(delta);
        if (dist > f.pos_radius.w) { continue; }
        let falloff = 1.0 - dist / max(f.pos_radius.w, 1e-4);
        let kind = f.kind_enabled.x;
        if (kind == 0u) {
            // Wind with gentle gust modulation
            let gust = 0.75 + 0.35 * sin(u.step_params.z * 2.7 + world_p.z * 1.3);
            accel += f.dir_strength.xyz * (f.dir_strength.w * falloff * gust);
        } else if (kind == 1u) {
            // Vortex around Y axis
            let tangent = normalize(vec3<f32>(-delta.z, 0.15, delta.x) + vec3<f32>(1e-5, 0.0, 0.0));
            accel += tangent * (f.dir_strength.w * falloff);
        } else if (kind == 2u) {
            // Radial explosion / repulsor
            let dir = normalize(delta + vec3<f32>(0.0, 1e-4, 0.0));
            accel += dir * (f.dir_strength.w * falloff);
        } else if (kind == 3u) {
            // Gravity override zone
            accel += f.dir_strength.xyz * f.dir_strength.w;
        }
    }

    // Unified 3D Wind Field Aerodynamic Coupling (zero extra storage buffers!)
    if (u.wind_dims_drag.w > 1e-4) {
        let ext = u.wind_dims_drag.xyz * max(u.wind_origin_voxel.w, 0.1);
        let uvw = (world_p - u.wind_origin_voxel.xyz) / max(ext, vec3<f32>(0.5));
        let fallback_w = u.wind_global_dir_spd.xyz * u.wind_global_dir_spd.w;
        var wind_v = fallback_w;
        var wind_turb = 0.25;
        if (uvw.x >= 0.0 && uvw.x <= 1.0 && uvw.y >= 0.0 && uvw.y <= 1.0 && uvw.z >= 0.0 && uvw.z <= 1.0) {
            let edge = min(min(uvw.x, 1.0 - uvw.x), min(min(uvw.y, 1.0 - uvw.y), min(uvw.z, 1.0 - uvw.z)));
            let blend = smoothstep(0.0, 0.15, edge);
            let ws = textureSampleLevel(wind_vel_tex, wind_sampler, uvw, 0.0);
            wind_v = mix(fallback_w, ws.xyz, blend);
            wind_turb = ws.w * blend;
        }
        let flutter_phase = u.step_params.z * 9.5 + world_p.x * 3.1 + world_p.z * 2.7;
        let flutter_vec = vec3<f32>(
            sin(flutter_phase),
            cos(flutter_phase * 0.8) * 0.4,
            cos(flutter_phase * 1.15)
        ) * (wind_turb * 0.45);
        let rel_w = (wind_v + flutter_vec) - v;
        accel += rel_w * u.wind_dims_drag.w;
    }

    v = (v + dt * accel) * damp;

    // One-shot CLI / Interactive Impulse
    if (u.impulse_pos_rad.w > 0.0) {
        let d_imp = length(world_p - u.impulse_pos_rad.xyz);
        if (d_imp < u.impulse_pos_rad.w) {
            let fall = 1.0 - d_imp / u.impulse_pos_rad.w;
            v += u.impulse_vec_debug.xyz * fall;
        }
    }

    // Multi-point Boat Wake / Wading / Script Fluid Impulses
    let n_fi = min(u.counts2.w, 8u);
    for (var fi_i = 0u; fi_i < n_fi; fi_i = fi_i + 1u) {
        let fi = u.fluid_impulses[fi_i];
        if (fi.pos_rad.w > 0.0) {
            let d_fi = length(world_p - fi.pos_rad.xyz);
            if (d_fi < fi.pos_rad.w) {
                let fall = 1.0 - d_fi / fi.pos_rad.w;
                v += fi.vel_pad.xyz * fall;
            }
        }
    }

    // Sculpted Heightfield Terrain Collision + River Flow Map Advection (zero extra storage buffers!)
    if (u.terrain_dims_params.w > 0.5) {
        let uv = vec2<f32>(
            (world_p.x - u.terrain_bounds.x) * u.terrain_bounds.z,
            (world_p.z - u.terrain_bounds.y) * u.terrain_bounds.w
        );
        if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
            let dims = u.terrain_dims_params.xy;
            let hn = sample_tex_bilinear(terrain_height_tex, uv, dims);
            let terrain_h = hn.x;
            let raw_n = hn.yzw;
            let n_len = length(raw_n);
            let n = select(vec3<f32>(0.0, 1.0, 0.0), raw_n / max(n_len, 1e-5), n_len > 1e-4);
            if (world_p.y < terrain_h) {
                let vn = dot(v, n);
                if (vn < 0.0) {
                    let vt = v - vn * n;
                    let vt_len = length(vt);
                    let mu_f = u.terrain_dims_params.z;
                    if (vt_len <= -mu_f * vn) {
                        v = vec3<f32>(0.0);
                    } else {
                        v = vt + (mu_f * vn / max(vt_len, 1e-5)) * vt;
                    }
                }
            }
            if (u.terrain_water_flow.y > 0.5 && world_p.y <= u.terrain_water_flow.x + 0.14) {
                let fl = sample_tex_bilinear(terrain_flow_tex, uv, dims).xy;
                let fl_len = length(fl);
                if (fl_len > 1e-3) {
                    let drag = clamp(dt * u.terrain_water_flow.z, 0.0, 0.45);
                    let target_v = vec3<f32>(fl.x, v.y, fl.y);
                    v = mix(v, target_v, drag);
                }
            }
        }
    }

    // Global floor plane with Coulomb friction
    let floor_y = u.gravity_floor.w;
    if (world_p.y < floor_y && v.y < 0.0) {
        let vn = v.y;
        let vt = vec3<f32>(v.x, 0.0, v.z);
        let vt_len = length(vt);
        let mu_f = 0.45;
        if (vt_len <= -mu_f * vn) {
            v = vec3<f32>(0.0);
        } else {
            v = vt + (mu_f * vn / max(vt_len, 1e-5)) * vt;
        }
    }

    // Static & Animated Kinematic SDF Colliders with moving-boundary Coulomb stick-slip friction
    let nc = min(u.counts2.x, 16u);
    for (var ci = 0u; ci < nc; ci = ci + 1u) {
        let col = u.colliders[ci];
        let res = eval_collider_sdf(col, world_p);
        if (res.x < 0.0) {
            let n = res.yzw;
            let v_col = col.vel_pad.xyz;
            let v_rel = v - v_col;
            let vn = dot(v_rel, n);
            if (vn < 0.0) {
                let vt = v_rel - vn * n;
                let vt_len = length(vt);
                let mu_f = col.ext_friction.w;
                if (vt_len <= -mu_f * vn) {
                    v = v_col;
                } else {
                    v = v_col + vt + (mu_f * vn / max(vt_len, 1e-5)) * vt;
                }
            }
        }
    }

    // 3-cell domain boundary clamp for quadratic B-spline safety
    if (ix < 3u && v.x < 0.0) { v.x = 0.0; }
    if (ix > GRID_RES - 4u && v.x > 0.0) { v.x = 0.0; }
    if (iy < 3u && v.y < 0.0) { v.y = 0.0; }
    if (iy > GRID_RES - 4u && v.y > 0.0) { v.y = 0.0; }
    if (iz < 3u && v.z < 0.0) { v.z = 0.0; }
    if (iz > GRID_RES - 4u && v.z > 0.0) { v.z = 0.0; }

    // Safety velocity cap (advective CFL guard: max 0.5 * dx / dt)
    let max_v = 0.48 * dx / max(dt, 1e-5);
    let spd = length(v);
    if (spd > max_v) {
        v = v * (max_v / spd);
    }

    grid_vel[idx] = vec4<f32>(v, mass);
}

// Pass 4: Grid-to-Particle (G2P) + Deformation Gradient Update & Plasticity Projection
@compute @workgroup_size(64)
fn cs_g2p(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= u.counts.x) {
        return;
    }

    let pm = pos_mass[p];
    let pos = pm.xyz;
    let mass = pm.w;
    if (!(mass > 0.0)) {
        return;
    }

    let meta_bits = bitcast<u32>(rest_cov[p * 2u + 1u].w);
    let mat_kind = meta_bits & 0xFu;
    let flags = (meta_bits >> 16u) & 0xFFu;
    let is_pinned = (flags & 2u) != 0u;

    // Kinematic rigid bodies & pinned cloth vertices do not advect from grid
    if (mat_kind == MAT_KINEMATIC_RIGID || is_pinned) {
        return;
    }

    let dx = u.domain_min_dx.w;
    let inv_dx = u.step_params.x;
    let dt = u.step_params.y;

    let gx = (pos - u.domain_min_dx.xyz) * inv_dx;
    let base_i = vec3<i32>(floor(gx - vec3<f32>(0.5)));
    let fx = gx - vec3<f32>(base_i);

    let wx = array<f32, 3>(0.5 * (1.5 - fx.x) * (1.5 - fx.x), 0.75 - (fx.x - 1.0) * (fx.x - 1.0), 0.5 * (fx.x - 0.5) * (fx.x - 0.5));
    let wy = array<f32, 3>(0.5 * (1.5 - fx.y) * (1.5 - fx.y), 0.75 - (fx.y - 1.0) * (fx.y - 1.0), 0.5 * (fx.y - 0.5) * (fx.y - 0.5));
    let wz = array<f32, 3>(0.5 * (1.5 - fx.z) * (1.5 - fx.z), 0.75 - (fx.z - 1.0) * (fx.z - 1.0), 0.5 * (fx.z - 0.5) * (fx.z - 0.5));

    var new_v = vec3<f32>(0.0);
    var c0 = vec3<f32>(0.0);
    var c1 = vec3<f32>(0.0);
    var c2 = vec3<f32>(0.0);

    for (var oz = 0; oz < 3; oz = oz + 1) {
        let nz = base_i.z + oz;
        if (nz < 0 || nz >= i32(GRID_RES)) { continue; }
        for (var oy = 0; oy < 3; oy = oy + 1) {
            let ny = base_i.y + oy;
            if (ny < 0 || ny >= i32(GRID_RES)) { continue; }
            let wyz = wy[oy] * wz[oz];
            for (var ox = 0; ox < 3; ox = ox + 1) {
                let nx = base_i.x + ox;
                if (nx < 0 || nx >= i32(GRID_RES)) { continue; }
                let w = wx[ox] * wyz;
                let idx = grid_idx(vec3<u32>(u32(nx), u32(ny), u32(nz)));
                let gv = grid_vel[idx].xyz;
                let dpos = (vec3<f32>(f32(ox), f32(oy), f32(oz)) - fx) * dx;
                new_v += w * gv;
                // Column-major outer product v * dpos^T
                c0 += w * gv * dpos.x;
                c1 += w * gv * dpos.y;
                c2 += w * gv * dpos.z;
            }
        }
    }

    let c_scale = 4.0 * inv_dx * inv_dx;
    var new_C = mat3x3<f32>(c0 * c_scale, c1 * c_scale, c2 * c_scale);

    // Clamp advected position strictly inside the 3-cell padded domain
    let pad = 3.05 * dx;
    let lo = u.domain_min_dx.xyz + vec3<f32>(pad);
    let hi = u.domain_min_dx.xyz + vec3<f32>(GRID_RES_F * dx - pad);
    var new_pos = clamp(pos + dt * new_v, lo, hi);
    var new_jp = vel_jp[p].w;

    // Continuous MPM Waterfall Stream Emitter: recycle settled plunge-pool particles seamlessly to lip
    if (mat_kind == MAT_FLUID && u.counts2.z > 0u) {
        let ne = min(u.counts2.z, 4u);
        for (var ei = 0u; ei < ne; ei = ei + 1u) {
            let em = u.fluid_emitters[ei];
            if (em.range_enabled.z != 0u && p >= em.range_enabled.x && p < (em.range_enabled.x + em.range_enabled.y)) {
                if (new_pos.y <= em.recycle_dir_jitter.x || new_pos.y <= lo.y + 0.06) {
                    let h0 = fract(sin(f32(p) * 12.9898 + u.step_params.z * 37.21) * 43758.5453);
                    let h1 = fract(sin(f32(p) * 78.233 - u.step_params.z * 19.73) * 28461.9137);
                    let h2 = fract(sin(f32(p) * 41.137 + u.step_params.z * 53.17) * 19283.4712);
                    let u_across = h0 * 2.0 - 1.0;
                    let u_thick = h1 - 0.5;
                    let jitter = h2 * 2.0 - 1.0;
                    let right = vec3<f32>(em.recycle_dir_jitter.y, 0.0, em.recycle_dir_jitter.z);
                    let fwd_xz = vec2<f32>(em.outflow_vel_thick.x, em.outflow_vel_thick.z);
                    let fwd_len = length(fwd_xz);
                    let fwd = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(fwd_xz.x / fwd_len, 0.0, fwd_xz.y / fwd_len), fwd_len > 1e-4);
                    new_pos = clamp(
                        em.lip_center_hw.xyz + right * (u_across * em.lip_center_hw.w)
                            + vec3<f32>(0.0, u_thick * em.outflow_vel_thick.w, 0.0)
                            + fwd * (abs(u_thick) * 0.25),
                        lo,
                        hi
                    );
                    new_v = em.outflow_vel_thick.xyz + right * (jitter * em.recycle_dir_jitter.w) + vec3<f32>(0.0, -0.35 * abs(u_thick), 0.0);
                    new_jp = 1.0;
                    new_C = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
                }
                break;
            }
        }
    }

    pos_mass[p] = vec4<f32>(new_pos, mass);
    write_C(p, new_C);

    let I3 = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));

    if (mat_kind == MAT_FLUID || mat_kind == MAT_SMOKE) {
        let tr_c = new_C[0].x + new_C[1].y + new_C[2].z;
        let max_j = select(2.0, 3.5, mat_kind == MAT_SMOKE);
        new_jp = clamp((1.0 + dt * tr_c) * new_jp, 0.25, max_j);
        if (mat_kind == MAT_SMOKE) {
            // Gentle aerodynamic drag on smoke so ForceField winds & explosions sculpt wisps smoothly
            new_v = new_v * exp(-1.6 * dt);
        }
    } else if (mat_kind == MAT_ELASTIC || mat_kind == MAT_SNOW || mat_kind == MAT_SAND || mat_kind == MAT_DYNAMIC_RIGID) {
        var F_trial = (I3 + dt * new_C) * read_F(p);

        if (mat_kind == MAT_SNOW || mat_kind == MAT_SAND) {
            // Polar decomposition F = R * S for fast GPU elastoplastic return mapping
            let q = extract_rotation_muller(F_trial, rot_norm[p * 2u], 4u);
            rot_norm[p * 2u] = q;
            let R = quat_to_mat3(q);
            var S = transpose(R) * F_trial;

            let b = p * 3u;
            if (mat_kind == MAT_SNOW) {
                // Stomakhin (2013) snow plasticity: clamp principal stretches & absorb into J_p
                let yc = affine_c[b].w;
                let ys = affine_c[b + 1u].w;
                let lo_s = 1.0 - yc;
                let hi_s = 1.0 + ys;
                let det_old = max(mat3_det(S), 0.05);
                S[0].x = clamp(S[0].x, lo_s, hi_s);
                S[1].y = clamp(S[1].y, lo_s, hi_s);
                S[2].z = clamp(S[2].z, lo_s, hi_s);
                // Damp off-diagonal shear to simulate brittle fracture / snow yield
                let shear_clamp = 0.08;
                S[0].y = clamp(S[0].y, -shear_clamp, shear_clamp);
                S[1].x = S[0].y;
                S[0].z = clamp(S[0].z, -shear_clamp, shear_clamp);
                S[2].x = S[0].z;
                S[1].z = clamp(S[1].z, -shear_clamp, shear_clamp);
                S[2].y = S[1].z;
                let det_new = max(mat3_det(S), 0.05);
                new_jp = clamp(new_jp * (det_old / det_new), 0.2, 8.0);
                F_trial = R * S;
            } else {
                // Drucker-Prager granular sand: zero tensile stress + Coulomb shear cone clamp
                let sin_phi = affine_c[b + 2u].w;
                let mean_s = (S[0].x + S[1].y + S[2].z) / 3.0;
                if (mean_s >= 1.0) {
                    // Pure tension -> sand yields freely to identity
                    F_trial = R;
                } else {
                    let max_dev = (1.0 - mean_s) * sin_phi * 1.4;
                    let dev = S - mean_s * I3;
                    let dev_norm = sqrt(dot(dev[0], dev[0]) + dot(dev[1], dev[1]) + dot(dev[2], dev[2]) + 1e-8);
                    if (dev_norm > max_dev) {
                        S = mean_s * I3 + dev * (max_dev / dev_norm);
                    }
                    F_trial = R * S;
                }
            }

            // Rotation q from extract_rotation_muller(F_trial, ...) already integrates incremental vorticity
        }
        write_F(p, F_trial);
    }

    vel_jp[p] = vec4<f32>(new_v, new_jp);
}
