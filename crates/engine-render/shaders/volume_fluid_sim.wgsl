// Phase 5 Real-Time GPU 3D Fluid/Smoke Simulation (`@workgroup_size(4, 4, 4)`)
// Supports up to 4 stacked 32^3 slots in a single 32x32x128 Rgba16Float 3D atlas:
//   vel_tex:    (vx, vy, vz, divergence)
//   scalar_tex: (density, temperature, fuel, pressure)
// Entry points:
//   1. cs_fluid_clear          : zeros velocity & scalar grids on reset
//   2. cs_fluid_emit_forces    : emitter + buoyancy + fuel combustion + ForceFieldComp + vorticity confinement
//   3. cs_fluid_divergence     : computes div(v) into vel_out.w and resets pressure
//   4. cs_fluid_jacobi         : 1 Jacobi pressure iteration into scalar_out.w
//   5. cs_fluid_project_advect : subtracts grad(p) + Semi-Lagrangian backtrace advection + dissipation

struct FluidSimSlotGpu {
    local_to_world: mat4x4<f32>,
    world_to_local: mat4x4<f32>,
    params_a: vec4<f32>, // x = dt, y = buoyancy, z = vorticity, w = dissipation
    params_b: vec4<f32>, // x = fuel_rate, y = emitter_radius, z = mpm_splat_radius, w = mpm_inject_density
    slot_meta: vec4<u32>, // x = slot_idx, y = mode (0=off, 1=fluid, 2=mpm), z = force_count, w = step_counter
};

struct FluidForceGpu {
    pos_radius: vec4<f32>,
    dir_strength: vec4<f32>,
    kind_pad: vec4<u32>, // x = 0:Wind, 1:Radial, 2:Vortex, 3:Impulse
};

@group(0) @binding(0) var<storage, read> sim_slots: array<FluidSimSlotGpu>;
@group(0) @binding(1) var<storage, read> sim_forces: array<FluidForceGpu>;
@group(0) @binding(2) var vel_in: texture_3d<f32>;
@group(0) @binding(3) var scalar_in: texture_3d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var vel_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var scalar_out: texture_storage_3d<rgba16float, write>;

const GRID_DIM: i32 = 32;

fn sim_sanitize_f32(v: f32) -> f32 {
    // NaN fails `v == v`; clamp keeps half-float safe
    let ok = (v == v) && (abs(v) < 60000.0);
    return select(0.0, v, ok);
}

fn sim_sanitize_vec3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sim_sanitize_f32(v.x), sim_sanitize_f32(v.y), sim_sanitize_f32(v.z));
}

fn slot_coord_clamp(slot_z0: i32, c: vec3<i32>) -> vec3<i32> {
    return vec3<i32>(
        clamp(c.x, 0, GRID_DIM - 1),
        clamp(c.y, 0, GRID_DIM - 1),
        slot_z0 + clamp(c.z, 0, GRID_DIM - 1)
    );
}

fn sim_hash(p: vec3<i32>) -> f32 {
    var n = bitcast<u32>(p.x * 374761393 + p.y * 668265263 + p.z * 2147483647);
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return f32(n & 0xFFFFu) / 65535.0;
}

@compute @workgroup_size(4, 4, 4)
fn cs_fluid_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 32u || gid.y >= 32u || gid.z >= 128u) {
        return;
    }
    let p = vec3<i32>(gid);
    textureStore(vel_out, p, vec4<f32>(0.0));
    textureStore(scalar_out, p, vec4<f32>(0.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_fluid_emit_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 32u || gid.y >= 32u || gid.z >= 128u) {
        return;
    }
    let slot_idx = gid.z >> 5u;
    let sl = sim_slots[slot_idx];
    let p = vec3<i32>(gid);
    let cur_v = textureLoad(vel_in, p, 0);
    let cur_s = textureLoad(scalar_in, p, 0);

    // Only run fluid solver on FluidSim slots (mode == 1); pass through MpmInject slots untouched
    if (sl.slot_meta.y != 1u) {
        textureStore(vel_out, p, cur_v);
        textureStore(scalar_out, p, cur_s);
        return;
    }

    let lz = i32(gid.z & 31u);
    let lc = vec3<i32>(i32(gid.x), i32(gid.y), lz);
    let slot_z0 = i32(slot_idx) * GRID_DIM;
    let uvw = (vec3<f32>(lc) + vec3<f32>(0.5)) / 32.0;
    let lp = uvw - vec3<f32>(0.5);
    let wpos = (sl.local_to_world * vec4<f32>(lp, 1.0)).xyz;

    let dt = clamp(sl.params_a.x, 0.004, 0.05);
    let buoyancy = sl.params_a.y;
    let vorticity = sl.params_a.z;
    let fuel_rate = sl.params_b.x;
    let emit_r = max(sl.params_b.y, 0.06);
    let step_c = i32(sl.slot_meta.w);

    var vel = sim_sanitize_vec3(cur_v.xyz);
    var dens = clamp(sim_sanitize_f32(cur_s.x), 0.0, 4.0);
    var temp = clamp(sim_sanitize_f32(cur_s.y), 0.0, 3.0);
    var fuel = clamp(sim_sanitize_f32(cur_s.z), 0.0, 2.0);

    // 1. Continuous turbulent plume emitter near bottom-center of local box (y = -0.32)
    let emit_center = vec3<f32>(0.0, -0.32, 0.0);
    let dist_e = length(lp - emit_center);
    if (dist_e < emit_r) {
        let falloff = 1.0 - (dist_e / emit_r);
        let turb = 0.65 + 0.70 * sim_hash(lc + vec3<i32>(step_c, step_c * 3, -step_c));
        let inject = falloff * falloff * turb;
        dens = max(dens, clamp(inject * 1.45, 0.0, 1.8));
        temp = max(temp, clamp(inject * (0.85 + fuel_rate * 0.45), 0.0, 1.6));
        fuel = max(fuel, clamp(inject * fuel_rate * 0.65, 0.0, 1.2));
        // Gentle initial upward swirl
        let swirl_x = (sim_hash(lc + vec3<i32>(11, step_c, 7)) - 0.5) * 1.8;
        let swirl_z = (sim_hash(lc + vec3<i32>(29, step_c, 13)) - 0.5) * 1.8;
        vel = vel + vec3<f32>(swirl_x, 2.2 * falloff, swirl_z) * dt;
    }

    // 2. Fuel combustion & thermal buoyancy
    if (fuel > 1e-3 && fuel_rate > 1e-3) {
        let burn = min(fuel, (0.35 + temp) * fuel_rate * dt);
        fuel = max(fuel - burn, 0.0);
        temp = min(temp + burn * 1.8, 2.5);
        dens = min(dens + burn * 0.5, 2.5);
    }
    vel.y = vel.y + buoyancy * (temp - 0.08 * dens) * dt;

    // 3. Vorticity Confinement (crisp curling smoke billows on 32^3 grid)
    if (vorticity > 1e-3) {
        let vx_p = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(1, 0, 0)), 0).xyz;
        let vx_m = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(1, 0, 0)), 0).xyz;
        let vy_p = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(0, 1, 0)), 0).xyz;
        let vy_m = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(0, 1, 0)), 0).xyz;
        let vz_p = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(0, 0, 1)), 0).xyz;
        let vz_m = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(0, 0, 1)), 0).xyz;

        let curl = 0.5 * vec3<f32>(
            (vy_p.z - vy_m.z) - (vz_p.y - vz_m.y),
            (vz_p.x - vz_m.x) - (vx_p.z - vx_m.z),
            (vx_p.y - vx_m.y) - (vy_p.x - vy_m.x)
        );
        let c_mag = length(curl);
        if (c_mag > 1e-4) {
            // Approximate gradient of |curl| using local velocity anisotropy
            let grad_hint = normalize(vec3<f32>(
                length(vx_p) - length(vx_m),
                length(vy_p) - length(vy_m),
                length(vz_p) - length(vz_m)
            ) + vec3<f32>(1e-5, 1e-5, 1e-5));
            let f_vort = cross(grad_hint, curl) * vorticity * 0.28;
            vel = vel + clamp(f_vort, vec3<f32>(-4.0), vec3<f32>(4.0)) * dt;
        }
    }

    // 4. Couple ECS ForceFieldComp (Wind / Radial / Vortex) & Gameplay Impulses!
    let fcount = min(sl.slot_meta.z, 16u);
    for (var fi = 0u; fi < fcount; fi = fi + 1u) {
        let f = sim_forces[fi];
        let kind = f.kind_pad.x;
        let f_dir = f.dir_strength.xyz;
        let strength = f.dir_strength.w;
        var world_accel = vec3<f32>(0.0);
        if (kind == 0u) {
            // Directional Wind across whole volume (scaled gently if radius > 0)
            let d = length(wpos - f.pos_radius.xyz);
            let att = select(1.0, clamp(1.0 - d / max(f.pos_radius.w, 0.2), 0.0, 1.0), f.pos_radius.w < 50.0);
            world_accel = f_dir * (strength * att);
        } else if (kind == 1u) {
            // Radial push / suction
            let delta = wpos - f.pos_radius.xyz;
            let d = length(delta);
            if (d < f.pos_radius.w && d > 1e-4) {
                let att = 1.0 - d / f.pos_radius.w;
                world_accel = (delta / d) * (strength * att);
            }
        } else if (kind == 2u) {
            // Vortex swirl around axis `f_dir`
            let delta = wpos - f.pos_radius.xyz;
            let d = length(delta);
            if (d < f.pos_radius.w && d > 1e-4) {
                let axis = normalize(select(vec3<f32>(0.0, 1.0, 0.0), f_dir, dot(f_dir, f_dir) > 1e-4));
                let tang = normalize(cross(axis, delta) + vec3<f32>(1e-5));
                let att = 1.0 - d / f.pos_radius.w;
                world_accel = tang * (strength * att);
            }
        } else {
            // One-shot gameplay impulse (`ctx.volume.add_fluid_impulse`)
            let d = length(wpos - f.pos_radius.xyz);
            if (d < f.pos_radius.w) {
                let att = 1.0 - d / f.pos_radius.w;
                world_accel = f_dir * (strength * att * 4.0);
            }
        }
        // Transform world acceleration vector into local volume space
        let local_accel = (sl.world_to_local * vec4<f32>(world_accel, 0.0)).xyz;
        vel = vel + local_accel * dt;
    }

    vel = clamp(sim_sanitize_vec3(vel), vec3<f32>(-12.0), vec3<f32>(12.0));
    textureStore(vel_out, p, vec4<f32>(vel, 0.0));
    textureStore(scalar_out, p, vec4<f32>(dens, temp, fuel, cur_s.w));
}

@compute @workgroup_size(4, 4, 4)
fn cs_fluid_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 32u || gid.y >= 32u || gid.z >= 128u) {
        return;
    }
    let slot_idx = gid.z >> 5u;
    let sl = sim_slots[slot_idx];
    let p = vec3<i32>(gid);
    let cur_v = textureLoad(vel_in, p, 0);
    let cur_s = textureLoad(scalar_in, p, 0);
    if (sl.slot_meta.y != 1u) {
        textureStore(vel_out, p, cur_v);
        textureStore(scalar_out, p, cur_s);
        return;
    }
    let lz = i32(gid.z & 31u);
    let lc = vec3<i32>(i32(gid.x), i32(gid.y), lz);
    let slot_z0 = i32(slot_idx) * GRID_DIM;

    let vx_p = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(1, 0, 0)), 0).x;
    let vx_m = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(1, 0, 0)), 0).x;
    let vy_p = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(0, 1, 0)), 0).y;
    let vy_m = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(0, 1, 0)), 0).y;
    let vz_p = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(0, 0, 1)), 0).z;
    let vz_m = textureLoad(vel_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(0, 0, 1)), 0).z;

    let div = 0.5 * ((vx_p - vx_m) + (vy_p - vy_m) + (vz_p - vz_m));
    textureStore(vel_out, p, vec4<f32>(cur_v.xyz, clamp(sim_sanitize_f32(div), -20.0, 20.0)));
    textureStore(scalar_out, p, vec4<f32>(cur_s.xyz, 0.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_fluid_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 32u || gid.y >= 32u || gid.z >= 128u) {
        return;
    }
    let slot_idx = gid.z >> 5u;
    let sl = sim_slots[slot_idx];
    let p = vec3<i32>(gid);
    let cur_s = textureLoad(scalar_in, p, 0);
    if (sl.slot_meta.y != 1u) {
        textureStore(scalar_out, p, cur_s);
        return;
    }
    let lz = i32(gid.z & 31u);
    let lc = vec3<i32>(i32(gid.x), i32(gid.y), lz);
    let slot_z0 = i32(slot_idx) * GRID_DIM;

    let div = textureLoad(vel_in, p, 0).w;
    let px_p = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(1, 0, 0)), 0).w;
    let px_m = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(1, 0, 0)), 0).w;
    let py_p = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(0, 1, 0)), 0).w;
    let py_m = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(0, 1, 0)), 0).w;
    let pz_p = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(0, 0, 1)), 0).w;
    let pz_m = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(0, 0, 1)), 0).w;

    let p_new = (px_p + px_m + py_p + py_m + pz_p + pz_m - div) * (1.0 / 6.0);
    textureStore(scalar_out, p, vec4<f32>(cur_s.xyz, clamp(sim_sanitize_f32(p_new), -20.0, 20.0)));
}

@compute @workgroup_size(4, 4, 4)
fn cs_fluid_project_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 32u || gid.y >= 32u || gid.z >= 128u) {
        return;
    }
    let slot_idx = gid.z >> 5u;
    let sl = sim_slots[slot_idx];
    let p = vec3<i32>(gid);
    let cur_v = textureLoad(vel_in, p, 0);
    let cur_s = textureLoad(scalar_in, p, 0);
    if (sl.slot_meta.y != 1u) {
        textureStore(vel_out, p, cur_v);
        textureStore(scalar_out, p, cur_s);
        return;
    }
    let lz = i32(gid.z & 31u);
    let lc = vec3<i32>(i32(gid.x), i32(gid.y), lz);
    let slot_z0 = i32(slot_idx) * GRID_DIM;

    // 1. Subtract pressure gradient for incompressible swirl
    let px_p = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(1, 0, 0)), 0).w;
    let px_m = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(1, 0, 0)), 0).w;
    let py_p = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(0, 1, 0)), 0).w;
    let py_m = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(0, 1, 0)), 0).w;
    let pz_p = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc + vec3<i32>(0, 0, 1)), 0).w;
    let pz_m = textureLoad(scalar_in, slot_coord_clamp(slot_z0, lc - vec3<i32>(0, 0, 1)), 0).w;
    let grad_p = 0.5 * vec3<f32>(px_p - px_m, py_p - py_m, pz_p - pz_m);
    let v_proj = clamp(sim_sanitize_vec3(cur_v.xyz - grad_p), vec3<f32>(-12.0), vec3<f32>(12.0));

    // 2. Semi-Lagrangian backtrace advection (clamped strictly inside this slot's Z slice!)
    let dt = clamp(sl.params_a.x, 0.004, 0.05);
    let dissip = clamp(sl.params_a.w, 0.85, 0.999);
    let uvw_local = (vec3<f32>(lc) + vec3<f32>(0.5)) / 32.0;
    let back_local = clamp(uvw_local - v_proj * (dt * 0.25), vec3<f32>(0.015), vec3<f32>(0.985));
    let atlas_z = (f32(slot_idx) + back_local.z) * 0.25;
    let sample_uvw = vec3<f32>(back_local.x, back_local.y, atlas_z);

    let adv_v = textureSampleLevel(vel_in, linear_sampler, sample_uvw, 0.0).xyz - grad_p * 0.5;
    let adv_s = textureSampleLevel(scalar_in, linear_sampler, sample_uvw, 0.0);

    // Smooth boundary fade near outer shell so smoke never clips harshly against OBB edges
    let edge_dist = min(min(uvw_local.x, 1.0 - uvw_local.x), min(min(uvw_local.y, 1.0 - uvw_local.y), min(uvw_local.z, 1.0 - uvw_local.z)));
    let edge_fade = smoothstep(0.0, 0.12, edge_dist);

    let final_v = clamp(sim_sanitize_vec3(adv_v * (0.992 * edge_fade)), vec3<f32>(-12.0), vec3<f32>(12.0));
    let final_d = clamp(sim_sanitize_f32(adv_s.x) * dissip * edge_fade, 0.0, 4.0);
    let final_t = clamp(sim_sanitize_f32(adv_s.y) * (dissip * 0.975) * edge_fade, 0.0, 3.0);
    let final_f = clamp(sim_sanitize_f32(adv_s.z) * (dissip * 0.96) * edge_fade, 0.0, 2.0);

    textureStore(vel_out, p, vec4<f32>(final_v, 0.0));
    textureStore(scalar_out, p, vec4<f32>(final_d, final_t, final_f, cur_s.w));
}
