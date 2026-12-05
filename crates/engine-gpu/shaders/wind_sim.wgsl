// God-of-War Inspired Real-Time GPU 3D Eulerian Wind Field Compute Shaders (`@workgroup_size(4, 4, 4)`)
// Operates on ping-pong Rgba16Float 3D textures (default 32 x 16 x 32):
//   vel_tex: (vx, vy, vz, turbulence)
//   aux_tex: (divergence, pressure, obstacle_mask, 0.0)
// Entry points:
//   1. cs_wind_clear           : zeros velocity & pressure fields
//   2. cs_wind_analytical_bake : ultra-fast AnalyticalFast mode (global gusts + motors, 0 fluid passes)
//   3. cs_wind_scroll_inject   : integer-voxel focus scroll + global wind relax + Wind Motors (Renard coverage) + SDF obstacle deflect
//   4. cs_wind_divergence      : computes div(v) into aux_out.x and resets pressure
//   5. cs_wind_jacobi          : 1 Jacobi pressure iteration into aux_out.y (respecting obstacle Neumann walls)
//   6. cs_wind_project_advect  : pressure projection + vorticity confinement + Semi-Lagrangian backtrace advection + turbulence update

struct WindSimUniform {
    // xyz = volume_origin_min, w = voxel_size
    origin_voxel: vec4<f32>,
    // xyz = grid_dims (u32), w = motor_count
    dims_motors: vec4<u32>,
    // xyz = scroll_delta_i32 (bitcast i32), w = obstacle_count
    scroll_obs: vec4<i32>,
    // xyz = normalized global_direction, w = global_speed
    global_dir_speed: vec4<f32>,
    // x = gust_strength, y = gust_frequency, z = gust_wavelength, w = sim_time
    gust_params: vec4<f32>,
    // x = turbulence_strength, y = turbulence_scale, z = dt, w = dissipation
    turb_sim: vec4<f32>,
    // xyz = guiding_target, w = guiding_weight (<= 0 means inactive)
    guiding_pos_weight: vec4<f32>,
    // x = advection_rate, y = vorticity, z = has_initialized (0/1), w = pad
    fluid_params: vec4<f32>,
};

struct WindMotorGpu {
    // xyz = world position, w = strength
    pos_strength: vec4<f32>,
    // xyz = world axis/direction, w = falloff_exp
    dir_falloff: vec4<f32>,
    // xyz = shape params:
    //   Sphere:   (radius, 0, 0)
    //   Box:      (hx, hy, hz)
    //   Cylinder: (radius, half_height, 0)
    //   Capsule:  (radius, half_height, 0)
    // w = turbulence_inject
    shape_turb: vec4<f32>,
    // xyz = body_velocity (for Wake motors), w = vortex_inward_pull
    vel_inward: vec4<f32>,
    // x = vortex_updraft, y = pulse_freq, z = pulse_amp, w = kind_shape_packed (kind | shape<<8)
    extra_meta: vec4<f32>,
};

struct WindObstacleGpu {
    // xyz = world center, w = shape (0=PlaneY, 1=Sphere, 2=Box)
    pos_shape: vec4<f32>,
    // xyz = half_extents or (radius, 0, 0), w = pad
    extents_pad: vec4<f32>,
    // xyz = kinematic linear velocity, w = pad
    vel_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: WindSimUniform;
// Strictly 2/8 WebGPU storage buffers (Limits::default() budget preserved!)
@group(0) @binding(1) var<storage, read> motors: array<WindMotorGpu>;
@group(0) @binding(2) var<storage, read> obstacles: array<WindObstacleGpu>;
@group(0) @binding(3) var vel_in: texture_3d<f32>;
@group(0) @binding(4) var aux_in: texture_3d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var vel_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var aux_out: texture_storage_3d<rgba16float, write>;

const TAU: f32 = 6.28318530718;

fn w_sanitize_f32(v: f32) -> f32 {
    let ok = (v == v) && (abs(v) < 60000.0);
    return select(0.0, v, ok);
}

fn w_sanitize_vec3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(w_sanitize_f32(v.x), w_sanitize_f32(v.y), w_sanitize_f32(v.z));
}

fn hash31(p: vec3<i32>) -> f32 {
    var n = bitcast<u32>(p.x * 374761393 + p.y * 668265263 + p.z * 2147483647);
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return f32(n & 0xFFFFu) / 65535.0;
}

fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let uu = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let ip = vec3<i32>(i);
    let c000 = hash31(ip + vec3<i32>(0, 0, 0));
    let c100 = hash31(ip + vec3<i32>(1, 0, 0));
    let c010 = hash31(ip + vec3<i32>(0, 1, 0));
    let c110 = hash31(ip + vec3<i32>(1, 1, 0));
    let c001 = hash31(ip + vec3<i32>(0, 0, 1));
    let c101 = hash31(ip + vec3<i32>(1, 0, 1));
    let c011 = hash31(ip + vec3<i32>(0, 1, 1));
    let c111 = hash31(ip + vec3<i32>(1, 1, 1));
    let x00 = mix(c000, c100, uu.x);
    let x10 = mix(c010, c110, uu.x);
    let x01 = mix(c001, c101, uu.x);
    let x11 = mix(c011, c111, uu.x);
    let y0 = mix(x00, x10, uu.y);
    let y1 = mix(x01, x11, uu.y);
    return mix(y0, y1, uu.z);
}

fn clamp_coord(c: vec3<i32>) -> vec3<i32> {
    let max_c = vec3<i32>(u.dims_motors.xyz) - vec3<i32>(1);
    return clamp(c, vec3<i32>(0), max_c);
}

fn eval_global_wind(wpos: vec3<f32>) -> vec4<f32> {
    var dir = u.global_dir_speed.xyz;
    let dlen = length(dir);
    dir = select(vec3<f32>(1.0, 0.0, 0.0), dir / max(dlen, 1e-5), dlen > 1e-4);

    // Ghost-of-Tsushima Guiding Wind blend toward objective target
    if (u.guiding_pos_weight.w > 1e-4) {
        let to_t = u.guiding_pos_weight.xyz - wpos;
        let flat = vec3<f32>(to_t.x, to_t.y * 0.25, to_t.z);
        let flen = length(flat);
        if (flen > 0.2) {
            dir = normalize(mix(dir, flat / flen, clamp(u.guiding_pos_weight.w, 0.0, 1.0)));
        }
    }

    let t = u.gust_params.w;
    let k = TAU / max(u.gust_params.z, 1.0);
    let proj = dot(wpos, dir);
    let cross_proj = wpos.x * -dir.z + wpos.z * dir.x;
    let wave1 = sin(proj * k - t * u.gust_params.y * TAU);
    let wave2 = cos(proj * k * 0.47 + cross_proj * k * 0.31 - t * u.gust_params.y * 3.7);
    let gust_norm = clamp(0.5 + 0.35 * wave1 + 0.15 * wave2, 0.0, 1.5);
    let speed = u.global_dir_speed.w + u.gust_params.x * gust_norm;

    var turb_vec = vec3<f32>(0.0);
    if (u.turb_sim.x > 1e-4) {
        let p = wpos * u.turb_sim.y - dir * (t * (u.global_dir_speed.w * 0.35 + 0.6));
        let nx = value_noise_3d(p + vec3<f32>(3.1, 7.3, 1.7)) * 2.0 - 1.0;
        let ny = value_noise_3d(p + vec3<f32>(19.4, 2.9, 11.2)) * 2.0 - 1.0;
        let nz = value_noise_3d(p + vec3<f32>(5.7, 15.1, 23.8)) * 2.0 - 1.0;
        turb_vec = vec3<f32>(nx, ny * 0.45, nz) * u.turb_sim.x;
    }

    let vel = dir * speed + turb_vec;
    let turb_scalar = max(u.turb_sim.x * (0.4 + 0.6 * gust_norm), 0.0);
    return vec4<f32>(vel, turb_scalar);
}

fn eval_motor(m: WindMotorGpu, wpos: vec3<f32>, voxel_sz: f32, sim_time: f32) -> vec4<f32> {
    let packed = bitcast<u32>(m.extra_meta.w);
    let kind = packed & 0xFFu;
    let shape = (packed >> 8u) & 0xFFu;

    let delta = wpos - m.pos_strength.xyz;
    let axis_raw = m.dir_falloff.xyz;
    let alen = length(axis_raw);
    let axis = select(vec3<f32>(0.0, 1.0, 0.0), axis_raw / max(alen, 1e-5), alen > 1e-4);

    var norm_dist = 2.0;
    var eff_radius = 1.0;
    if (shape == 0u) {
        // Sphere
        let r = max(m.shape_turb.x, 0.1);
        norm_dist = length(delta) / r;
        eff_radius = r;
    } else if (shape == 1u) {
        // Box
        let he = max(m.shape_turb.xyz, vec3<f32>(0.1));
        let q = abs(delta) / he;
        norm_dist = max(q.x, max(q.y, q.z));
        eff_radius = min(he.x, min(he.y, he.z));
    } else if (shape == 2u) {
        // Cylinder
        let r = max(m.shape_turb.x, 0.1);
        let hh = max(m.shape_turb.y, 0.1);
        let h_proj = dot(delta, axis);
        let radial = length(delta - axis * h_proj);
        norm_dist = max(radial / r, abs(h_proj) / hh);
        eff_radius = min(r, hh);
    } else {
        // Capsule
        let r = max(m.shape_turb.x, 0.1);
        let hh = max(m.shape_turb.y, 0.0);
        let h_proj = clamp(dot(delta, axis), -hh, hh);
        let closest = axis * h_proj;
        norm_dist = length(delta - closest) / r;
        eff_radius = r;
    }

    if (norm_dist >= 1.0) {
        return vec4<f32>(0.0);
    }

    // Renard (God of War GDC 2019) sub-voxel analytical coverage scaling
    let coverage = max(smoothstep(0.0, voxel_sz * 0.85, eff_radius), 0.25);
    let w = pow(clamp(1.0 - norm_dist, 0.0, 1.0), max(m.dir_falloff.w, 0.2)) * coverage;

    var pulse = 1.0;
    if (m.extra_meta.y > 1e-4 && m.extra_meta.z > 1e-4) {
        pulse = max(1.0 + m.extra_meta.z * sin(sim_time * m.extra_meta.y * TAU), 0.0);
    }
    let s = m.pos_strength.w * w * pulse;

    var vel = vec3<f32>(0.0);
    if (kind == 0u || kind == 5u) {
        // Directional / SplineFlow
        vel = axis * s;
    } else if (kind == 1u) {
        // Omni
        let d = length(delta);
        let rdir = select(vec3<f32>(0.0, 1.0, 0.0), delta / max(d, 1e-4), d > 1e-4);
        vel = rdir * s;
    } else if (kind == 2u) {
        // Vortex
        let h_proj = dot(delta, axis);
        let rvec = delta - axis * h_proj;
        let rlen = length(rvec);
        let rdir = select(vec3<f32>(1.0, 0.0, 0.0), rvec / max(rlen, 1e-4), rlen > 1e-4);
        let tang = normalize(cross(axis, rdir) + vec3<f32>(1e-5, 0.0, 0.0));
        vel = (tang - rdir * m.vel_inward.w + axis * m.extra_meta.x) * s;
    } else if (kind == 3u) {
        // Wake (moving character/weapon/projectile)
        let bv = m.vel_inward.xyz;
        let vlen = length(bv);
        if (vlen > 0.05) {
            let fwd = bv / vlen;
            let side = delta - fwd * dot(delta, fwd);
            let slen = length(side);
            let sdir = select(vec3<f32>(0.0), side / max(slen, 1e-4), slen > 1e-4);
            let mult = clamp(m.pos_strength.w * 0.15, 0.1, 4.0);
            vel = (bv * 0.85 + sdir * (vlen * 0.35)) * (w * mult);
        }
    } else {
        // ThermalUpdraft (BotW fire updraft column)
        let h_proj = dot(delta, axis);
        let rvec = delta - axis * h_proj;
        let rlen = length(rvec);
        let rdir = select(vec3<f32>(0.0), rvec / max(rlen, 1e-4), rlen > 1e-4);
        let swirl = normalize(cross(axis, rdir) + vec3<f32>(1e-5, 0.0, 1e-5));
        vel = (axis + swirl * 0.22 - rdir * m.vel_inward.w) * s;
    }

    return vec4<f32>(vel, m.shape_turb.w * w * pulse);
}

fn eval_obstacle_sdf(obs: WindObstacleGpu, p: vec3<f32>) -> vec4<f32> {
    let shape = u32(round(obs.pos_shape.w));
    let rel = p - obs.pos_shape.xyz;
    if (shape == 0u) {
        return vec4<f32>(rel.y, 0.0, 1.0, 0.0);
    } else if (shape == 1u) {
        let l = length(rel);
        let n = select(vec3<f32>(0.0, 1.0, 0.0), rel / max(l, 1e-4), l > 1e-4);
        return vec4<f32>(l - obs.extents_pad.x, n);
    } else {
        let b = obs.extents_pad.xyz;
        let q = abs(rel) - b;
        let d = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
        var n = vec3<f32>(0.0, 1.0, 0.0);
        if (d > 0.0) {
            let sgn = vec3<f32>(
                select(-1.0, 1.0, rel.x >= 0.0),
                select(-1.0, 1.0, rel.y >= 0.0),
                select(-1.0, 1.0, rel.z >= 0.0)
            );
            n = normalize(sgn * max(q, vec3<f32>(0.0)) + vec3<f32>(1e-5));
        } else {
            if (q.x >= q.y && q.x >= q.z) { n = vec3<f32>(select(-1.0, 1.0, rel.x >= 0.0), 0.0, 0.0); }
            else if (q.y >= q.z) { n = vec3<f32>(0.0, select(-1.0, 1.0, rel.y >= 0.0), 0.0); }
            else { n = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, rel.z >= 0.0)); }
        }
        return vec4<f32>(d, n);
    }
}

@compute @workgroup_size(4, 4, 4)
fn cs_wind_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dims_motors.x || gid.y >= u.dims_motors.y || gid.z >= u.dims_motors.z) {
        return;
    }
    let p = vec3<i32>(gid);
    textureStore(vel_out, p, vec4<f32>(0.0));
    textureStore(aux_out, p, vec4<f32>(0.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_wind_analytical_bake(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dims_motors.x || gid.y >= u.dims_motors.y || gid.z >= u.dims_motors.z) {
        return;
    }
    let p = vec3<i32>(gid);
    let vs = u.origin_voxel.w;
    let wpos = u.origin_voxel.xyz + (vec3<f32>(gid) + vec3<f32>(0.5)) * vs;

    var res = eval_global_wind(wpos);
    let mcount = min(u.dims_motors.w, 64u);
    for (var i = 0u; i < mcount; i = i + 1u) {
        let contrib = eval_motor(motors[i], wpos, vs, u.gust_params.w);
        res = vec4<f32>(res.xyz + contrib.xyz, res.w + contrib.w);
    }
    let final_v = clamp(w_sanitize_vec3(res.xyz), vec3<f32>(-45.0), vec3<f32>(45.0));
    textureStore(vel_out, p, vec4<f32>(final_v, clamp(w_sanitize_f32(res.w), 0.0, 20.0)));
    textureStore(aux_out, p, vec4<f32>(0.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_wind_scroll_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dims_motors.x || gid.y >= u.dims_motors.y || gid.z >= u.dims_motors.z) {
        return;
    }
    let p = vec3<i32>(gid);
    let dims_i = vec3<i32>(u.dims_motors.xyz);
    let vs = u.origin_voxel.w;
    let dt = clamp(u.turb_sim.z, 0.002, 0.06);
    let wpos = u.origin_voxel.xyz + (vec3<f32>(gid) + vec3<f32>(0.5)) * vs;

    let global_wt = eval_global_wind(wpos);

    // 1. Integer-voxel focus scroll (preserves world-space momentum as camera/player moves!)
    var vel = global_wt.xyz;
    var turb = global_wt.w;
    if (u.fluid_params.z > 0.5) {
        let src = p + u.scroll_obs.xyz;
        if (src.x >= 0 && src.x < dims_i.x && src.y >= 0 && src.y < dims_i.y && src.z >= 0 && src.z < dims_i.z) {
            let prev = textureLoad(vel_in, src, 0);
            vel = w_sanitize_vec3(prev.xyz);
            turb = max(w_sanitize_f32(prev.w) * 0.92, global_wt.w);
        }
    }

    // 2. Relax smoothly toward global prevailing wind + macro gust wave
    let relax = clamp(dt * 2.2, 0.02, 0.42);
    vel = mix(vel, global_wt.xyz, relax);

    // 3. Inject all active analytical Wind Motors (Directional/Omni/Vortex/Wake/Thermal/Spline)
    let mcount = min(u.dims_motors.w, 64u);
    let inject_dt = clamp(dt * 3.5, 0.04, 0.9);
    for (var i = 0u; i < mcount; i = i + 1u) {
        let contrib = eval_motor(motors[i], wpos, vs, u.gust_params.w);
        vel = vel + contrib.xyz * inject_dt;
        turb = turb + contrib.w;
    }

    // 4. Obstacle SDF boundary deflection & wake injection (real wind wrapping around buildings/walls!)
    var obs_mask = 0.0;
    let ocount = u32(clamp(u.scroll_obs.w, 0, 32));
    for (var oi = 0u; oi < ocount; oi = oi + 1u) {
        let obs = obstacles[oi];
        let sd = eval_obstacle_sdf(obs, wpos);
        if (sd.x < vs * 0.55) {
            let n = sd.yzw;
            let v_obs = obs.vel_pad.xyz;
            let v_rel = vel - v_obs;
            let vn = dot(v_rel, n);
            if (sd.x < 0.0) {
                obs_mask = 1.0;
                // Inside obstacle: push toward obstacle velocity + mild tangential slide
                vel = v_obs + (v_rel - vn * n) * 0.15;
            } else if (vn < 0.0) {
                // Near boundary: deflect incoming air tangentially around surface
                vel = vel - vn * n;
                turb = turb + abs(vn) * 0.25;
            }
        }
    }

    vel = clamp(w_sanitize_vec3(vel), vec3<f32>(-45.0), vec3<f32>(45.0));
    textureStore(vel_out, p, vec4<f32>(vel, clamp(w_sanitize_f32(turb), 0.0, 20.0)));
    textureStore(aux_out, p, vec4<f32>(0.0, 0.0, obs_mask, 0.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_wind_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dims_motors.x || gid.y >= u.dims_motors.y || gid.z >= u.dims_motors.z) {
        return;
    }
    let p = vec3<i32>(gid);
    let cur_v = textureLoad(vel_in, p, 0);
    let cur_a = textureLoad(aux_in, p, 0);

    let vx_p = textureLoad(vel_in, clamp_coord(p + vec3<i32>(1, 0, 0)), 0).x;
    let vx_m = textureLoad(vel_in, clamp_coord(p - vec3<i32>(1, 0, 0)), 0).x;
    let vy_p = textureLoad(vel_in, clamp_coord(p + vec3<i32>(0, 1, 0)), 0).y;
    let vy_m = textureLoad(vel_in, clamp_coord(p - vec3<i32>(0, 1, 0)), 0).y;
    let vz_p = textureLoad(vel_in, clamp_coord(p + vec3<i32>(0, 0, 1)), 0).z;
    let vz_m = textureLoad(vel_in, clamp_coord(p - vec3<i32>(0, 0, 1)), 0).z;

    let div = 0.5 * ((vx_p - vx_m) + (vy_p - vy_m) + (vz_p - vz_m));
    textureStore(vel_out, p, cur_v);
    textureStore(aux_out, p, vec4<f32>(clamp(w_sanitize_f32(div), -40.0, 40.0), 0.0, cur_a.z, 0.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_wind_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dims_motors.x || gid.y >= u.dims_motors.y || gid.z >= u.dims_motors.z) {
        return;
    }
    let p = vec3<i32>(gid);
    let cur_v = textureLoad(vel_in, p, 0);
    let cur_a = textureLoad(aux_in, p, 0);

    let p_c = cur_a.y;
    let ap_x = textureLoad(aux_in, clamp_coord(p + vec3<i32>(1, 0, 0)), 0);
    let am_x = textureLoad(aux_in, clamp_coord(p - vec3<i32>(1, 0, 0)), 0);
    let ap_y = textureLoad(aux_in, clamp_coord(p + vec3<i32>(0, 1, 0)), 0);
    let am_y = textureLoad(aux_in, clamp_coord(p - vec3<i32>(0, 1, 0)), 0);
    let ap_z = textureLoad(aux_in, clamp_coord(p + vec3<i32>(0, 0, 1)), 0);
    let am_z = textureLoad(aux_in, clamp_coord(p - vec3<i32>(0, 0, 1)), 0);

    // Neumann wall condition on obstacles: mirror center pressure when neighbor is solid
    let px_p = select(ap_x.y, p_c, ap_x.z > 0.5);
    let px_m = select(am_x.y, p_c, am_x.z > 0.5);
    let py_p = select(ap_y.y, p_c, ap_y.z > 0.5);
    let py_m = select(am_y.y, p_c, am_y.z > 0.5);
    let pz_p = select(ap_z.y, p_c, ap_z.z > 0.5);
    let pz_m = select(am_z.y, p_c, am_z.z > 0.5);

    let p_new = (px_p + px_m + py_p + py_m + pz_p + pz_m - cur_a.x) * (1.0 / 6.0);
    textureStore(vel_out, p, cur_v);
    textureStore(aux_out, p, vec4<f32>(cur_a.x, clamp(w_sanitize_f32(p_new), -40.0, 40.0), cur_a.z, 0.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_wind_project_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dims_motors.x || gid.y >= u.dims_motors.y || gid.z >= u.dims_motors.z) {
        return;
    }
    let p = vec3<i32>(gid);
    let dims_f = vec3<f32>(u.dims_motors.xyz);
    let vs = u.origin_voxel.w;
    let dt = clamp(u.turb_sim.z, 0.002, 0.06);
    let cur_v = textureLoad(vel_in, p, 0);
    let cur_a = textureLoad(aux_in, p, 0);

    // 1. Pressure gradient subtraction for incompressible swirling wakes & vortices
    let p_c = cur_a.y;
    let ap_x = textureLoad(aux_in, clamp_coord(p + vec3<i32>(1, 0, 0)), 0);
    let am_x = textureLoad(aux_in, clamp_coord(p - vec3<i32>(1, 0, 0)), 0);
    let ap_y = textureLoad(aux_in, clamp_coord(p + vec3<i32>(0, 1, 0)), 0);
    let am_y = textureLoad(aux_in, clamp_coord(p - vec3<i32>(0, 1, 0)), 0);
    let ap_z = textureLoad(aux_in, clamp_coord(p + vec3<i32>(0, 0, 1)), 0);
    let am_z = textureLoad(aux_in, clamp_coord(p - vec3<i32>(0, 0, 1)), 0);
    let px_p = select(ap_x.y, p_c, ap_x.z > 0.5);
    let px_m = select(am_x.y, p_c, am_x.z > 0.5);
    let py_p = select(ap_y.y, p_c, ap_y.z > 0.5);
    let py_m = select(am_y.y, p_c, am_y.z > 0.5);
    let pz_p = select(ap_z.y, p_c, ap_z.z > 0.5);
    let pz_m = select(am_z.y, p_c, am_z.z > 0.5);
    let grad_p = 0.5 * vec3<f32>(px_p - px_m, py_p - py_m, pz_p - pz_m);
    var v_proj = w_sanitize_vec3(cur_v.xyz - grad_p);

    // 2. Vorticity confinement + local curl energy into turbulence channel
    let vx_p = textureLoad(vel_in, clamp_coord(p + vec3<i32>(1, 0, 0)), 0).xyz;
    let vx_m = textureLoad(vel_in, clamp_coord(p - vec3<i32>(1, 0, 0)), 0).xyz;
    let vy_p = textureLoad(vel_in, clamp_coord(p + vec3<i32>(0, 1, 0)), 0).xyz;
    let vy_m = textureLoad(vel_in, clamp_coord(p - vec3<i32>(0, 1, 0)), 0).xyz;
    let vz_p = textureLoad(vel_in, clamp_coord(p + vec3<i32>(0, 0, 1)), 0).xyz;
    let vz_m = textureLoad(vel_in, clamp_coord(p - vec3<i32>(0, 0, 1)), 0).xyz;

    let curl = 0.5 * vec3<f32>(
        (vy_p.z - vy_m.z) - (vz_p.y - vz_m.y),
        (vz_p.x - vz_m.x) - (vx_p.z - vx_m.z),
        (vx_p.y - vx_m.y) - (vy_p.x - vy_m.x)
    );
    let curl_mag = length(curl);
    if (u.fluid_params.y > 1e-3 && curl_mag > 1e-4) {
        let grad_hint = normalize(vec3<f32>(
            length(vx_p) - length(vx_m),
            length(vy_p) - length(vy_m),
            length(vz_p) - length(vz_m)
        ) + vec3<f32>(1e-5));
        let f_vort = cross(grad_hint, curl) * u.fluid_params.y * 0.22;
        v_proj = v_proj + clamp(f_vort, vec3<f32>(-8.0), vec3<f32>(8.0)) * dt;
    }

    // 3. Semi-Lagrangian backtrace advection (world meters -> UVW space)
    let uvw = (vec3<f32>(gid) + vec3<f32>(0.5)) / dims_f;
    let extents = dims_f * vs;
    let back_uvw = clamp(
        uvw - (v_proj * (dt * u.fluid_params.x)) / max(extents, vec3<f32>(0.5)),
        vec3<f32>(0.01),
        vec3<f32>(0.99)
    );
    let sampled = textureSampleLevel(vel_in, linear_sampler, back_uvw, 0.0);
    let dissip = clamp(u.turb_sim.w, 0.80, 0.999);
    let adv_v = w_sanitize_vec3(sampled.xyz - grad_p * 0.5) * dissip;

    // Preserve obstacle interior damping
    let final_v = select(adv_v, v_proj * 0.5, cur_a.z > 0.5);
    let final_turb = clamp(max(w_sanitize_f32(sampled.w) * dissip, curl_mag * 0.35), 0.0, 20.0);

    textureStore(vel_out, p, vec4<f32>(clamp(final_v, vec3<f32>(-45.0), vec3<f32>(45.0)), final_turb));
    textureStore(aux_out, p, cur_a);
}
