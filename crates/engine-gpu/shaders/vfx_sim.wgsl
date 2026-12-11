// Niagara-Style Zero-Copy GPU Compute VFX Simulator (`vfx_sim.wgsl`)
// Simulates thousands of independent 3D floating dust mote splats completely on GPU
// (strictly 4/8 WebGPU Core storage buffers + 1 sampled 3D wind texture), writing
// `SplatGpu` directly into `live_splats` and exact `[-vel * dt, trail_rgb]` into `splat_motion_delta`.

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct VfxGpuUniform {
    // x = total_particles, y = emitter_count, z = init_flag (1=seed/respawn all), w = active (1=run, 0=clear)
    counts: vec4<u32>,
    // xyz = wind_origin_min, w = voxel_size
    wind_origin_voxel: vec4<f32>,
    // xyz = wind_grid_dims, w = dt
    wind_dims_dt: vec4<f32>,
    // xyz = global_wind_dir, w = global_wind_speed
    global_dir_speed: vec4<f32>,
    // x = sim_time, y = gust_strength, z = gust_freq, w = gust_wavelength
    time_gust: vec4<f32>,
};

// 144-byte aligned GPU emitter descriptor
struct VfxGpuEmitter {
    // xyz = origin world pos, w = scale
    origin_scale: vec4<f32>,
    // xyz = box half extents (world), w = edge_fade_frac
    box_fade: vec4<f32>,
    // x = life_min, y = life_max, z = speed_min, w = speed_max
    life_speed: vec4<f32>,
    // x = gravity_scale, y = drag, z = wind_coupling, w = curl_strength
    forces_a: vec4<f32>,
    // x = curl_freq, y = twinkle_min, z = twinkle_hz, w = base_size
    forces_b: vec4<f32>,
    // xyz = color_rgb (0..1), w = min_world_radius
    color_minr: vec4<f32>,
    // x = splat_offset, y = particle_start, z = particle_count, w = packed_kind_fp_mat
    layout_info: vec4<u32>,
    // x = trail_rgb_packed, y = flags (bit0=box_wrap, bit1=stretch_vel, bit2=volumetric), z = stretch_factor_bits, w = seed_base
    render_info: vec4<u32>,
};

struct GpuVfxParticle {
    // xyz = world pos, w = age
    pos_age: vec4<f32>,
    // xyz = world vel, w = lifetime
    vel_life: vec4<f32>,
    // x = emitter_idx, y = rng_state, z = seed_u8, w = flags
    state_bits: vec4<u32>,
    // x = base_size, y = twinkle_phase, z = pad, w = pad
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: VfxGpuUniform;
// Strictly 4/8 WebGPU Core storage buffers!
@group(0) @binding(1) var<storage, read> emitters: array<VfxGpuEmitter>;
@group(0) @binding(2) var<storage, read_write> particles: array<GpuVfxParticle>;
@group(0) @binding(3) var<storage, read_write> live_splats: array<SplatGpu>;
@group(0) @binding(4) var<storage, read_write> splat_motion_delta: array<vec4<f32>>;
@group(0) @binding(5) var wind_vel_tex: texture_3d<f32>;
@group(0) @binding(6) var wind_sampler: sampler;

const TAU: f32 = 6.28318530718;

fn hash_u32(v_in: u32) -> u32 {
    var x = v_in;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
    *seed = hash_u32(*seed + 0x9E3779B9u);
    return f32(*seed & 0x00FFFFFFu) / 16777216.0;
}

fn sample_wind_world(wpos: vec3<f32>, t: f32) -> vec4<f32> {
    let dir = normalize(u.global_dir_speed.xyz + vec3<f32>(1e-5, 0.0, 0.0));
    let k = TAU / max(u.time_gust.w, 1.0);
    let g_wave = 0.5 + 0.5 * sin(dot(wpos, dir) * k - t * u.time_gust.z * TAU);
    let global_v = dir * (u.global_dir_speed.w + u.time_gust.y * g_wave);
    let fallback = vec4<f32>(global_v, 0.35 + 0.45 * g_wave);

    let ext = u.wind_dims_dt.xyz * max(u.wind_origin_voxel.w, 0.1);
    let uvw = (wpos - u.wind_origin_voxel.xyz) / max(ext, vec3<f32>(0.5));
    if (uvw.x < 0.0 || uvw.x > 1.0 || uvw.y < 0.0 || uvw.y > 1.0 || uvw.z < 0.0 || uvw.z > 1.0) {
        return fallback;
    }
    let edge = min(min(uvw.x, 1.0 - uvw.x), min(min(uvw.y, 1.0 - uvw.y), min(uvw.z, 1.0 - uvw.z)));
    let blend = smoothstep(0.0, 0.15, edge);
    let grid_v = textureSampleLevel(wind_vel_tex, wind_sampler, uvw, 0.0);
    return mix(fallback, grid_v, blend);
}

fn eval_curl_3d(p: vec3<f32>) -> vec3<f32> {
    let cx = sin(p.y) * cos(p.z) - cos(p.y * 1.37 + 1.1) * sin(p.x * 0.83);
    let cy = sin(p.z) * cos(p.x) - cos(p.z * 1.29 + 2.3) * sin(p.y * 0.91);
    let cz = sin(p.x) * cos(p.y) - cos(p.x * 1.19 + 3.7) * sin(p.z * 0.79);
    return vec3<f32>(cx, cy * 0.65, cz);
}

fn pack_rgb_u8(c: vec3<f32>) -> f32 {
    let r = u32(round(clamp(c.r, 0.0, 1.0) * 255.0)) & 0xFFu;
    let g = u32(round(clamp(c.g, 0.0, 1.0) * 255.0)) & 0xFFu;
    let b = u32(round(clamp(c.b, 0.0, 1.0) * 255.0)) & 0xFFu;
    return bitcast<f32>(r | (g << 8u) | (b << 16u));
}

fn respawn_particle(tid: u32, em: VfxGpuEmitter, em_idx: u32, init_stagger: bool, rng_in: u32) -> GpuVfxParticle {
    var rng = hash_u32(rng_in ^ (tid * 747796405u + em.render_info.w + 2891336453u));
    let ox = (rand01(&rng) * 2.0 - 1.0) * em.box_fade.x;
    let oy = (rand01(&rng) * 2.0 - 1.0) * em.box_fade.y;
    let oz = (rand01(&rng) * 2.0 - 1.0) * em.box_fade.z;
    let pos = em.origin_scale.xyz + vec3<f32>(ox, oy, oz);

    let dir = normalize(vec3<f32>(
        rand01(&rng) * 2.0 - 1.0,
        rand01(&rng) * 2.0 - 1.0,
        rand01(&rng) * 2.0 - 1.0
    ) + vec3<f32>(0.0, 0.01, 0.0));
    let spd = mix(em.life_speed.z, em.life_speed.w, rand01(&rng)) * em.origin_scale.w;
    let life = max(mix(em.life_speed.x, em.life_speed.y, rand01(&rng)), 0.15);
    let age = select(0.0, rand01(&rng) * life * 0.9, init_stagger);
    let sz = em.forces_b.w * mix(0.75, 1.25, rand01(&rng)) * em.origin_scale.w;
    let tw_ph = rand01(&rng) * TAU;
    let seed_u8 = rng & 0xFFu;

    var p: GpuVfxParticle;
    p.pos_age = vec4<f32>(pos, age);
    p.vel_life = vec4<f32>(dir * spd, life);
    p.state_bits = vec4<u32>(em_idx, rng, seed_u8, 1u);
    p.params = vec4<f32>(sz, tw_ph, 0.0, 0.0);
    return p;
}

@compute @workgroup_size(64)
fn cs_vfx_sim(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = min(u.counts.x, arrayLength(&particles));
    if (tid >= total) {
        return;
    }

    var p = particles[tid];
    let em_idx = p.state_bits.x;
    if (em_idx >= u.counts.y || em_idx >= arrayLength(&emitters)) {
        return;
    }
    let em = emitters[em_idx];
    let local_idx = tid - em.layout_info.y;
    let splat_idx = em.layout_info.x + local_idx;
    let has_splat = splat_idx < arrayLength(&live_splats);
    let has_delta = splat_idx < arrayLength(&splat_motion_delta);

    // Inactive -> hide splat cleanly with density = 0
    if (u.counts.w == 0u) {
        if (has_splat) {
            live_splats[splat_idx].pos_density = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        if (has_delta) {
            splat_motion_delta[splat_idx] = vec4<f32>(0.0);
        }
        return;
    }

    if (u.counts.z != 0u || p.state_bits.w == 0u || p.vel_life.w <= 0.01) {
        p = respawn_particle(tid, em, em_idx, true, p.state_bits.y ^ u32(u.time_gust.x * 1000.0));
    }

    let dt = clamp(u.wind_dims_dt.w, 1e-4, 0.1);
    var pos = p.pos_age.xyz;
    let prev_pos = pos;
    var age = p.pos_age.w + dt;
    var vel = p.vel_life.xyz;
    var life = p.vel_life.w;

    if (age >= life) {
        p = respawn_particle(tid, em, em_idx, false, p.state_bits.y + 131u);
        pos = p.pos_age.xyz;
        age = p.pos_age.w;
        vel = p.vel_life.xyz;
        life = p.vel_life.w;
    }

    // Apply Niagara forces: Gravity -> Drag -> WindField DI -> 3D CurlNoiseForce
    vel.y = vel.y - 9.81 * em.forces_a.x * dt;
    let damp = clamp(1.0 - em.forces_a.y * dt, 0.0, 1.0);
    vel = vel * damp;

    if (em.forces_a.z > 1e-4) {
        let w_s = sample_wind_world(pos, u.time_gust.x);
        let couple = clamp(em.forces_a.z * 0.65 * dt, 0.0, 0.85);
        vel = vel + (w_s.xyz - vel) * couple;
    }
    if (em.forces_a.w > 1e-4) {
        let freq = max(em.forces_b.x, 0.05);
        let sp = (pos - em.origin_scale.xyz) * freq + vec3<f32>(u.time_gust.x * 0.18, u.time_gust.x * 0.07, f32(p.state_bits.z) * 0.04);
        vel = vel + eval_curl_3d(sp) * (em.forces_a.w * dt);
    }

    pos = pos + vel * dt;

    // Seamless BoxWrapVolume + smooth edge fade
    var wrap_alpha = 1.0;
    var wrapped = false;
    if ((em.render_info.y & 1u) != 0u) {
        let he = max(em.box_fade.xyz, vec3<f32>(0.1));
        var rel = pos - em.origin_scale.xyz;
        if (rel.x > he.x) { rel.x -= he.x * 2.0; wrapped = true; } else if (rel.x < -he.x) { rel.x += he.x * 2.0; wrapped = true; }
        if (rel.y > he.y) { rel.y -= he.y * 2.0; wrapped = true; } else if (rel.y < -he.y) { rel.y += he.y * 2.0; wrapped = true; }
        if (rel.z > he.z) { rel.z -= he.z * 2.0; wrapped = true; } else if (rel.z < -he.z) { rel.z += he.z * 2.0; wrapped = true; }
        pos = em.origin_scale.xyz + rel;
        let fade_frac = clamp(em.box_fade.w, 0.02, 0.48);
        let dx = clamp((1.0 - abs(rel.x) / he.x) / fade_frac, 0.0, 1.0);
        let dy = clamp((1.0 - abs(rel.y) / he.y) / fade_frac, 0.0, 1.0);
        let dz = clamp((1.0 - abs(rel.z) / he.z) / fade_frac, 0.0, 1.0);
        let m = min(dx, min(dy, dz));
        wrap_alpha = m * m * (3.0 - 2.0 * m);
    }

    p.pos_age = vec4<f32>(pos, age);
    p.vel_life = vec4<f32>(vel, life);
    particles[tid] = p;

    if (!has_splat) {
        return;
    }

    let t_norm = clamp(age / max(life, 0.05), 0.0, 1.0);
    let bell = sin(t_norm * 3.14159265);
    let tw_s = 0.5 + 0.5 * sin(age * em.forces_b.z * TAU + p.params.y);
    let twinkle = mix(clamp(em.forces_b.y, 0.05, 1.0), 1.0, tw_s);
    let alpha = clamp(bell * wrap_alpha * twinkle, 0.0, 1.0);
    let sz = max(p.params.x * (0.45 + 0.55 * bell), em.color_minr.w);
    let s2 = sz * sz;

    // Isotropic spherical disc covariance (true 3D depth occlusion from every angle!)
    var sp: SplatGpu;
    sp.pos_density = vec4<f32>(pos, alpha);
    sp.cov0_color = vec4<f32>(s2, 0.0, 0.0, pack_rgb_u8(em.color_minr.rgb));
    sp.cov1_kind = vec4<f32>(s2, 0.0, s2, bitcast<f32>(em.layout_info.w));
    // Pack +Y normal with anim_mode=0 (Static, GPU sim owns position directly)
    sp.anim_extra = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(0x00007F00u));
    live_splats[splat_idx] = sp;

    if (has_delta) {
        let delta_wp = select(prev_pos - pos, vec3<f32>(0.0), wrapped);
        splat_motion_delta[splat_idx] = vec4<f32>(delta_wp, bitcast<f32>(em.render_info.x));
    }
}
