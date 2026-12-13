// Independent God-of-War Style GPU Wind Foliage Pre-Pass (`wind_foliage.wgsl`)
// Implements Sean Feeley (SIGGRAPH 2019) Spring-Damper sway + Pivot-Root Length-Preserving Arc Bend
// + High-Frequency Turbulence Wiggle directly on `live_splats_buf` BEFORE `project_splats.wgsl`.
// Strictly 5/8 storage buffers + 1 sampled 3D texture (0 impact on project_splats 8/8 budget!).

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct WindFoliageUniform {
    // x = splat_count, y = entity_count, z = active (1=deform, 0=restore), w = pad
    counts: vec4<u32>,
    // xyz = wind_origin_min, w = voxel_size
    wind_origin_voxel: vec4<f32>,
    // xyz = wind_grid_dims (f32), w = dt
    wind_dims_dt: vec4<f32>,
    // xyz = global_dir, w = global_speed
    global_dir_speed: vec4<f32>,
    // x = sim_time, y = gust_strength, z = gust_freq, w = gust_wavelength
    time_gust: vec4<f32>,
};

struct WindFoliageEntity {
    model: mat4x4<f32>,
    inv_model: mat4x4<f32>,
    // x = pivot_y_local, y = height_extent, z = stiffness, w = damping
    spring_params: vec4<f32>,
    // x = bend_scale, y = flutter_scale, z = height_exp, w = flags (bit0=preserve_length, bit1=is_world_space)
    bend_params: vec4<f32>,
};

struct WindSwayState {
    // xyz = local sway displacement at crown, w = smoothed local turbulence
    sway_pos_turb: vec4<f32>,
    // xyz = local sway velocity, w = entity phase seed
    sway_vel_phase: vec4<f32>,
};

struct WindFoliageSplatMeta {
    // x = splat_idx, y = entity_slot, z = flags, w = pad
    packed: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: WindFoliageUniform;
// Strictly 5/8 WebGPU storage buffers (Limits::default() budget preserved!)
@group(0) @binding(1) var<storage, read> rest_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read_write> live_splats: array<SplatGpu>;
@group(0) @binding(3) var<storage, read> splat_meta: array<WindFoliageSplatMeta>;
@group(0) @binding(4) var<storage, read> entities: array<WindFoliageEntity>;
@group(0) @binding(5) var<storage, read_write> sway_states: array<WindSwayState>;
@group(0) @binding(6) var wind_vel_tex: texture_3d<f32>;
@group(0) @binding(7) var wind_sampler: sampler;

const TAU: f32 = 6.28318530718;

fn unpack_snorm8(byte_val: u32) -> f32 {
    let signed_val = i32(byte_val << 24u) >> 24;
    return clamp(f32(signed_val) / 127.0, -1.0, 1.0);
}

fn pack_snorm8(v: f32) -> u32 {
    let q = i32(round(clamp(v, -1.0, 1.0) * 127.0));
    return u32(q) & 0xFFu;
}

fn sample_wind_world(wpos: vec3<f32>) -> vec4<f32> {
    let ext = u.wind_dims_dt.xyz * max(u.wind_origin_voxel.w, 0.1);
    let uvw = (wpos - u.wind_origin_voxel.xyz) / max(ext, vec3<f32>(0.5));
    let in_bounds = uvw.x >= 0.0 && uvw.x <= 1.0 && uvw.y >= 0.0 && uvw.y <= 1.0 && uvw.z >= 0.0 && uvw.z <= 1.0;
    if (in_bounds) {
        let edge = min(min(uvw.x, 1.0 - uvw.x), min(min(uvw.y, 1.0 - uvw.y), min(uvw.z, 1.0 - uvw.z)));
        let blend = smoothstep(0.0, 0.15, edge);
        let grid_v = textureSampleLevel(wind_vel_tex, wind_sampler, uvw, 0.0);
        if (blend >= 0.999) {
            return grid_v;
        }
        // Fallback global analytical wind + macro gust wave (only needed in outer 15% blend shell)
        let dir = normalize(u.global_dir_speed.xyz + vec3<f32>(1e-5, 0.0, 0.0));
        let k = TAU / max(u.time_gust.w, 1.0);
        let g_wave = 0.5 + 0.5 * sin(dot(wpos, dir) * k - u.time_gust.x * u.time_gust.z * TAU);
        let global_v = dir * (u.global_dir_speed.w + u.time_gust.y * g_wave);
        let fallback = vec4<f32>(global_v, 0.35 + 0.45 * g_wave);
        return mix(fallback, grid_v, blend);
    }

    // Outside 3D volume: pure global analytical wind + macro gust wave
    let dir = normalize(u.global_dir_speed.xyz + vec3<f32>(1e-5, 0.0, 0.0));
    let k = TAU / max(u.time_gust.w, 1.0);
    let g_wave = 0.5 + 0.5 * sin(dot(wpos, dir) * k - u.time_gust.x * u.time_gust.z * TAU);
    let global_v = dir * (u.global_dir_speed.w + u.time_gust.y * g_wave);
    return vec4<f32>(global_v, 0.35 + 0.45 * g_wave);
}

// Pass 1: Update per-entity God-of-War Spring-Damper sway ODE
@compute @workgroup_size(64)
fn cs_wind_foliage_update_sway(@builtin(global_invocation_id) gid: vec3<u32>) {
    let eid = gid.x;
    let total_e = min(u.counts.y, min(arrayLength(&entities), arrayLength(&sway_states)));
    if (eid >= total_e) {
        return;
    }

    if (u.counts.z == 0u) {
        sway_states[eid].sway_pos_turb = vec4<f32>(0.0);
        sway_states[eid].sway_vel_phase = vec4<f32>(0.0, 0.0, 0.0, sway_states[eid].sway_vel_phase.w);
        return;
    }

    let ent = entities[eid];
    let pivot_y = ent.spring_params.x;
    let height = max(ent.spring_params.y, 0.15);
    let stiffness = max(ent.spring_params.z, 1.0);
    let damping = max(ent.spring_params.w, 0.2);
    let bend_scale = ent.bend_params.x;

    // Sample wind at entity's upper canopy / blade mid-top
    let crown_local = vec3<f32>(0.0, pivot_y + height * 0.72, 0.0);
    let crown_world = (ent.model * vec4<f32>(crown_local, 1.0)).xyz;
    let wind_w = sample_wind_world(crown_world);

    // Transform wind velocity into entity local space (ignoring translation)
    let wind_local = (ent.inv_model * vec4<f32>(wind_w.xyz, 0.0)).xyz;

    var st = sway_states[eid];
    var pos = st.sway_pos_turb.xyz;
    var vel = st.sway_vel_phase.xyz;
    let target_disp = wind_local * (bend_scale * 0.12);

    // 2-substep semi-implicit Euler spring-damper for rock-solid stability across all stiffness values
    let sub_dt = clamp(u.wind_dims_dt.w, 0.001, 0.05) * 0.5;
    for (var s = 0u; s < 2u; s = s + 1u) {
        let accel = (target_disp - pos) * stiffness - vel * damping;
        vel = clamp(vel + accel * sub_dt, vec3<f32>(-14.0), vec3<f32>(14.0));
        pos = clamp(pos + vel * sub_dt, vec3<f32>(-3.5), vec3<f32>(3.5));
    }

    let smooth_turb = mix(st.sway_pos_turb.w, clamp(wind_w.w, 0.0, 12.0), clamp(sub_dt * 12.0, 0.05, 0.6));
    st.sway_pos_turb = vec4<f32>(pos, smooth_turb);
    st.sway_vel_phase = vec4<f32>(vel, st.sway_vel_phase.w);
    sway_states[eid] = st;
}

// Pass 2: Apply length-preserving arc bend + high-frequency leaf wiggle to every bound splat
@compute @workgroup_size(64)
fn cs_wind_foliage_deform(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = min(u.counts.x, arrayLength(&splat_meta));
    if (tid >= total) {
        return;
    }

    let m = splat_meta[tid].packed;
    let splat_idx = m.x;
    let eslot = m.y;
    let pool_len = min(arrayLength(&rest_splats), arrayLength(&live_splats));
    if (splat_idx >= pool_len || eslot >= arrayLength(&entities) || eslot >= arrayLength(&sway_states)) {
        return;
    }

    let rest_sp = rest_splats[splat_idx];
    var sp = live_splats[splat_idx];

    // On Stop / Deactivate: cleanly restore rest position & packed normal/anim_mode while preserving color
    if (u.counts.z == 0u) {
        sp.pos_density = rest_sp.pos_density;
        sp.anim_extra = rest_sp.anim_extra;
        live_splats[splat_idx] = sp;
        return;
    }

    let ent = entities[eslot];
    let pivot_y = ent.spring_params.x;
    let height = max(ent.spring_params.y, 0.15);
    let flutter = ent.bend_params.y;
    let height_exp = max(ent.bend_params.z, 0.5);
    let flags_u = bitcast<u32>(ent.bend_params.w);
    let preserve_len = (flags_u & 1u) != 0u;

    let local_p = rest_sp.pos_density.xyz;
    let h_above = max(local_p.y - pivot_y, 0.0);
    let h_norm = clamp(h_above / height, 0.0, 1.25);
    let flex = pow(h_norm, height_exp);

    if (flex <= 1e-4) {
        // Clear legacy sine AnimMode while WindFoliage owns sway; skip redundant write if already rest/cleared.
        let old_bits = bitcast<u32>(rest_sp.anim_extra.w);
        let cleared_bits = old_bits & 0x00FFFFFFu;
        if (any(sp.pos_density != rest_sp.pos_density)
            || any(sp.anim_extra.xyz != rest_sp.anim_extra.xyz)
            || bitcast<u32>(sp.anim_extra.w) != cleared_bits)
        {
            sp.pos_density = rest_sp.pos_density;
            sp.anim_extra = vec4<f32>(rest_sp.anim_extra.xyz, bitcast<f32>(cleared_bits));
            live_splats[splat_idx] = sp;
        }
        return;
    }

    let st = sway_states[eslot];

    // Macro spring-damper lean + high-frequency leaf flutter driven by 3D turbulence channel
    let sway = st.sway_pos_turb.xyz;
    let turb = st.sway_pos_turb.w;
    let t = u.time_gust.x;
    let seed = rest_sp.anim_extra.x + st.sway_vel_phase.w + dot(local_p, vec3<f32>(3.7, 5.1, 2.9));
    let wiggle_amp = flutter * (0.22 + 0.32 * turb) * flex;
    let wiggle = vec3<f32>(
        sin(t * 7.8 + seed),
        cos(t * 6.3 + seed * 1.17) * 0.35,
        cos(t * 8.4 + seed * 0.83)
    ) * wiggle_amp;

    var disp = sway * flex + wiggle;

    // God-of-War Length-Preserving Arc Fix: keep distance from root pivot constant as crown leans
    var bent_p = local_p + disp;
    if (preserve_len && h_above > 0.02) {
        let horiz = length(disp.xz);
        let max_horiz = h_above * 0.90;
        let xz_scale = select(1.0, max_horiz / max(horiz, 1e-5), horiz > max_horiz);
        let clamped_xz = disp.xz * xz_scale;
        let ch = length(clamped_xz);
        let dy_arc = sqrt(max(h_above * h_above - ch * ch, 0.0)) - h_above;
        bent_p = vec3<f32>(
            local_p.x + clamped_xz.x,
            local_p.y + dy_arc + disp.y * 0.25,
            local_p.z + clamped_xz.y
        );
    }

    // Subtly tilt packed splat normal along sway direction so pixel lighting shimmers with foliage motion
    let old_bits = bitcast<u32>(rest_sp.anim_extra.w);
    let nx = unpack_snorm8(old_bits & 0xFFu);
    let ny = unpack_snorm8((old_bits >> 8u) & 0xFFu);
    let nz = unpack_snorm8((old_bits >> 16u) & 0xFFu);
    var nrm = vec3<f32>(nx, ny, nz);
    if (dot(nrm, nrm) > 1e-4) {
        nrm = normalize(nrm + vec3<f32>(disp.x, 0.0, disp.z) * (0.45 * flex));
    }
    let new_bits = pack_snorm8(nrm.x) | (pack_snorm8(nrm.y) << 8u) | (pack_snorm8(nrm.z) << 16u);

    sp.pos_density = vec4<f32>(bent_p, rest_sp.pos_density.w);
    sp.anim_extra = vec4<f32>(rest_sp.anim_extra.xyz, bitcast<f32>(new_bits));
    live_splats[splat_idx] = sp;
}
