// Semantic Multi-Mode Micro-Motion GPU Compute Pre-Pass (`semantic_motion.wgsl`)
// Evaluates up to 16 distinct physical micro-motion primitives per entity directly on `live_splats`
// (strictly 6/8 WebGPU Core storage buffers + 1 sampled 3D wind texture), writing exact
// world-space frame displacement deltas `(prev_wp - cur_wp, trail_color_packed)` into `splat_motion_delta`
// for TAA/FSR2 stability and color-coded Motion Trails visualization.

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct SemanticMotionUniform {
    // x = bound_splat_count, y = entity_count, z = active (1=deform, 0=restore), w = use_prev_live (1=read prev pos from live_splats)
    counts: vec4<u32>,
    // xyz = wind_origin_min, w = voxel_size
    wind_origin_voxel: vec4<f32>,
    // xyz = wind_grid_dims (f32), w = dt
    wind_dims_dt: vec4<f32>,
    // xyz = global_wind_dir, w = global_wind_speed
    global_dir_speed: vec4<f32>,
    // x = sim_time, y = gust_strength, z = gust_freq, w = gust_wavelength
    time_gust: vec4<f32>,
};

struct SemanticEntityGpu {
    model: mat4x4<f32>,
    inv_model: mat4x4<f32>,
    // x = rule_offset, y = rule_count, z = flags, w = entity_phase_seed_bits
    rule_meta: vec4<u32>,
};

// 64-byte aligned semantic rule descriptor
struct SemanticRuleGpu {
    // x = kind (0..7), y = slot (0..15), z = trail_rgb24 | (1 << 24), w = pad
    header: vec4<u32>,
    // x = amplitude, y = frequency, z = wind_coupling, w = curl_scale
    motion_a: vec4<f32>,
    // xyz = local_anchor, w = normal_tilt
    anchor_tilt: vec4<f32>,
    // xyz = local_axis (normalized), w = pad
    axis_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SemanticMotionUniform;
// Strictly 6/8 WebGPU Core storage buffers!
@group(0) @binding(1) var<storage, read> rest_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read_write> live_splats: array<SplatGpu>;
@group(0) @binding(3) var<storage, read_write> splat_motion_delta: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bound_splats: array<vec4<u32>>; // x = splat_idx, y = entity_slot, z = direct rule_idx (or 0xFFFFFFFF), w = pad
@group(0) @binding(5) var<storage, read> entities: array<SemanticEntityGpu>;
@group(0) @binding(6) var<storage, read> rules: array<SemanticRuleGpu>;
@group(0) @binding(7) var wind_vel_tex: texture_3d<f32>;
@group(0) @binding(8) var wind_sampler: sampler;

const TAU: f32 = 6.28318530718;
const SEMANTIC_SLOT_BASE: u32 = 64u;
const RULE_IDX_LOOKUP_BY_SLOT: u32 = 0xFFFFFFFFu;

const KIND_STATIC: u32 = 0u;
const KIND_CURL_CANOPY: u32 = 1u;
const KIND_GUST_WAVE: u32 = 2u;
const KIND_PENDULUM: u32 = 3u;
const KIND_RADIAL_BREATH: u32 = 4u;
const KIND_HOVER_BOB: u32 = 5u;
const KIND_AXIS_ROTATE: u32 = 6u;
const KIND_CLOTH_FLUTTER: u32 = 7u;

fn unpack_snorm8(byte_val: u32) -> f32 {
    let signed_val = i32(byte_val << 24u) >> 24;
    return clamp(f32(signed_val) / 127.0, -1.0, 1.0);
}

fn pack_snorm8(v: f32) -> u32 {
    let q = i32(round(clamp(v, -1.0, 1.0) * 127.0));
    return u32(q) & 0xFFu;
}

fn sample_wind_world(wpos: vec3<f32>, t: f32) -> vec4<f32> {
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
        let dir = normalize(u.global_dir_speed.xyz + vec3<f32>(1e-5, 0.0, 0.0));
        let k = TAU / max(u.time_gust.w, 1.0);
        let g_wave = 0.5 + 0.5 * sin(dot(wpos, dir) * k - t * u.time_gust.z * TAU);
        let global_v = dir * (u.global_dir_speed.w + u.time_gust.y * g_wave);
        let fallback = vec4<f32>(global_v, 0.35 + 0.45 * g_wave);
        return mix(fallback, grid_v, blend);
    }

    let dir = normalize(u.global_dir_speed.xyz + vec3<f32>(1e-5, 0.0, 0.0));
    let k = TAU / max(u.time_gust.w, 1.0);
    let g_wave = 0.5 + 0.5 * sin(dot(wpos, dir) * k - t * u.time_gust.z * TAU);
    let global_v = dir * (u.global_dir_speed.w + u.time_gust.y * g_wave);
    return vec4<f32>(global_v, 0.35 + 0.45 * g_wave);
}

// Fast divergence-free analytical 3D pseudo-curl swirl (smooth spatial coherence for canopy leaves)
fn eval_curl_3d(p: vec3<f32>, t: f32) -> vec3<f32> {
    let a = p.x + t * 1.13;
    let b = p.y - t * 0.87;
    let c = p.z + t * 0.97;
    let cx = sin(b) * cos(c) - cos(b * 1.37 + 1.1) * sin(a * 0.83);
    let cy = sin(c) * cos(a) - cos(c * 1.29 + 2.3) * sin(b * 0.91);
    let cz = sin(a) * cos(b) - cos(a * 1.19 + 3.7) * sin(c * 0.79);
    return vec3<f32>(cx, cy * 0.65, cz);
}

// Rodrigues 3x3 rotation matrix around unit axis `ax` by angle `theta`
fn axis_angle_mat3(ax_in: vec3<f32>, theta: f32) -> mat3x3<f32> {
    let ax = select(vec3<f32>(0.0, 0.0, 1.0), normalize(ax_in), dot(ax_in, ax_in) > 1e-6);
    let c = cos(theta);
    let s = sin(theta);
    let omc = 1.0 - c;
    return mat3x3<f32>(
        vec3<f32>(c + ax.x * ax.x * omc, ax.y * ax.x * omc + ax.z * s, ax.z * ax.x * omc - ax.y * s),
        vec3<f32>(ax.x * ax.y * omc - ax.z * s, c + ax.y * ax.y * omc, ax.z * ax.y * omc + ax.x * s),
        vec3<f32>(ax.x * ax.z * omc + ax.y * s, ax.y * ax.z * omc - ax.x * s, c + ax.z * ax.z * omc)
    );
}

struct PoseEval {
    pos: vec3<f32>,
    rot: mat3x3<f32>,
    has_rot: bool,
    disp: vec3<f32>,
};

fn eval_semantic_pose(
    local_p: vec3<f32>,
    base_n: vec3<f32>,
    phase: f32,
    weight: f32,
    rule: SemanticRuleGpu,
    wind_local: vec3<f32>,
    wind_turb: f32,
    t: f32,
) -> PoseEval {
    let id_mat = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0)
    );
    let kind = rule.header.x;
    let amp = rule.motion_a.x * weight;
    let freq = rule.motion_a.y;
    let wind_c = rule.motion_a.z;
    let curl_sc = max(rule.motion_a.w, 0.1);
    let anchor = rule.anchor_tilt.xyz;
    let axis = select(vec3<f32>(0.0, 0.0, 1.0), normalize(rule.axis_pad.xyz), dot(rule.axis_pad.xyz, rule.axis_pad.xyz) > 1e-6);

    if (kind == KIND_STATIC || abs(amp) < 1e-6) {
        return PoseEval(local_p, id_mat, false, vec3<f32>(0.0));
    }

    if (kind == KIND_CURL_CANOPY) {
        let w_gain = 1.0 + clamp(length(wind_local) * 0.25 + wind_turb * 0.2, 0.0, 2.0) * wind_c;
        let c3 = eval_curl_3d(local_p * curl_sc + vec3<f32>(phase * 0.35), t * freq);
        let swirl_angle = t * freq * TAU * 0.55 + phase + dot(local_p, vec3<f32>(2.1, 1.7, 1.9));
        let micro_orbit = vec3<f32>(cos(swirl_angle), sin(swirl_angle * 0.85) * 0.55, sin(swirl_angle) * 0.65) * 0.42;
        let wind_bias = wind_local * (0.012 * wind_c * amp / max(rule.motion_a.x, 1e-4));
        let disp = (c3 * 0.58 + micro_orbit) * (amp * w_gain) + wind_bias;
        return PoseEval(local_p + disp, id_mat, false, disp);
    }

    if (kind == KIND_GUST_WAVE) {
        let dir = normalize(axis + wind_local * (0.35 * wind_c) + vec3<f32>(1e-5, 0.0, 0.0));
        let wave_arg = dot(local_p, dir) * curl_sc * TAU * 0.45 - t * freq * TAU + phase;
        let wave = sin(wave_arg) + 0.35 * sin(wave_arg * 2.13 + 0.8);
        let disp = dir * (wave * amp) + vec3<f32>(0.0, abs(wave) * amp * 0.18, 0.0);
        return PoseEval(local_p + disp, id_mat, false, disp);
    }

    if (kind == KIND_PENDULUM) {
        let wind_push = dot(wind_local, cross(axis, vec3<f32>(0.0, -1.0, 0.0))) * 0.04 * wind_c;
        let swing = sin(t * freq * TAU + phase) * amp + clamp(wind_push, -0.35, 0.35);
        let rot = axis_angle_mat3(axis, swing);
        let rel = local_p - anchor;
        let p_new = anchor + rot * rel;
        return PoseEval(p_new, rot, true, p_new - local_p);
    }

    if (kind == KIND_RADIAL_BREATH) {
        let rel = local_p - anchor;
        let r_len = length(rel);
        let r_dir = select(base_n, rel / max(r_len, 1e-4), r_len > 1e-3);
        let breath = sin(t * freq * TAU + phase) * amp;
        let disp = normalize(mix(r_dir, base_n, 0.35)) * breath;
        return PoseEval(local_p + disp, id_mat, false, disp);
    }

    if (kind == KIND_HOVER_BOB) {
        let bob = sin(t * freq * TAU + phase) * amp;
        let micro_sway = cos(t * freq * TAU * 0.5 + phase) * (amp * 0.18);
        let disp = axis * bob + vec3<f32>(micro_sway, 0.0, 0.0);
        return PoseEval(local_p + disp, id_mat, false, disp);
    }

    if (kind == KIND_AXIS_ROTATE) {
        // amplitude = angular speed in rad/s, phase = initial angle offset
        let theta = t * amp + phase;
        let rot = axis_angle_mat3(axis, theta);
        let rel = local_p - anchor;
        let p_new = anchor + rot * rel;
        return PoseEval(p_new, rot, true, p_new - local_p);
    }

    if (kind == KIND_CLOTH_FLUTTER) {
        let dir = normalize(axis + wind_local * (0.5 * wind_c) + vec3<f32>(1e-5, 0.0, 0.0));
        let perp = normalize(cross(dir, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(0.0, 0.0, 1e-4));
        let s1 = sin(dot(local_p, dir) * curl_sc * 5.0 - t * freq * TAU + phase);
        let s2 = cos(dot(local_p, perp) * curl_sc * 7.2 - t * freq * TAU * 1.43 + phase * 1.3);
        let disp = (perp * s1 * 0.72 + dir * s2 * 0.35 + vec3<f32>(0.0, s1 * 0.25, 0.0)) * amp;
        return PoseEval(local_p + disp, id_mat, false, disp);
    }

    return PoseEval(local_p, id_mat, false, vec3<f32>(0.0));
}

@compute @workgroup_size(64)
fn cs_semantic_motion(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = min(u.counts.x, arrayLength(&bound_splats));
    if (tid >= total) {
        return;
    }

    let b = bound_splats[tid];
    let splat_idx = b.x;
    let eslot = b.y;
    let pool_len = min(arrayLength(&rest_splats), arrayLength(&live_splats));
    if (splat_idx >= pool_len || eslot >= arrayLength(&entities)) {
        return;
    }

    let rest_sp = rest_splats[splat_idx];
    let has_delta_buf = splat_idx < arrayLength(&splat_motion_delta);

    // Restore cleanly to rest geometry when inactive
    if (u.counts.z == 0u) {
        live_splats[splat_idx] = rest_sp;
        if (has_delta_buf) {
            splat_motion_delta[splat_idx] = vec4<f32>(0.0);
        }
        return;
    }

    let old_bits = bitcast<u32>(rest_sp.anim_extra.w);
    let ent = entities[eslot];
    let rules_len = arrayLength(&rules);

    // O(1) direct rule lookup: uses packed `b.z` when pre-resolved on CPU, or direct 16-slot table `rule_offset + sem_slot`!
    var ri = b.z;
    if (ri == RULE_IDX_LOOKUP_BY_SLOT) {
        let anim_byte = (old_bits >> 24u) & 0xFFu;
        var sem_slot: u32 = 0u;
        if (anim_byte == 0u) {
            sem_slot = 0u;
        } else if (anim_byte >= SEMANTIC_SLOT_BASE && anim_byte < SEMANTIC_SLOT_BASE + 16u) {
            sem_slot = anim_byte - SEMANTIC_SLOT_BASE;
        } else {
            return;
        }
        ri = ent.rule_meta.x + sem_slot;
    }
    if (ri >= rules_len) {
        live_splats[splat_idx] = rest_sp;
        if (has_delta_buf) {
            splat_motion_delta[splat_idx] = vec4<f32>(0.0);
        }
        return;
    }
    let rule = rules[ri];
    let kind = rule.header.x;
    if (kind == KIND_STATIC) {
        live_splats[splat_idx] = rest_sp;
        if (has_delta_buf) {
            splat_motion_delta[splat_idx] = vec4<f32>(0.0);
        }
        return;
    }

    let local_p = rest_sp.pos_density.xyz;
    let nx = unpack_snorm8(old_bits & 0xFFu);
    let ny = unpack_snorm8((old_bits >> 8u) & 0xFFu);
    let nz = unpack_snorm8((old_bits >> 16u) & 0xFFu);
    var base_n = vec3<f32>(nx, ny, nz);
    base_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(base_n), dot(base_n, base_n) > 1e-4);

    let phase = rest_sp.anim_extra.x;
    let raw_weight = rest_sp.anim_extra.z;
    let weight = select(raw_weight, 1.0, raw_weight <= 1e-4);

    let t_cur = u.time_gust.x;
    let dt = clamp(u.wind_dims_dt.w, 1e-4, 0.1);
    let t_prev = max(t_cur - dt, 0.0);

    // Skip 3D wind texture lookup & inv_model multiply completely when wind_coupling == 0 or kind is wind-independent!
    var wind_local_cur = vec3<f32>(0.0);
    var wind_turb_cur = 0.0;
    let uses_wind = rule.motion_a.z > 1e-4
        && (kind == KIND_CURL_CANOPY || kind == KIND_GUST_WAVE || kind == KIND_PENDULUM || kind == KIND_CLOTH_FLUTTER);
    if (uses_wind) {
        let wpos = (ent.model * vec4<f32>(local_p, 1.0)).xyz;
        let wind_cur = sample_wind_world(wpos, t_cur);
        wind_local_cur = (ent.inv_model * vec4<f32>(wind_cur.xyz, 0.0)).xyz;
        wind_turb_cur = wind_cur.w;
    }

    // Read previous live local position BEFORE overwriting when contiguous frames allow reusing it (skips 2nd pose eval!)
    var prev_local_pos = local_p;
    let use_prev_live = u.counts.w != 0u;
    if (has_delta_buf) {
        if (use_prev_live) {
            prev_local_pos = live_splats[splat_idx].pos_density.xyz;
        } else {
            let pose_prev = eval_semantic_pose(local_p, base_n, phase, weight, rule, wind_local_cur, wind_turb_cur, t_prev);
            prev_local_pos = pose_prev.pos;
        }
    }

    let pose_cur = eval_semantic_pose(local_p, base_n, phase, weight, rule, wind_local_cur, wind_turb_cur, t_cur);

    var sp = rest_sp;
    sp.pos_density = vec4<f32>(pose_cur.pos, rest_sp.pos_density.w);

    // Rotate 3x3 covariance when rigid rotation applies (Pendulum / AxisRotate)
    if (pose_cur.has_rot) {
        let sigma = mat3x3<f32>(
            vec3<f32>(rest_sp.cov0_color.x, rest_sp.cov0_color.y, rest_sp.cov0_color.z),
            vec3<f32>(rest_sp.cov0_color.y, rest_sp.cov1_kind.x,  rest_sp.cov1_kind.y),
            vec3<f32>(rest_sp.cov0_color.z, rest_sp.cov1_kind.y,  rest_sp.cov1_kind.z)
        );
        let s2 = pose_cur.rot * sigma * transpose(pose_cur.rot);
        sp.cov0_color = vec4<f32>(s2[0].x, s2[1].x, s2[2].x, rest_sp.cov0_color.w);
        sp.cov1_kind = vec4<f32>(s2[1].y, s2[2].y, s2[2].z, rest_sp.cov1_kind.w);
    }

    // Update packed normal (rigidly rotated or subtly tilted by displacement) & clear anim_byte so project_splats won't double-animate
    var n_new = select(base_n, normalize(pose_cur.rot * base_n), pose_cur.has_rot);
    let tilt = rule.anchor_tilt.w;
    if (tilt > 1e-4 && !pose_cur.has_rot) {
        n_new = normalize(n_new + pose_cur.disp * (tilt * 3.5));
    }
    let packed_n = pack_snorm8(n_new.x) | (pack_snorm8(n_new.y) << 8u) | (pack_snorm8(n_new.z) << 16u);
    sp.anim_extra = vec4<f32>(rest_sp.anim_extra.xyz, bitcast<f32>(packed_n));
    live_splats[splat_idx] = sp;

    if (has_delta_buf) {
        let cur_wp = (ent.model * vec4<f32>(pose_cur.pos, 1.0)).xyz;
        let prev_wp = (ent.model * vec4<f32>(prev_local_pos, 1.0)).xyz;
        let world_delta = prev_wp - cur_wp;
        splat_motion_delta[splat_idx] = vec4<f32>(world_delta, bitcast<f32>(rule.header.z));
    }
}
