// Shared Smolder Volume Data Structures, Sparse Brick 5x5x5 4-Bit Sampler,
// Occupancy Bitmask Amanatides-Woo 3D DDA, Procedural SDF/FBM, Dual-Lobe HG Phase,
// and Physical Blackbody Radiation (Windows DX12 FXC-Safe WGSL).

struct VolumeInstanceGpu {
    world_to_local: mat4x4<f32>,
    local_to_world: mat4x4<f32>,
    albedo_density: vec4<f32>,  // xyz = linear albedo, w = density_scale
    emissive_absorb: vec4<f32>, // xyz = linear emissive * intensity, w = absorption_scale
    phase_params: vec4<f32>,    // x = g_fwd, y = g_back, z = lobe_blend, w = multi_scatter
    blackbody_proc: vec4<f32>,  // x = blackbody_temp_k, y = blackbody_intensity, z = fbm_scale, w = edge_softness
    scroll_step: vec4<f32>,     // xyz = scroll_vel, w = world_voxel_step
    meta_flags: vec4<u32>,      // x = source_kind, y = shape_or_sim_slot, z = oct | (stylize<<8) | (flags<<16) | (band_count<<24), w = brick_count
    sparse_offsets: vec4<u32>,  // x = bitmask_off, y = indirection_off, z = gi_occ_off, w = brick_meta_off
    grid_dims_a: vec4<u32>,     // xyz = voxel_dims, w = brick_data_off
    grid_dims_b: vec4<u32>,     // xyz = brick_dims, w = bmx | (bmy<<10) | (bmz<<20)
    gi_occ_dims: vec4<u32>,     // xyz = gi_occ_dims, w = sim_slot
    band_colors: array<vec4<f32>, 4>,
    band_flow_soft: vec4<f32>,  // xyz = flow_speeds[0..2], w = band_softness
};

fn eval_iridescent_band_color(v: VolumeInstanceGpu, wpos: vec3<f32>, time: f32) -> vec4<f32> {
    let band_count = (v.meta_flags.z >> 24u) & 0x7u;
    if (band_count == 0u) {
        return vec4<f32>(v.albedo_density.rgb, 0.0);
    }
    let lp = (v.world_to_local * vec4<f32>(wpos, 1.0)).xyz;
    let y01 = clamp(lp.y + 0.5, 0.0, 1.0);
    let h_coord = lp.x * 2.2 + lp.z * 1.15;
    let soft = max(v.band_flow_soft.w, 0.05);
    let sigma = 0.16 + soft * 0.42;

    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var b = 0u; b < band_count; b = b + 1u) {
        var spd = v.band_flow_soft.x;
        if (b == 1u) { spd = v.band_flow_soft.y; }
        else if (b >= 2u) { spd = v.band_flow_soft.z; }
        let wave = 0.12 * sin(h_coord * (2.5 + f32(b) * 0.9) - time * (1.2 + abs(spd) * 2.5));
        let band_y = (f32(b) + 0.5) / f32(band_count) + wave;
        let diff = (y01 - band_y) / sigma;
        let w = exp(-diff * diff) * max(v.band_colors[b].w, 0.05);
        sum_rgb = sum_rgb + v.band_colors[b].rgb * w;
        sum_w = sum_w + w;
    }
    if (sum_w > 1e-4) {
        let irid = sum_rgb / sum_w;
        return vec4<f32>(mix(v.albedo_density.rgb, irid, 0.88), clamp(sum_w, 0.0, 1.0));
    }
    return vec4<f32>(v.albedo_density.rgb, 0.0);
}

struct TileSegmentGpu {
    vol_indices: u32,
    seg_masks: u32,
    seg_depths: array<u32, 4>,
    _pad0: u32,
    _pad1: u32,
};

const VOL_SOURCE_PROCEDURAL: u32 = 0u;
const VOL_SOURCE_SPARSE_BRICK: u32 = 1u;
const VOL_SOURCE_DYNAMIC_SIM: u32 = 2u;
const VOL_EMPTY_BRICK: u32 = 0xFFFFFFFFu;
const VOL_PI: f32 = 3.14159265;

const VOL_BAYER_4X4 = array<f32, 16>(
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0
);

fn vol_bayer4x4(px: vec2<i32>) -> f32 {
    let idx = (px.y & 3) * 4 + (px.x & 3);
    return (VOL_BAYER_4X4[idx] + 0.5) / 16.0;
}

// Ray vs local [-0.5, 0.5]^3 unit box intersection
fn vol_ray_unit_box(ro: vec3<f32>, rd: vec3<f32>, max_t: f32) -> vec2<f32> {
    let safe_rd = vec3<f32>(
        select(rd.x, 1e-7, abs(rd.x) < 1e-7),
        select(rd.y, 1e-7, abs(rd.y) < 1e-7),
        select(rd.z, 1e-7, abs(rd.z) < 1e-7)
    );
    let inv_rd = vec3<f32>(1.0) / safe_rd;
    let t0 = (vec3<f32>(-0.5) - ro) * inv_rd;
    let t1 = (vec3<f32>( 0.5) - ro) * inv_rd;
    let ts = min(t0, t1);
    let tb = max(t0, t1);
    let t_enter = max(max(ts.x, max(ts.y, ts.z)), 0.0);
    let t_exit = min(min(tb.x, min(tb.y, tb.z)), max_t);
    return vec2<f32>(t_enter, t_exit);
}

// Deterministic 3D hash value noise in [0, 1]
fn vol_hash31(p: vec3<i32>) -> f32 {
    var n = bitcast<u32>(p.x * 374761393 + p.y * 668265263 + p.z * 2147483647);
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return f32(n & 0x00FFFFFFu) / 16777215.0;
}

fn vol_noise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = p - vec3<f32>(i);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let c000 = vol_hash31(i + vec3<i32>(0, 0, 0));
    let c100 = vol_hash31(i + vec3<i32>(1, 0, 0));
    let c010 = vol_hash31(i + vec3<i32>(0, 1, 0));
    let c110 = vol_hash31(i + vec3<i32>(1, 1, 0));
    let c001 = vol_hash31(i + vec3<i32>(0, 0, 1));
    let c101 = vol_hash31(i + vec3<i32>(1, 0, 1));
    let c011 = vol_hash31(i + vec3<i32>(0, 1, 1));
    let c111 = vol_hash31(i + vec3<i32>(1, 1, 1));

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return mix(y0, y1, u.z);
}

fn vol_fbm3(p_in: vec3<f32>, octaves: u32) -> f32 {
    let oct = clamp(octaves, 1u, 4u);
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var i = 0u; i < oct; i = i + 1u) {
        sum = sum + vol_noise3(p) * amp;
        norm = norm + amp;
        p = p * 2.03 + vec3<f32>(13.7, 7.3, 19.1);
        amp = amp * 0.5;
    }
    return sum / max(norm, 1e-4);
}

// Analytical procedural density + temperature in local [-0.5, 0.5]^3
fn vol_sample_procedural(vol: VolumeInstanceGpu, lp: vec3<f32>, time: f32) -> vec3<f32> {
    if (any(abs(lp) > vec3<f32>(0.5))) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    let shape = vol.meta_flags.y;
    let oct = vol.meta_flags.z & 0xFFu;
    let fbm_scale = vol.blackbody_proc.z;
    let soft = clamp(vol.blackbody_proc.w, 0.02, 0.5);

    var base = 0.0;
    if (shape == 0u) {
        base = clamp((0.5 - length(lp)) / soft, 0.0, 1.0);
    } else if (shape == 1u) {
        let q = vec3<f32>(0.5) - abs(lp);
        base = clamp(min(q.x, min(q.y, q.z)) / soft, 0.0, 1.0);
    } else if (shape == 2u) {
        let r = length(lp.xz);
        base = clamp((0.5 - r) / soft, 0.0, 1.0) * clamp((0.5 - abs(lp.y)) / soft, 0.0, 1.0);
    } else {
        let h = clamp(lp.y + 0.5, 0.0, 1.0);
        let col_r = 0.16 + 0.32 * pow(h, 0.75);
        let r = length(lp.xz);
        let rad_m = clamp((col_r - r) / (soft * 0.8 + 0.05), 0.0, 1.0);
        let v_m = clamp(h / 0.15, 0.0, 1.0) * clamp((1.0 - h) / 0.25, 0.0, 1.0);
        base = rad_m * v_m;
    }
    if (base <= 1e-4) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }

    var density = base;
    if (oct > 0u && fbm_scale > 1e-4) {
        let n = vol_fbm3(lp * fbm_scale + vol.scroll_step.xyz * time, oct);
        density = clamp(base * (0.45 + 1.05 * n) - 0.12 * (1.0 - base), 0.0, 1.0);
    }

    var temp = 0.0;
    if (vol.blackbody_proc.y > 1e-4 && vol.blackbody_proc.x > 700.0) {
        let h = clamp(lp.y + 0.5, 0.0, 1.0);
        let r = length(vec3<f32>(lp.x, (lp.y + 0.15) * 0.75, lp.z));
        let nt = vol_fbm3(lp * max(fbm_scale, 2.0) * 1.3 + vol.scroll_step.xyz * time, 3u);
        let core = clamp(1.0 - (r + (0.5 - nt) * 0.18) / 0.34, 0.0, 1.0);
        temp = clamp(core * (1.0 - h * 0.55), 0.0, 1.0);
    }

    // Approximate radial GI self-occlusion for procedural volumes
    let gi_occ = clamp(0.32 + 0.68 * (length(lp) * 2.0), 0.22, 1.0);
    return vec3<f32>(density, temp, gi_occ);
}

// Dual-Lobe Henyey-Greenstein phase function
fn vol_eval_hg(cos_theta: f32, g_in: f32) -> f32 {
    let g = clamp(g_in, -0.92, 0.92);
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) / (4.0 * VOL_PI * denom * sqrt(denom));
}

fn vol_eval_dual_lobe_phase(cos_theta: f32, phase: vec4<f32>) -> f32 {
    let b = clamp(phase.z, 0.0, 1.0);
    return mix(vol_eval_hg(cos_theta, phase.y), vol_eval_hg(cos_theta, phase.x), b);
}

// Physical Planck Blackbody Radiation approximation (Kelvin -> HDR Linear RGB)
fn vol_eval_blackbody_rgb(temp_k: f32) -> vec3<f32> {
    if (temp_k <= 700.0) {
        return vec3<f32>(0.0);
    }
    let t = clamp(temp_k / 100.0, 8.0, 150.0);
    var r = 1.0;
    if (t > 66.0) {
        r = clamp(1.2929362 * pow(t - 60.0, -0.13320476), 0.0, 1.0);
    }
    var g = 0.0;
    if (t <= 66.0) {
        g = clamp(0.3900816 * log(t) - 0.6318414, 0.0, 1.0);
    } else {
        g = clamp(1.1298909 * pow(t - 60.0, -0.07551485), 0.0, 1.0);
    }
    var b = 1.0;
    if (t < 66.0) {
        if (t <= 19.0) {
            b = 0.0;
        } else {
            b = clamp(0.5432068 * log(t - 10.0) - 1.1962541, 0.0, 1.0);
        }
    }
    let lin = pow(vec3<f32>(r, g, b), vec3<f32>(2.2));
    let intensity = pow(clamp((temp_k - 700.0) / 1800.0, 0.0, 8.0), 2.2);
    return lin * intensity;
}
