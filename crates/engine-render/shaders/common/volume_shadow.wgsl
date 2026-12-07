// Shared Smolder 4-Moment MBOIT Volumetric Shadow Structures & Reconstruction
// (Smolder SIGGRAPH 2026 Slides 36-51: Two-Step Early-Out + Omni Octahedral + Zero-PCF Bilinear Moments)

struct VolumePassUniform {
    params_a: vec4<f32>, // x = step_scale, y = time, z = adaptive_half_thresh, w = adaptive_quarter_thresh
    params_b: vec4<f32>, // x = gi_intensity, y = fog_max_distance, z = fog_anisotropy, w = fog_ambient_intensity
    counts: vec4<u32>,   // x = volume_count, y = max_steps, z = flags, w = debug_view
    dims: vec4<u32>,     // x = virtual_w, y = virtual_h, z = tiles_x, w = tiles_y
    start_params: vec4<f32>, // x = fog_start_distance, y = fog_start_fade_distance, zw = 0
};

struct VolShadowSlotGpu {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    atlas_rect: vec4<f32>,
    light_pos_range: vec4<f32>,
    // x = light_index (0xFFFF = sun), y = proj_kind (0=ortho, 1=spot, 2=omni_oct), z = active, w = slot_res_px
    slot_meta: vec4<u32>,
};

// Equal-area Octahedral encoding for single-pass Omni Point Volumetric Shadows (Smolder Slide 45)
fn vol_oct_encode(dir: vec3<f32>) -> vec2<f32> {
    let n = normalize(dir);
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    var oct = n.xz / max(l1, 1e-5);
    if (n.y < 0.0) {
        let sgn = vec2<f32>(select(-1.0, 1.0, oct.x >= 0.0), select(-1.0, 1.0, oct.y >= 0.0));
        oct = (vec2<f32>(1.0) - abs(oct.yx)) * sgn;
    }
    return oct * 0.5 + vec2<f32>(0.5);
}

fn vol_oct_decode(uv01: vec2<f32>) -> vec3<f32> {
    let f = uv01 * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(f.x, 1.0 - abs(f.x) - abs(f.y), f.y);
    if (n.y < 0.0) {
        let sgn = vec2<f32>(select(-1.0, 1.0, n.x >= 0.0), select(-1.0, 1.0, n.z >= 0.0));
        let folded = (vec2<f32>(1.0) - abs(n.zx)) * sgn;
        n.x = folded.x;
        n.z = folded.y;
    }
    return normalize(n);
}

// Reconstruct transmittance in [0, 1] from:
//   m0_sample = (b0_total_optical_depth, min_z, max_z, valid)
//   m14_sample = (b1, b2, b3, b4) normalized power moments of depth in [0, 1]
//   z = receiver depth in [0, 1] along light ray
fn vol_reconstruct_mboit_transmittance(m0_sample: vec4<f32>, m14_sample: vec4<f32>, z: f32) -> f32 {
    let b0 = m0_sample.r;
    if (b0 < 1e-4) {
        return 1.0;
    }
    let min_z = m0_sample.g;
    let max_z = m0_sample.b;
    // Exact zero-ringing bounds when receiver is strictly in front of or behind all volume media!
    if (z <= min_z) {
        return 1.0;
    }
    if (z >= max_z) {
        return exp(-b0);
    }

    // Receiver is INSIDE the volume along the light ray -> 4-Moment MBOIT CDF
    let span = max(max_z - min_z, 1e-3);
    let mean = clamp(m14_sample.x, min_z, max_z);
    let var_z = max(m14_sample.y - mean * mean, 1e-4);
    let sigma = sqrt(var_z);
    let dz = z - mean;
    let skew = clamp(
        (m14_sample.z - 3.0 * mean * m14_sample.y + 2.0 * mean * mean * mean) / max(var_z * sigma, 1e-4),
        -2.0,
        2.0
    );
    // Kurtosis excess softly sharpens compact cores while preserving monotone smoothness
    let mu4 = max(
        m14_sample.w - 4.0 * mean * m14_sample.z + 6.0 * mean * mean * m14_sample.y - 3.0 * mean * mean * mean * mean,
        var_z * var_z
    );
    let kurt_scale = clamp(sqrt(mu4) / max(var_z, 1e-4), 0.75, 2.2);
    let z_eff = (dz / max(sigma, span * 0.08)) - 0.10 * skew;
    let cdf_logistic = 1.0 / (1.0 + exp(-1.65 * clamp(kurt_scale * 0.65, 0.7, 1.4) * z_eff));
    let cdf_lin = clamp((z - min_z) / span, 0.0, 1.0);
    let frac = clamp(mix(cdf_logistic, cdf_lin, 0.25), 0.0, 1.0);
    return exp(-b0 * frac);
}
