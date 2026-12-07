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

    // Receiver is INSIDE the volume along the light ray -> 4-Moment Hamburger MBOIT CDF
    // Bias moments slightly toward [0, 1] uniform moments (0.5, 1/3, 0.25, 0.2) for strict Hankel PD
    let alpha = 3e-5;
    let b1 = mix(clamp(m14_sample.x, min_z, max_z), 0.5, alpha);
    let b2 = mix(max(m14_sample.y, b1 * b1), 1.0 / 3.0, alpha);
    let b3 = mix(m14_sample.z, 0.25, alpha);
    let b4 = mix(max(m14_sample.w, b2 * b2), 0.2, alpha);

    // Cholesky LDL^T factorization of 3x3 Hankel matrix [1, b1, b2; b1, b2, b3; b2, b3, b4]
    let l10 = b1;
    let d11 = max(b2 - l10 * l10, 1e-6);
    let l20 = b2;
    let l21 = (b3 - l10 * b2) / d11;
    let d22 = max(b4 - l20 * l20 - l21 * l21 * d11, 1e-6);

    // Forward/back substitution for M * c = (1, z, z^2)^T
    let y1 = z - l10;
    let y2 = z * z - l20 - l21 * y1;
    let c2 = y2 / d22;
    let c1 = y1 / d11 - l21 * c2;
    let c0 = 1.0 - l10 * c1 - l20 * c2;

    // Solve c2 * t^2 + c1 * t + c0 = 0 for the two canonical moment support points t1, t2
    var cdf = clamp((z - min_z) / max(max_z - min_z, 1e-3), 0.0, 1.0);
    if (abs(c2) > 1e-7) {
        let disc = max(c1 * c1 - 4.0 * c0 * c2, 0.0);
        let sqrt_disc = sqrt(disc);
        let q = -0.5 * (c1 + select(-sqrt_disc, sqrt_disc, c1 >= 0.0));
        var t1 = q / c2;
        var t2 = select(t1, c0 / q, abs(q) > 1e-8);
        if (t1 > t2) {
            let tmp = t1;
            t1 = t2;
            t2 = tmp;
        }
        let p_z = c0 + c1 * z + c2 * z * z;
        let w_z = clamp(1.0 / max(p_z, 1e-6), 0.0, 1.0);
        var w1 = 0.0;
        var w2 = 0.0;
        if (abs(t2 - t1) > 1e-6) {
            w1 = clamp(((b1 - w_z * z) - (1.0 - w_z) * t2) / (t1 - t2), 0.0, 1.0);
            w2 = clamp((1.0 - w_z) - w1, 0.0, 1.0);
        } else {
            w1 = 0.5 * (1.0 - w_z);
            w2 = w1;
        }
        cdf = clamp(
            select(0.0, w1, t1 < z) + select(0.0, w2, t2 < z) + 0.5 * w_z,
            0.0,
            1.0
        );
    }
    return exp(-b0 * cdf);
}
