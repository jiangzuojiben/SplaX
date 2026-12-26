// Shared Track B Native Volumetric Gaussian Math (Vol3DGS CVPR 2025 + Condor et al. ACM TOG + 3DGUT)
// Closed-form 1D Beer-Lambert ray integral through 3D Gaussian precision matrix P_v = inv(Sigma_v)
// with analytical erf truncation against opaque G-Buffer depth!

struct VolSplatUniform {
    // x = global density scale, y = resolved blend mode (1=Sorted, 2=Stoch1SPP, 3=Stoch4SPP),
    // z = frame_seed, w = reserved (0.0)
    params: vec4<f32>,
    // x = cpu_opaque_count, y = cpu_vol_count, z = use_cpu_counts (0/1), w = debug_view
    counts: vec4<u32>,
    // x = virtual_w, y = virtual_h, z = stoch_scale (1 or 2), w = flags (bit0=smolder_active)
    dims: vec4<u32>,
};

// Branchless 4-FMA rational erf(u) approximation (max abs error < 4e-4 across all real u)
fn vol_erf_approx(u_in: f32) -> f32 {
    let u = clamp(u_in, -4.5, 4.5);
    let u2 = u * u;
    return tanh(u * (1.128379167 + 0.08943 * u2));
}

// Compute view-space ray (ro_v, rd_v) for pixel UV in [0, 1]^2 (supports Perspective & Orthographic)
fn vol_splat_view_ray(uv: vec2<f32>, cam_viewport_focal: vec4<f32>, cam_params: vec4<f32>) -> array<vec3<f32>, 2> {
    let vw = cam_viewport_focal.x;
    let vh = cam_viewport_focal.y;
    let fx = max(cam_viewport_focal.z, 1e-4);
    let fy = max(cam_viewport_focal.w, 1e-4);
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let is_ortho = cam_params.x > 0.5;
    if (is_ortho) {
        return array<vec3<f32>, 2>(
            vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), 0.0),
            vec3<f32>(0.0, 0.0, -1.0)
        );
    }
    return array<vec3<f32>, 2>(
        vec3<f32>(0.0, 0.0, 0.0),
        normalize(vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -1.0))
    );
}

// Evaluate analytical Beer-Lambert 1D integral along ray r(t) = ro_v + t * rd_v through 3D Gaussian
// centered at `mu_v` with symmetric view-space precision matrix `P = (p00, p01, p02, p11, p12, p22)`,
// truncated analytically to `[0, t_opaque]` via closed-form erf!
// Returns `vec4(alpha, tau, t_max, s_r)`.
fn vol_splat_ray_eval(
    ro_v: vec3<f32>,
    rd_v: vec3<f32>,
    mu_v: vec3<f32>,
    p00: f32,
    p01: f32,
    p02: f32,
    p11: f32,
    p12: f32,
    p22: f32,
    sigma_peak: f32,
    t_opaque: f32
) -> vec4<f32> {
    let d = ro_v - mu_v;
    let pd = vec3<f32>(
        p00 * rd_v.x + p01 * rd_v.y + p02 * rd_v.z,
        p01 * rd_v.x + p11 * rd_v.y + p12 * rd_v.z,
        p02 * rd_v.x + p12 * rd_v.y + p22 * rd_v.z
    );
    let pdelta = vec3<f32>(
        p00 * d.x + p01 * d.y + p02 * d.z,
        p01 * d.x + p11 * d.y + p12 * d.z,
        p02 * d.x + p12 * d.y + p22 * d.z
    );
    let a = max(dot(rd_v, pd), 1e-6);
    let b = dot(rd_v, pdelta);
    let c = dot(d, pdelta);

    let t_max = -b / a;
    let s_r = inverseSqrt(a);
    let dm2 = max(c - (b * b) / a, 0.0);
    if (dm2 > 11.5) {
        return vec4<f32>(0.0, 0.0, t_max, s_r);
    }

    // Full unoccluded optical depth: sigma_peak * sqrt(2*pi) * s_r * exp(-0.5 * dm2)
    let tau_inf = sigma_peak * 2.50662827 * s_r * exp(-0.5 * dm2);
    // Exact Condor et al. / Vol3DGS analytical clipping over [0, t_opaque]
    let inv_s_sqrt2 = 0.70710678 / max(s_r, 1e-5);
    let erf_hi = vol_erf_approx((t_opaque - t_max) * inv_s_sqrt2);
    let erf_lo = vol_erf_approx((-t_max) * inv_s_sqrt2);
    let clip_frac = clamp(0.5 * (erf_hi - erf_lo), 0.0, 1.0);
    let tau = tau_inf * clip_frac;
    let alpha = 1.0 - exp(-tau);
    return vec4<f32>(alpha, tau, t_max, s_r);
}

// Cholesky-factored Beer-Lambert 1D integral (`P = L^T * L` with lower-triangular `L = (l00, l10, l11, l20, l21, l22)`).
// Uses 12 MUL/FMAs instead of 18, guarantees `a >= 1e-6` & `dm2 >= 0` by sum-of-squares, and prevents f16 overflow!
fn vol_splat_ray_eval_chol(
    ro_v: vec3<f32>,
    rd_v: vec3<f32>,
    mu_v: vec3<f32>,
    l00: f32,
    l10: f32,
    l11: f32,
    l20: f32,
    l21: f32,
    l22: f32,
    sigma_peak: f32,
    t_opaque: f32
) -> vec4<f32> {
    let d = ro_v - mu_v;
    let ld = vec3<f32>(
        l00 * rd_v.x,
        l10 * rd_v.x + l11 * rd_v.y,
        l20 * rd_v.x + l21 * rd_v.y + l22 * rd_v.z
    );
    let ldelta = vec3<f32>(
        l00 * d.x,
        l10 * d.x + l11 * d.y,
        l20 * d.x + l21 * d.y + l22 * d.z
    );
    let a = max(dot(ld, ld), 1e-6);
    let b = dot(ld, ldelta);
    let c = dot(ldelta, ldelta);

    let t_max = -b / a;
    let s_r = inverseSqrt(a);
    let dm2 = max(c - (b * b) / a, 0.0);
    if (dm2 > 11.5) {
        return vec4<f32>(0.0, 0.0, t_max, s_r);
    }

    // exp(-0.5 * dm2) == exp2(-0.72134752 * dm2)
    let tau_inf = sigma_peak * 2.50662827 * s_r * exp2(-0.72134752 * dm2);
    let inv_s_sqrt2 = 0.70710678 / max(s_r, 1e-5);
    let erf_hi = vol_erf_approx((t_opaque - t_max) * inv_s_sqrt2);
    let erf_lo = vol_erf_approx((-t_max) * inv_s_sqrt2);
    let clip_frac = clamp(0.5 * (erf_hi - erf_lo), 0.0, 1.0);
    let tau = tau_inf * clip_frac;
    let alpha = 1.0 - exp2(-1.44269504 * tau);
    return vec4<f32>(alpha, tau, t_max, s_r);
}

// Pack view-space sun direction (3 x snorm8) + stylize_mode (2b) + multi_scatter (6b) into 1 u32
fn pack_vol_sun_meta(sun_v: vec3<f32>, stylize_mode: u32, ms: f32) -> u32 {
    let s = normalize(select(vec3<f32>(0.0, 1.0, 0.0), sun_v, dot(sun_v, sun_v) > 1e-5));
    let sx = u32(i32(round(clamp(s.x, -1.0, 1.0) * 127.0))) & 0xFFu;
    let sy = u32(i32(round(clamp(s.y, -1.0, 1.0) * 127.0))) & 0xFFu;
    let sz = u32(i32(round(clamp(s.z, -1.0, 1.0) * 127.0))) & 0xFFu;
    let ms6 = u32(round(clamp(ms, 0.0, 1.0) * 63.0)) & 0x3Fu;
    return sx | (sy << 8u) | (sz << 16u) | ((stylize_mode & 0x3u) << 24u) | (ms6 << 26u);
}

fn unpack_vol_sun_dir(bits: u32) -> vec3<f32> {
    let sx = f32(i32((bits & 0xFFu) << 24u) >> 24) / 127.0;
    let sy = f32(i32(((bits >> 8u) & 0xFFu) << 24u) >> 24) / 127.0;
    let sz = f32(i32(((bits >> 16u) & 0xFFu) << 24u) >> 24) / 127.0;
    let v = vec3<f32>(sx, sy, sz);
    return select(vec3<f32>(0.0, 1.0, 0.0), normalize(v), dot(v, v) > 1e-4);
}
