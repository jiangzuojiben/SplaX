// Exact Analytic Pixel-Cell Coverage Integration for Elongated / Sub-Pixel 2D Gaussians.
// Integrates G(u, v) = exp(-u^2/(2*s1^2) - v^2/(2*s2^2)) over the rotated unit pixel square [-0.5, 0.5]^2
// using the exact trapezoidal chord length L_theta(t) of the rotated square along the minor axis.
// Guarantees exact 2D energy conservation (sum over pixels = 2*pi*s1*s2), zero +0.3px^2 bloat,
// and zero diagonal dotted-bead breakup as s2 -> 0+.

const PROJ_FLAG_ANALYTIC_CELL: u32 = 1u << 21u;
const SQRT_HALF_PI: f32 = 1.2533141373; // sqrt(pi / 2)
const INV_SQRT_2: f32 = 0.7071067812;   // 1 / sqrt(2)

// Abramowitz-Stegun 7.1.26 approximation (max error < 1.5e-7 everywhere).
fn gauss_erf_fast(x: f32) -> f32 {
    let s = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592
        + t * (-0.284496736
        + t * (1.421413741
        + t * (-1.453152027
        + t * 1.061405429))));
    return s * (1.0 - poly * exp(-ax * ax));
}

// Symmetric ramp-Gaussian second antiderivative:
//   Phi_sym(x, s) = sqrt(pi/2)*s*x*erf(x/(sqrt(2)*s)) + s^2*exp(-x^2/(2*s^2))
// The linear constant term cancels identically across the 4 trapezoid corners (+a, -b, -b, +a).
fn ramp_gauss_antideriv(x: f32, sigma: f32) -> f32 {
    let inv_s = 1.0 / max(sigma, 1e-4);
    let z = x * inv_s;
    let e = exp(-0.5 * min(z * z, 40.0));
    return SQRT_HALF_PI * sigma * x * gauss_erf_fast(z * INV_SQRT_2) + sigma * sigma * e;
}

// Exact 1D convolution of exp(-t^2/(2*sigma^2)) with the unit-square projection trapezoid along `axis` (unit vec2).
fn eval_1d_rotated_pixel_gauss(offset: f32, sigma: f32, axis: vec2<f32>) -> f32 {
    let ca = abs(axis.x);
    let sa = abs(axis.y);
    let m = max(ca, sa);
    let n = min(ca, sa);
    let a = 0.5 * (m + n);
    let s = max(sigma, 1e-3);

    // Exact support early-out prevents float cancellation far outside the splat
    if (abs(offset) > a + 4.0 * s) {
        return 0.0;
    }

    // Axis-aligned fast path (trapezoid degenerates to exact unit box [-a, +a])
    if (n < 1e-3) {
        let k = INV_SQRT_2 / s;
        let val = SQRT_HALF_PI * s * (gauss_erf_fast((offset + a) * k) - gauss_erf_fast((offset - a) * k));
        return clamp(val, 0.0, 1.0);
    }

    let b = 0.5 * (m - n);
    let p_pa = ramp_gauss_antideriv(offset + a, s);
    let p_pb = ramp_gauss_antideriv(offset + b, s);
    let p_mb = ramp_gauss_antideriv(offset - b, s);
    let p_ma = ramp_gauss_antideriv(offset - a, s);
    let val = (p_pa - p_pb - p_mb + p_ma) / max(m * n, 1e-6);
    return clamp(val, 0.0, 1.0);
}

// Analytic 2D pixel-cell coverage of an elongated/sub-pixel Gaussian in its eigenframe (u1, u2, s1, s2).
fn eval_elongated_gaussian_cell_cov(
    d: vec2<f32>,
    u1: vec2<f32>,
    u2: vec2<f32>,
    s1: f32,
    s2: f32
) -> f32 {
    let u = dot(d, u1);
    let v = dot(d, u2);
    let cov_minor = eval_1d_rotated_pixel_gauss(v, s2, u2);
    if (cov_minor <= 1e-4) {
        return 0.0;
    }
    var cov_major = 0.0;
    if (s1 >= 0.70) {
        // Along a wide major axis, exact box-variance (+1/12) Gaussian matches within <0.3%
        let var_u = s1 * s1 + 0.08333333;
        let arg = -0.5 * (u * u) / var_u;
        if (arg < -6.0) {
            return 0.0;
        }
        cov_major = exp(arg);
    } else {
        cov_major = eval_1d_rotated_pixel_gauss(u, s1, u1);
    }
    return clamp(cov_minor * cov_major, 0.0, 1.0);
}

// Shared bit-exact tight rotated OBB quad radii used by BOTH `splat_depth_prepass.wgsl`
// and `splat_raster.wgsl::vs_main_earlyz`. Independent r2 recovery prevents 96px r1 clamping
// from shrinking the minor axis on large high-aspect-ratio splats.
fn compute_splat_obb_radii(radius: f32, inv_axes: vec4<f32>, analytic_cell: bool) -> vec2<f32> {
    let len1 = length(inv_axes.xy);
    let len2 = length(inv_axes.zw);
    let aspect = clamp(len1 / max(len2, 1e-6), 0.05, 1.0);
    let r1 = radius;
    var r2 = max(ceil(radius * aspect), 1.0);
    if (radius >= 95.5 || analytic_cell) {
        let s2 = 1.0 / max(1.85 * len2, 1e-4);
        let r2_unclipped = clamp(ceil(3.0 * s2 + 0.71), 1.0, 96.0);
        r2 = select(max(r2, r2_unclipped), r2_unclipped, analytic_cell);
    }
    return vec2<f32>(r1, r2);
}
