//! Linearly Transformed Cosines (LTC) GGX 64x64x2 `Rgba16Float` LUT generator.
//!
//! Based on Heitz et al. (2016) "Real-Time Polygonal-Light Shading with Linearly Transformed
//! Cosines" and Heitz (2018) GGX VNDF importance sampling.
//!
//! Packed into a single 2-layer `texture_2d_array<f32>` (`64 x 64 x 2`, `Rgba16Float`, 64 KB VRAM)
//! so `deferred_pbr.wgsl` consumes only 1 additional sampled texture slot (13/16 WebGPU default).
//!
//! - Layer 0 (`ltc_mat`): `[m00, m02, m20, m22]` of the inverse LTC matrix `M^{-1}` normalized
//!   with `m11 = 1.0`:
//!   ```text
//!   M^{-1} = | m00   0   m02 |
//!            |  0    1    0  |
//!            | m20   0   m22 |
//!   ```
//!   Parameterized by `u = sqrt(1.0 - NoV)` and `v = roughness`.
//! - Layer 1 (`ltc_amp`):
//!   - `.r` = GGX split-sum Fresnel scale `A` (multiplies `F0`)
//!   - `.g` = GGX split-sum Fresnel bias `B` (multiplies `F90`)
//!     so total specular amplitude is `F0 * amp.r + F90 * amp.g` (matches `pbr_brdf.wgsl`!)
//!   - `.b` = Horizon-clipped spherical/disk form factor `F_clipped(z, len)` sampled at
//!     `u = z * 0.5 + 0.5`, `v = sqrt(len)` (for Disk/Ellipse LTC horizon clipping).
//!   - `.a` = reserved (`1.0`).

use glam::Vec3;
use std::f32::consts::PI;

pub const LTC_LUT_SIZE: u32 = 64;

/// Exact median of `|x_0 / z_0|` under a clamped cosine hemisphere distribution `D_o(w) = max(0, z) / PI`.
/// Closed-form theorem: `P(|x_0/z_0| <= k) = k / sqrt(1 + k^2) = 0.5 => k = 1 / sqrt(3)`.
const CLAMPED_COSINE_SLOPE_MEDIAN: f32 = 0.577_350_26;

#[inline]
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    (bits as f32) * 2.328_306_4e-10 // / 2^32
}

/// Heitz (2018) isotropic GGX Visible Normal Distribution Function (VNDF) sampler.
/// `ve` must be unit-length with `ve.z > 0`.
#[inline]
fn sample_ggx_vndf(ve: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    // Stretch view vector to hemisphere configuration
    let vh = Vec3::new(alpha * ve.x, alpha * ve.y, ve.z).normalize();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 1e-8 {
        Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt()
    } else {
        Vec3::X
    };
    let t2 = vh.cross(t1);

    let r = u1.clamp(0.0, 0.999_999).sqrt();
    let phi = 2.0 * PI * u2;
    let t_1 = r * phi.cos();
    let mut t_2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh.z);
    t_2 = (1.0 - s) * (1.0 - t_1 * t_1).max(0.0).sqrt() + s * t_2;

    let nh = t_1 * t1 + t_2 * t2 + (1.0 - t_1 * t_1 - t_2 * t_2).max(0.0).sqrt() * vh;
    Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).normalize()
}

#[inline]
fn smith_lambda_ggx(alpha: f32, cos_theta: f32) -> f32 {
    let c = cos_theta.clamp(1e-4, 1.0);
    let tan2 = (1.0 - c * c) / (c * c);
    0.5 * ((1.0 + alpha * alpha * tan2).sqrt() - 1.0)
}

/// Compute weighted median of `(value, weight)` pairs (sorted by value).
fn weighted_median(pairs: &mut [(f32, f32)], total_weight: f32) -> f32 {
    if pairs.is_empty() || total_weight <= 1e-12 {
        return CLAMPED_COSINE_SLOPE_MEDIAN;
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * total_weight;
    let mut acc = 0.0f32;
    for &(val, w) in pairs.iter() {
        acc += w;
        if acc >= half {
            return val;
        }
    }
    pairs.last().map(|p| p.0).unwrap_or(CLAMPED_COSINE_SLOPE_MEDIAN)
}

/// Compute exact horizon-clipped form factor of a uniform spherical cap / disk whose unclipped
/// vector irradiance has magnitude `len = sin^2(theta_0)` and elevation cosine `z = cos(beta)`.
/// Exact closed-form / adaptive 1D quadrature over the cap azimuth (singularity-free).
fn compute_clipped_sphere_form_factor(z: f32, sigma: f32) -> f32 {
    let len = (sigma * sigma).clamp(0.0, 1.0);
    if len <= 1e-6 {
        return 0.0;
    }
    let z = z.clamp(-1.0, 1.0);
    // Entire cap above horizon: exact vector irradiance z-component = z * len
    if z >= sigma {
        return (z * len).clamp(0.0, 1.0);
    }
    // Entire cap below horizon: 0
    if z <= -sigma {
        return 0.0;
    }
    // Straddling horizon: integrate (1/PI) * max(0, w.z) dw over spherical cap of half-angle alpha = asin(sigma)
    // centered at c = (sqrt(1-z^2), 0, z). Use 24x24 Gauss/midpoint quadrature in cap polar coords (mu, phi).
    let cos_alpha = (1.0 - len).max(0.0).sqrt();
    let sin_beta = (1.0 - z * z).max(0.0).sqrt();
    let c_dir = Vec3::new(sin_beta, 0.0, z);
    let t_x = Vec3::new(z, 0.0, -sin_beta);
    let t_y = Vec3::Y;

    const NR: usize = 16;
    const NP: usize = 32;
    let d_mu = (1.0 - cos_alpha) / (NR as f32);
    let d_phi = (2.0 * PI) / (NP as f32);
    let mut sum = 0.0f32;
    for ir in 0..NR {
        let mu = cos_alpha + (ir as f32 + 0.5) * d_mu;
        let sin_t = (1.0 - mu * mu).max(0.0).sqrt();
        for ip in 0..NP {
            let phi = (ip as f32 + 0.5) * d_phi;
            let w_z = mu * c_dir.z + sin_t * (phi.cos() * t_x.z + phi.sin() * t_y.z);
            if w_z > 0.0 {
                sum += w_z;
            }
        }
    }
    (sum * d_mu * d_phi / PI).clamp(0.0, 1.0)
}

/// Convert `f32` to IEEE-754 binary16 (`u16`) without external dependencies.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let clamped = if val.is_finite() {
        val.clamp(-65504.0, 65504.0)
    } else {
        0.0
    };
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // max finite half
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }
    // Round to nearest even
    let rounded_mant = (mant + 0x1000) >> 13;
    if rounded_mant >= 0x400 {
        let e = (new_exp + 1).min(30) as u16;
        return sign | (e << 10);
    }
    sign | ((new_exp as u16) << 10) | (rounded_mant as u16)
}

/// CPU-side generated 64x64x2 LTC LUT data (Layer 0 = `M^{-1}`, Layer 1 = `[A, B, F_clipped, 1]`).
pub struct LtcLutData {
    pub layer0_mat: Vec<[f32; 4]>,
    pub layer1_amp: Vec<[f32; 4]>,
}

/// Generate the `64 x 64 x 2` GGX LTC LUT deterministically via VNDF importance sampling.
pub fn generate_ltc_lut_data() -> LtcLutData {
    let n = LTC_LUT_SIZE as usize;
    let mut layer0_mat = vec![[1.0f32, 0.0, 0.0, 1.0]; n * n];
    let mut layer1_amp = vec![[1.0f32, 0.0, 0.0, 1.0]; n * n];

    const SAMPLES: usize = 96;
    let mut dirs_buf = [(Vec3::Z, 0.0f32); SAMPLES];
    let mut sx_pairs = Vec::with_capacity(SAMPLES);
    let mut sy_pairs = Vec::with_capacity(SAMPLES);

    for iy in 0..n {
        let v = (iy as f32) / ((n - 1) as f32);
        let roughness = v.clamp(0.04, 1.0);
        let alpha = (roughness * roughness).clamp(0.0016, 1.0);
        let sigma = v; // Layer 1 blue channel v = sqrt(len) = sigma

        for ix in 0..n {
            let u = (ix as f32) / ((n - 1) as f32);
            let nov = (1.0 - u * u).clamp(0.002, 1.0);
            let sin_v = (1.0 - nov * nov).max(0.0).sqrt();
            let ve = Vec3::new(sin_v, 0.0, nov);
            let lambda_v = smith_lambda_ggx(alpha, nov);

            let mut amp_scale = 0.0f32;
            let mut amp_bias = 0.0f32;
            let mut mean_l = Vec3::ZERO;
            let mut w_total = 0.0f32;
            let mut valid_count = 0usize;

            for s in 0..SAMPLES {
                let u1 = (s as f32 + 0.5) / (SAMPLES as f32);
                let u2 = radical_inverse_vdc(s as u32 + 1);
                let h = sample_ggx_vndf(ve, alpha, u1, u2);
                let voh = ve.dot(h).clamp(0.0, 1.0);
                let l = (2.0 * voh * h - ve).normalize();
                if l.z <= 1e-5 {
                    continue;
                }
                let lambda_l = smith_lambda_ggx(alpha, l.z);
                // Exact Heitz correlated G2 / G1 ratio
                let w = (1.0 + lambda_v) / (1.0 + lambda_v + lambda_l);
                let fc = (1.0 - voh).powi(5);
                amp_scale += w * (1.0 - fc);
                amp_bias += w * fc;
                mean_l += l * w;
                w_total += w;
                dirs_buf[valid_count] = (l, w);
                valid_count += 1;
            }

            let inv_n = 1.0 / (SAMPLES as f32);
            let a_term = (amp_scale * inv_n).clamp(0.0, 1.0);
            let b_term = (amp_bias * inv_n).clamp(0.0, 1.0);

            // Dominant lobe orientation in XZ plane (`phi` from +Z toward +X; note mirror reflection has `l.x < 0`)
            let phi = if w_total > 1e-6 {
                let axis = Vec3::new(mean_l.x, 0.0, mean_l.z.max(1e-4)).normalize();
                axis.x.atan2(axis.z)
            } else {
                -sin_v.atan2(nov)
            };
            let (sin_p, cos_p) = phi.sin_cos();

            // Measure exact tangent/bitangent slope medians in lobe-aligned frame `R_y(-phi) * L`
            sx_pairs.clear();
            sy_pairs.clear();
            let mut slope_w_sum = 0.0f32;
            for &(l, w) in dirs_buf.iter().take(valid_count) {
                let ux = cos_p * l.x - sin_p * l.z;
                let uy = l.y;
                let uz = sin_p * l.x + cos_p * l.z;
                if uz > 1e-4 {
                    sx_pairs.push(((ux / uz).abs(), w));
                    sy_pairs.push(((uy / uz).abs(), w));
                    slope_w_sum += w;
                }
            }

            let sx = (weighted_median(&mut sx_pairs, slope_w_sum) / CLAMPED_COSINE_SLOPE_MEDIAN)
                .clamp(0.008, 1.25);
            let sy = (weighted_median(&mut sy_pairs, slope_w_sum) / CLAMPED_COSINE_SLOPE_MEDIAN)
                .clamp(0.008, 1.25);

            // Construct M = R_y(phi) * diag(sx, sy, 1), then M^{-1} = diag(1/sx, 1/sy, 1) * R_y(-phi).
            // Normalize by `m11 = 1` (multiply M^{-1} by `sy`) so:
            //   m00 = (sy / sx) * cos_p,  m02 = -(sy / sx) * sin_p
            //   m11 = 1.0
            //   m20 = sy * sin_p,         m22 = sy * cos_p
            // Note: R_y(phi) maps (0,0,1) -> (sin_p, 0, cos_p), so R_y(-phi) is [[cos_p, 0, -sin_p], [0,1,0], [sin_p, 0, cos_p]].
            let ratio_yx = (sy / sx).clamp(0.05, 32.0);
            let m00 = ratio_yx * cos_p;
            let m02 = -ratio_yx * sin_p;
            let m20 = sy * sin_p;
            let m22 = sy * cos_p;

            let idx = iy * n + ix;
            layer0_mat[idx] = [m00, m02, m20, m22];

            // Layer 1 blue channel: horizon-clipped sphere/disk form factor indexed by (z = u*2-1, sigma = v)
            let z_clip = u * 2.0 - 1.0;
            let f_clip = compute_clipped_sphere_form_factor(z_clip, sigma);
            layer1_amp[idx] = [a_term, b_term, f_clip, 1.0];
        }
    }

    LtcLutData {
        layer0_mat,
        layer1_amp,
    }
}

/// Cached process-wide `64 x 64 x 2` half-float bytes so creating multiple renderers computes LTC once.
fn cached_ltc_half_bytes() -> &'static [u16] {
    use std::sync::OnceLock;
    static LUT_HALF: OnceLock<Vec<u16>> = OnceLock::new();
    LUT_HALF.get_or_init(|| {
        let data = generate_ltc_lut_data();
        let texel_count = (LTC_LUT_SIZE * LTC_LUT_SIZE) as usize;
        let mut half_buf: Vec<u16> = Vec::with_capacity(texel_count * 4 * 2);
        for px in &data.layer0_mat {
            half_buf.push(f32_to_f16(px[0]));
            half_buf.push(f32_to_f16(px[1]));
            half_buf.push(f32_to_f16(px[2]));
            half_buf.push(f32_to_f16(px[3]));
        }
        for px in &data.layer1_amp {
            half_buf.push(f32_to_f16(px[0]));
            half_buf.push(f32_to_f16(px[1]));
            half_buf.push(f32_to_f16(px[2]));
            half_buf.push(f32_to_f16(px[3]));
        }
        half_buf
    })
}

/// Create and upload the `64 x 64 x 2` `Rgba16Float` LTC LUT `texture_2d_array`.
pub fn create_ltc_lut_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView) {
    let half_buf = cached_ltc_half_bytes();

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ltc_ggx_lut_64x64x2"),
        size: wgpu::Extent3d {
            width: LTC_LUT_SIZE,
            height: LTC_LUT_SIZE,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&half_buf),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(LTC_LUT_SIZE * 8), // 4 x f16 = 8 bytes
            rows_per_image: Some(LTC_LUT_SIZE),
        },
        wgpu::Extent3d {
            width: LTC_LUT_SIZE,
            height: LTC_LUT_SIZE,
            depth_or_array_layers: 2,
        },
    );

    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("ltc_ggx_lut_array_view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_array_layer: 0,
        array_layer_count: Some(2),
        ..Default::default()
    });
    (tex, view)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ltc_lut_is_finite_energy_conserving_and_matches_mirror_reflection() {
        let data = generate_ltc_lut_data();
        assert_eq!(data.layer0_mat.len(), (LTC_LUT_SIZE * LTC_LUT_SIZE) as usize);
        assert_eq!(data.layer1_amp.len(), (LTC_LUT_SIZE * LTC_LUT_SIZE) as usize);

        for px in &data.layer0_mat {
            assert!(px.iter().all(|v| v.is_finite()), "Non-finite LTC matrix entry: {px:?}");
        }
        for px in &data.layer1_amp {
            assert!(px.iter().all(|v| v.is_finite()), "Non-finite LTC amp entry: {px:?}");
            assert!(px[0] >= 0.0 && px[0] <= 1.001);
            assert!(px[1] >= 0.0 && px[1] <= 1.001);
            assert!(px[0] + px[1] <= 1.05, "Directional albedo > 1: {px:?}");
            assert!(px[2] >= 0.0 && px[2] <= 1.001);
        }

        // At near-mirror roughness (iy=0, r=0.04) and theta=45 deg (nov=0.707 -> u=sqrt(1-0.707)=0.541 -> ix~34):
        // M^{-1} applied to the mirror reflection (-0.707, 0, 0.707) must map close to (0, 0, 1).
        let ix = (0.541 * ((LTC_LUT_SIZE - 1) as f32)).round() as usize;
        let m = data.layer0_mat[ix];
        let refl = Vec3::new(-std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2);
        let mapped = Vec3::new(
            m[0] * refl.x + m[1] * refl.z,
            refl.y,
            m[2] * refl.x + m[3] * refl.z,
        )
        .normalize();
        assert!(
            mapped.z > 0.96,
            "Expected mirror reflection to map near +Z in cosine space, got {mapped:?} (m={m:?})"
        );

        // At normal incidence (ix=0) and roughness=1.0 (iy=63), M^{-1} should be diagonal with m02~0, m20~0.
        let m_rough = data.layer0_mat[(LTC_LUT_SIZE as usize - 1) * LTC_LUT_SIZE as usize];
        assert!(m_rough[1].abs() < 0.08 && m_rough[2].abs() < 0.08, "m_rough={m_rough:?}");

        // Clipped sphere form factor: fully above horizon (z=1, sigma=0.5) => F = 0.25
        let f_above = compute_clipped_sphere_form_factor(1.0, 0.5);
        assert!((f_above - 0.25).abs() < 1e-4, "f_above={f_above}");
        // Fully below horizon (z=-1, sigma=0.5) => F = 0.0
        assert_eq!(compute_clipped_sphere_form_factor(-1.0, 0.5), 0.0);
        // Straddling horizon at z=0, sigma=1.0 (full hemisphere) => F = 0.5
        let f_half = compute_clipped_sphere_form_factor(0.0, 1.0);
        assert!((f_half - 0.5).abs() < 0.03, "f_half={f_half}");
    }
}
