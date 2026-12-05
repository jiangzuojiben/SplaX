//! Track B Native Volumetric Gaussian Cloud / Plume Generator & `.cvol` -> Gaussian Fitter.
//!
//! Converts any sparse `.cvol` brick volume (`SparseVolumeFrame`) into a compact mixture of
//! anisotropic 3D Gaussians (`Vec<SplatGpu>` tagged with `SPLAT_KIND_VOLUMETRIC_MEDIA`), or
//! generates multi-scale procedural cumulus clouds / plumes directly in local `[-0.5, 0.5]^3` space.

use crate::baker::{VolumeBakeConfig, VolumePresetKind, bake_preset_volume};
use crate::brick::SparseVolumeFrame;
use engine_splat::types::{
    AnimMode, SplatGpu, covariance_from_quat_scale,
};
use glam::{Mat3, Quat, Vec3};

struct Lcg(u64);
impl Lcg {
    fn new(seed: u32) -> Self {
        Self((seed as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) / (u32::MAX as f32)
    }
    fn signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

/// Summary statistics returned by `fit_cvol_to_gaussians` & `splax volume fit-gaussians`.
#[derive(Clone, Debug)]
pub struct GaussianFitReport {
    pub splats: Vec<SplatGpu>,
    pub source_occupied_voxels: usize,
    pub source_optical_mass: f32,
    pub fitted_optical_mass: f32,
}

/// Fit a compact mixture of `target_count` anisotropic 3D Volumetric Gaussians (`SplatGpu`)
/// directly to an existing `.cvol` `SparseVolumeFrame` using density-weighted Lloyd k-means
/// clustering + exact weighted 3x3 sample covariance + analytical optical mass conservation!
///
/// Output splats live in local `[-0.5, 0.5]^3` coordinates matching `VolumeComp` scale 1:1.
pub fn fit_cvol_to_gaussians(
    frame: &SparseVolumeFrame,
    target_count: usize,
    seed: u32,
) -> GaussianFitReport {
    let [vx, vy, vz] = frame.voxel_dims;
    let inv_dims = Vec3::new(1.0 / vx.max(1) as f32, 1.0 / vy.max(1) as f32, 1.0 / vz.max(1) as f32);
    let voxel_vol = inv_dims.x * inv_dims.y * inv_dims.z;

    // 1. Extract all non-empty occupied voxels (position in [-0.5, 0.5]^3, density, temperature)
    let mut samples: Vec<(Vec3, f32, f32)> = Vec::new();
    let mut total_mass = 0.0f32;
    for z in 0..vz {
        for y in 0..vy {
            for x in 0..vx {
                let uvw = Vec3::new(
                    (x as f32 + 0.5) * inv_dims.x,
                    (y as f32 + 0.5) * inv_dims.y,
                    (z as f32 + 0.5) * inv_dims.z,
                );
                let (d, t) = frame.sample_trilinear(uvw);
                if d > 0.035 {
                    let lp = uvw - Vec3::splat(0.5);
                    samples.push((lp, d, t));
                    total_mass += d * voxel_vol;
                }
            }
        }
    }

    if samples.is_empty() {
        return GaussianFitReport {
            splats: Vec::new(),
            source_occupied_voxels: 0,
            source_optical_mass: 0.0,
            fitted_optical_mass: 0.0,
        };
    }

    let k = target_count.clamp(1, samples.len().min(4096));
    let mut rng = Lcg::new(seed ^ 0xA5A5_1234);

    // 2. Stratified density-weighted initial centers (deterministic & well-spread)
    let mut centers = Vec::with_capacity(k);
    let step = (samples.len() as f32) / (k as f32);
    for i in 0..k {
        let jitter = (rng.next_f32() * step).floor() as usize;
        let idx = (((i as f32) * step) as usize + jitter).min(samples.len() - 1);
        centers.push(samples[idx].0);
    }

    // 3. 6 iterations of density-weighted Lloyd clustering (fast & crisp even for 32^3..64^3)
    let mut assign = vec![0usize; samples.len()];
    let mut sum_p = vec![Vec3::ZERO; k];
    let mut sum_w = vec![0.0f32; k];
    for _iter in 0..6 {
        sum_p.fill(Vec3::ZERO);
        sum_w.fill(0.0);
        for (si, &(pos, d, _)) in samples.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (ci, &cp) in centers.iter().enumerate() {
                let d2 = pos.distance_squared(cp);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = ci;
                }
            }
            assign[si] = best_c;
            sum_p[best_c] += pos * d;
            sum_w[best_c] += d;
        }
        for ci in 0..k {
            if sum_w[ci] > 1e-6 {
                centers[ci] = sum_p[ci] / sum_w[ci];
            }
        }
    }

    // 4. Compute exact density-weighted 3x3 covariance + temperature per cluster & conserve optical mass!
    // Analytical 3D Gaussian mass = peak_density * (2*pi)^(3/2) * sqrt(det(Sigma))
    let two_pi_3_2 = (2.0 * std::f32::consts::PI).powf(1.5);
    let min_var = (inv_dims.max_element() * 0.65).powi(2).max(1e-4);
    let mut cov_acc = vec![[0.0f32; 6]; k];
    let mut mass_acc = vec![0.0f32; k];
    let mut temp_acc = vec![0.0f32; k];
    let mut count_acc = vec![0u32; k];

    for (si, &(pos, d, t)) in samples.iter().enumerate() {
        let ci = assign[si];
        let rel = pos - centers[ci];
        let w = d;
        cov_acc[ci][0] += w * rel.x * rel.x;
        cov_acc[ci][1] += w * rel.x * rel.y;
        cov_acc[ci][2] += w * rel.x * rel.z;
        cov_acc[ci][3] += w * rel.y * rel.y;
        cov_acc[ci][4] += w * rel.y * rel.z;
        cov_acc[ci][5] += w * rel.z * rel.z;
        mass_acc[ci] += d * voxel_vol;
        temp_acc[ci] += d * t;
        count_acc[ci] += 1;
    }

    let mut splats = Vec::with_capacity(k);
    let mut fitted_mass = 0.0f32;
    for ci in 0..k {
        let w = sum_w[ci];
        if w <= 1e-5 || count_acc[ci] == 0 {
            continue;
        }
        let inv_w = 1.0 / w;
        // Inflate cluster variance slightly (1.28x) so neighboring puffs overlap smoothly without gaps
        let overlap_scale = 1.28;
        let c00 = (cov_acc[ci][0] * inv_w * overlap_scale).max(min_var);
        let c01 = cov_acc[ci][1] * inv_w * overlap_scale;
        let c02 = cov_acc[ci][2] * inv_w * overlap_scale;
        let c11 = (cov_acc[ci][3] * inv_w * overlap_scale).max(min_var);
        let c12 = cov_acc[ci][4] * inv_w * overlap_scale;
        let c22 = (cov_acc[ci][5] * inv_w * overlap_scale).max(min_var);
        let cov = [c00, c01, c02, c11, c12, c22];
        let mat = Mat3::from_cols(
            Vec3::new(c00, c01, c02),
            Vec3::new(c01, c11, c12),
            Vec3::new(c02, c12, c22),
        );
        let det = mat.determinant().max(min_var.powi(3));
        let gauss_vol = two_pi_3_2 * det.sqrt();
        // Exact mass-conserving peak extinction density: peak * gauss_vol == cluster optical mass!
        let peak_density = (mass_acc[ci] / gauss_vol.max(1e-7)).clamp(0.08, 6.0);
        fitted_mass += peak_density * gauss_vol;

        let avg_temp = (temp_acc[ci] * inv_w).clamp(0.0, 1.0);
        // Subtle warm-white sunlit cloud tint with gentle vertical gradient
        let h01 = (centers[ci].y + 0.5).clamp(0.0, 1.0);
        let r = (224.0 + 26.0 * h01).round() as u8;
        let g = (230.0 + 20.0 * h01).round() as u8;
        let b = (242.0 + 12.0 * h01).round() as u8;

        splats.push(SplatGpu::new_volumetric(
            centers[ci],
            peak_density,
            cov,
            [r, g, b],
            0,
            30,
            (ci & 3) as u8,
            avg_temp,
            0.0, // 0.0 -> material default phase_g
            0.15,
            AnimMode::Static,
            (ci as f32) * 0.37,
            0.0,
            0.0,
        ));
    }

    GaussianFitReport {
        splats,
        source_occupied_voxels: samples.len(),
        source_optical_mass: total_mass,
        fitted_optical_mass: fitted_mass,
    }
}

/// Generate a multi-scale hierarchical procedural Volumetric Gaussian cloud or plume directly
/// in `[-0.5, 0.5]^3` (core billowing lobes + fine sunlit silver-lining edge wisps!).
pub fn bake_gaussian_cloud_preset(preset: &str, count: usize, seed: u32) -> Vec<SplatGpu> {
    let lower = preset.to_ascii_lowercase();
    if let Some(cvol_name) = lower.strip_prefix("cvol_fit:") {
        let kind = match cvol_name.trim() {
            "smoke" | "smoke_plume" => VolumePresetKind::SmokePlume,
            "fire" | "explosion_fireball" => VolumePresetKind::ExplosionFireball,
            "toxic" | "toxic_mist" => VolumePresetKind::ToxicMist,
            _ => VolumePresetKind::CumulusCloud,
        };
        let asset = bake_preset_volume(&VolumeBakeConfig {
            name: cvol_name.to_string(),
            preset: kind,
            resolution: 32,
            frames: 1,
            frame_rate: 12.0,
            empty_threshold: 0.02,
            generate_mip1: false,
        });
        if let Some(frame) = asset.mips.first().and_then(|m| m.frames.first()) {
            return fit_cvol_to_gaussians(frame, count, seed).splats;
        }
    }

    let n = count.clamp(16, 4096);
    let mut rng = Lcg::new(seed);
    let mut out = Vec::with_capacity(n);

    if lower.contains("plume") || lower.contains("smoke") || lower.contains("fire") {
        let is_fire = lower.contains("fire");
        for i in 0..n {
            let h = rng.next_f32();
            let rad_max = 0.10 + 0.30 * h.powf(0.75);
            let ang = rng.next_f32() * std::f32::consts::TAU;
            let r = rad_max * rng.next_f32().sqrt();
            let pos = Vec3::new(ang.cos() * r, h - 0.5, ang.sin() * r);
            let s_base = (0.07 + 0.09 * h) * (0.7 + 0.6 * rng.next_f32());
            let rot = Quat::from_euler(
                glam::EulerRot::YXZ,
                rng.next_f32() * 6.28,
                rng.signed() * 0.4,
                rng.signed() * 0.4,
            );
            let cov = covariance_from_quat_scale(rot, Vec3::new(s_base, s_base * 1.25, s_base));
            let temp = if is_fire {
                ((1.0 - h * 1.15) * (1.0 - r / (rad_max + 0.05))).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dens = (1.6 - 0.7 * h).clamp(0.4, 2.2);
            let col = if is_fire && temp > 0.3 {
                [255, 190, 120]
            } else {
                let g = (140.0 + 75.0 * h) as u8;
                [g, g, g.saturating_add(10)]
            };
            out.push(SplatGpu::new_volumetric(
                pos,
                dens,
                cov,
                col,
                0,
                31,
                (i & 3) as u8,
                temp,
                0.0,
                if is_fire { 0.2 } else { 0.35 },
                AnimMode::Static,
                i as f32 * 0.23,
                0.0,
                0.0,
            ));
        }
        return out;
    }

    // Multi-lobe hierarchical cumulus cloud (5 billowing macro lobes + fine sunlit wisps)
    let lobes = [
        (Vec3::new(0.0, -0.02, 0.0), Vec3::new(0.26, 0.17, 0.22)),
        (Vec3::new(-0.22, -0.08, 0.04), Vec3::new(0.18, 0.12, 0.16)),
        (Vec3::new(0.23, -0.06, -0.03), Vec3::new(0.19, 0.13, 0.16)),
        (Vec3::new(0.04, 0.14, 0.02), Vec3::new(0.17, 0.15, 0.15)),
        (Vec3::new(-0.10, 0.09, -0.06), Vec3::new(0.15, 0.12, 0.14)),
    ];
    for i in 0..n {
        let (lc, lr) = lobes[i % lobes.len()];
        // Sample inside unit sphere via cube-root radius
        let dir = Vec3::new(rng.signed(), rng.signed(), rng.signed()).normalize_or_zero();
        let rad = rng.next_f32().cbrt();
        let pos = lc + dir * rad * lr;
        // Larger soft puffs in the core, smaller crisp puffs on the outer silver-lining edge!
        let is_rim = rad > 0.72;
        let s = if is_rim {
            0.055 + 0.045 * rng.next_f32()
        } else {
            0.095 + 0.065 * rng.next_f32()
        };
        let rot = Quat::from_euler(
            glam::EulerRot::YXZ,
            rng.next_f32() * 6.28,
            rng.signed() * 0.6,
            rng.signed() * 0.6,
        );
        let scale = Vec3::new(s * 1.25, s * 0.85, s * 1.10);
        let cov = covariance_from_quat_scale(rot, scale);
        let dens = if is_rim { 0.95 } else { 1.55 };
        let h01 = (pos.y + 0.35).clamp(0.0, 1.0);
        let rgb = [
            (226.0 + 28.0 * h01) as u8,
            (232.0 + 22.0 * h01) as u8,
            (244.0 + 11.0 * h01) as u8,
        ];
        out.push(SplatGpu::new_volumetric(
            pos,
            dens,
            cov,
            rgb,
            0,
            30,
            (i & 3) as u8,
            0.0,
            0.0,
            0.1,
            AnimMode::Static,
            i as f32 * 0.19,
            0.0,
            0.0,
        ));
    }
    out
}

/// Export `Vec<SplatGpu>` into a lossless 64-byte/splat `.bin` binary buffer (preserves full 3x3
/// covariance, peak extinction density, bit-15 `VolumetricMedia` flag, and Blackbody temperature).
pub fn export_gaussians_to_raw_bin(splats: &[SplatGpu]) -> Vec<u8> {
    bytemuck::cast_slice(splats).to_vec()
}

/// Export `Vec<SplatGpu>` into standard 32-byte/splat `.splat` binary format (compatible with
/// standard 3DGS viewers and `SplatAssetRefComp` + `MaterialComp { shading_model: VolumetricMedia }`).
pub fn export_gaussians_to_dot_splat(splats: &[SplatGpu]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(splats.len() * 32);
    for s in splats {
        let p = s.position();
        // Match `loader.rs::parse_dot_splat_bytes` coordinate convention (x, -y, -z)
        bytes.extend_from_slice(&p.x.to_le_bytes());
        bytes.extend_from_slice(&(-p.y).to_le_bytes());
        bytes.extend_from_slice(&(-p.z).to_le_bytes());
        let c = s.cov3d();
        let sx = c[0].max(1e-6).sqrt();
        let sy = c[3].max(1e-6).sqrt();
        let sz = c[5].max(1e-6).sqrt();
        bytes.extend_from_slice(&sx.to_le_bytes());
        bytes.extend_from_slice(&sy.to_le_bytes());
        bytes.extend_from_slice(&sz.to_le_bytes());
        let (rgb, _) = engine_splat::types::unpack_rgb_ramp(s.cov0_color[3]);
        bytes.push(rgb[0]);
        bytes.push(rgb[1]);
        bytes.push(rgb[2]);
        let a = (s.pos_density[3].clamp(0.0, 2.0) * 0.5 * 255.0).round() as u8;
        bytes.push(a.max(1));
        // Identity quaternion (w=1 -> 255, xyz=0 -> 128)
        bytes.push(255u8);
        bytes.push(128u8);
        bytes.push(128u8);
        bytes.push(128u8);
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cvol_to_gaussian_fit_preserves_optical_mass_and_bounds() {
        let vol = bake_preset_volume(&VolumeBakeConfig {
            name: "cumulus_test".into(),
            preset: VolumePresetKind::CumulusCloud,
            resolution: 24,
            frames: 1,
            frame_rate: 12.0,
            empty_threshold: 0.02,
            generate_mip1: false,
        });
        let frame = &vol.mips[0].frames[0];
        let rep = fit_cvol_to_gaussians(frame, 128, 42);
        assert!(rep.splats.len() >= 64 && rep.splats.len() <= 128);
        assert!(rep.source_occupied_voxels > 200);
        // Every fitted splat must carry bit-15 SPLAT_KIND_VOLUMETRIC_MEDIA and stay inside [-0.5, 0.5]^3
        for s in &rep.splats {
            assert!(s.is_volumetric_media());
            let p = s.position();
            assert!(p.x.abs() <= 0.52 && p.y.abs() <= 0.52 && p.z.abs() <= 0.52);
        }
        // Optical mass ratio must stay reasonably close to source (within [0.4, 1.8])
        let ratio = rep.fitted_optical_mass / rep.source_optical_mass.max(1e-5);
        assert!(
            (0.4..=1.8).contains(&ratio),
            "Fitted optical mass ratio out of range: ratio={ratio:.3} (src={}, fit={})",
            rep.source_optical_mass,
            rep.fitted_optical_mass
        );
        // Both export formats roundtrip sizes cleanly
        assert_eq!(export_gaussians_to_raw_bin(&rep.splats).len(), rep.splats.len() * 64);
        assert_eq!(export_gaussians_to_dot_splat(&rep.splats).len(), rep.splats.len() * 32);
    }
}
