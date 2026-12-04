//! CPU Volume Evaluation, Procedural SDF/FBM Noise, Blackbody Radiation,
//! Dual-Lobe Henyey-Greenstein Phase Function, and Beer-Lambert Ray Transmittance Queries
//! (shared across Luau/GAS AI line-of-sight checks and unit tests).

use crate::format::SparseVolumeFrame;
use glam::{Mat4, Vec3};

/// Procedural volume shape primitives (evaluated in local `[-0.5, 0.5]^3` box).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProceduralShapeId {
    Sphere = 0,
    Box = 1,
    Cylinder = 2,
    Plume = 3,
}

#[derive(Clone, Debug)]
pub struct VolumeEvalParams {
    pub world_to_local: Mat4,
    pub shape: ProceduralShapeId,
    pub density_scale: f32,
    pub fbm_octaves: u32,
    pub fbm_scale: f32,
    pub scroll_vel: Vec3,
    pub edge_softness: f32,
    pub time: f32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct VolumeRayHit {
    pub transmittance: f32,
    pub optical_depth: f32,
    pub hit: bool,
}

/// Ray vs local AABB intersection returning `(t_enter, t_exit)` clamped to `[0, max_t]`.
#[inline]
pub fn raycast_aabb(ro: Vec3, rd: Vec3, bmin: Vec3, bmax: Vec3, max_t: f32) -> Option<(f32, f32)> {
    let inv_rd = Vec3::new(
        if rd.x.abs() > 1e-8 { 1.0 / rd.x } else { 1e8_f32.copysign(rd.x) },
        if rd.y.abs() > 1e-8 { 1.0 / rd.y } else { 1e8_f32.copysign(rd.y) },
        if rd.z.abs() > 1e-8 { 1.0 / rd.z } else { 1e8_f32.copysign(rd.z) },
    );
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let t_small = t0.min(t1);
    let t_big = t0.max(t1);
    let t_enter = t_small.x.max(t_small.y).max(t_small.z).max(0.0);
    let t_exit = t_big.x.min(t_big.y).min(t_big.z).min(max_t);
    if t_exit > t_enter {
        Some((t_enter, t_exit))
    } else {
        None
    }
}

/// Deterministic 3D hash value noise in `[0, 1]`.
#[inline]
fn hash31(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut n = (ix.wrapping_mul(374761393))
        .wrapping_add(iy.wrapping_mul(668265263))
        .wrapping_add(iz.wrapping_mul(2147483647)) as u32;
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    n ^= n >> 16;
    (n & 0x00FF_FFFF) as f32 / 16777215.0
}

pub fn value_noise3(p: Vec3) -> f32 {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let iz = p.z.floor() as i32;
    let fx = p.x - ix as f32;
    let fy = p.y - iy as f32;
    let fz = p.z - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let c000 = hash31(ix, iy, iz);
    let c100 = hash31(ix + 1, iy, iz);
    let c010 = hash31(ix, iy + 1, iz);
    let c110 = hash31(ix + 1, iy + 1, iz);
    let c001 = hash31(ix, iy, iz + 1);
    let c101 = hash31(ix + 1, iy, iz + 1);
    let c011 = hash31(ix, iy + 1, iz + 1);
    let c111 = hash31(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

/// Multi-octave 3D Fractional Brownian Motion in `[0, 1]`.
pub fn fbm3_animated(mut p: Vec3, octaves: u32) -> f32 {
    let oct = octaves.clamp(1, 5);
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for _ in 0..oct {
        sum += value_noise3(p) * amp;
        norm += amp;
        p = p * 2.03 + Vec3::new(13.7, 7.3, 19.1);
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Evaluate analytical procedural volume density in local `[-0.5, 0.5]^3` space.
pub fn sample_procedural_density(
    local_p: Vec3,
    shape: ProceduralShapeId,
    fbm_octaves: u32,
    fbm_scale: f32,
    scroll_vel: Vec3,
    edge_softness: f32,
    time: f32,
) -> f32 {
    if local_p.x.abs() > 0.5 || local_p.y.abs() > 0.5 || local_p.z.abs() > 0.5 {
        return 0.0;
    }
    let soft = edge_softness.clamp(0.02, 0.5);
    let base = match shape {
        ProceduralShapeId::Sphere => {
            let d = local_p.length();
            ((0.5 - d) / soft).clamp(0.0, 1.0)
        }
        ProceduralShapeId::Box => {
            let q = Vec3::splat(0.5) - local_p.abs();
            let m = q.x.min(q.y).min(q.z);
            (m / soft).clamp(0.0, 1.0)
        }
        ProceduralShapeId::Cylinder => {
            let r = Vec3::new(local_p.x, 0.0, local_p.z).length();
            let rad_m = ((0.5 - r) / soft).clamp(0.0, 1.0);
            let h_m = ((0.5 - local_p.y.abs()) / soft).clamp(0.0, 1.0);
            rad_m * h_m
        }
        ProceduralShapeId::Plume => {
            let h = (local_p.y + 0.5).clamp(0.0, 1.0);
            let col_r = 0.16 + 0.32 * h.powf(0.75);
            let r = Vec3::new(local_p.x, 0.0, local_p.z).length();
            let rad_m = ((col_r - r) / (soft * 0.8 + 0.05)).clamp(0.0, 1.0);
            let v_m = (h / 0.15).clamp(0.0, 1.0) * ((1.0 - h) / 0.25).clamp(0.0, 1.0);
            rad_m * v_m
        }
    };
    if base <= 0.0 {
        return 0.0;
    }
    if fbm_octaves == 0 || fbm_scale <= 1e-4 {
        return base;
    }
    let n = fbm3_animated(local_p * fbm_scale + scroll_vel * time, fbm_octaves);
    (base * (0.45 + 1.05 * n) - 0.12 * (1.0 - base)).clamp(0.0, 1.0)
}

/// Evaluate analytical fire/core temperature `[0, 1]` for procedural volumes.
pub fn sample_procedural_temp(local_p: Vec3, fbm_scale: f32, scroll_vel: Vec3, time: f32) -> f32 {
    let h = (local_p.y + 0.5).clamp(0.0, 1.0);
    let r = Vec3::new(local_p.x, (local_p.y + 0.15) * 0.75, local_p.z).length();
    let n = fbm3_animated(local_p * (fbm_scale.max(2.0) * 1.3) + scroll_vel * time, 3);
    let core = (1.0 - (r + (0.5 - n) * 0.18) / 0.34).clamp(0.0, 1.0);
    (core * (1.0 - h * 0.55)).clamp(0.0, 1.0)
}

/// Dual-Lobe Henyey-Greenstein phase function (isotropic integral over 4*pi = 1.0).
#[inline]
pub fn eval_dual_lobe_hg(cos_theta: f32, g_fwd: f32, g_back: f32, blend: f32) -> f32 {
    let hg = |g: f32| -> f32 {
        let g = g.clamp(-0.95, 0.95);
        let g2 = g * g;
        let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-4);
        (1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())
    };
    let b = blend.clamp(0.0, 1.0);
    hg(g_fwd) * b + hg(g_back) * (1.0 - b)
}

/// Physical Planck blackbody radiation approximation (Kelvin -> linear HDR RGB chromaticity * radiant intensity).
pub fn eval_blackbody_rgb(temp_k: f32) -> Vec3 {
    if temp_k <= 700.0 {
        return Vec3::ZERO;
    }
    let t = (temp_k / 100.0).clamp(8.0, 150.0);
    // Tanner / CIE blackbody chromaticity fit
    let r = if t <= 66.0 {
        1.0
    } else {
        (1.2929362 * (t - 60.0).powf(-0.13320476)).clamp(0.0, 1.0)
    };
    let g = if t <= 66.0 {
        (0.3900816 * t.ln() - 0.6318414).clamp(0.0, 1.0)
    } else {
        (1.1298909 * (t - 60.0).powf(-0.07551485)).clamp(0.0, 1.0)
    };
    let b = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        (0.5432068 * (t - 10.0).ln() - 1.1962541).clamp(0.0, 1.0)
    };
    // Convert perceptual chromaticity to linear + Stefan-Boltzmann normalized luminosity curve
    let lin = Vec3::new(r.powf(2.2), g.powf(2.2), b.powf(2.2));
    let intensity = ((temp_k - 700.0) / 1800.0).clamp(0.0, 8.0).powf(2.2);
    lin * intensity
}

/// Integrate Beer-Lambert optical depth along a world-space ray segment `[from, to]` against one volume.
pub fn raycast_single_volume(
    from: Vec3,
    to: Vec3,
    params: &VolumeEvalParams,
    sparse_frame: Option<&SparseVolumeFrame>,
    steps: u32,
) -> VolumeRayHit {
    let delta = to - from;
    let world_len = delta.length();
    if world_len < 1e-5 || params.density_scale <= 1e-5 {
        return VolumeRayHit {
            transmittance: 1.0,
            optical_depth: 0.0,
            hit: false,
        };
    }
    let local_from = params.world_to_local.transform_point3(from);
    let local_to = params.world_to_local.transform_point3(to);
    let local_delta = local_to - local_from;
    let local_len = local_delta.length();
    if local_len < 1e-5 {
        return VolumeRayHit {
            transmittance: 1.0,
            optical_depth: 0.0,
            hit: false,
        };
    }
    let rd = local_delta / local_len;
    let Some((t_enter, t_exit)) =
        raycast_aabb(local_from, rd, Vec3::splat(-0.5), Vec3::splat(0.5), local_len)
    else {
        return VolumeRayHit {
            transmittance: 1.0,
            optical_depth: 0.0,
            hit: false,
        };
    };

    let (t_enter, t_exit) = if let Some(sp) = sparse_frame {
        match sp.dda_tighten_ray(local_from, rd, t_enter, t_exit) {
            Some(pair) => pair,
            None => {
                return VolumeRayHit {
                    transmittance: 1.0,
                    optical_depth: 0.0,
                    hit: false,
                };
            }
        }
    } else {
        (t_enter, t_exit)
    };

    let n_steps = steps.clamp(8, 128);
    let dt_local = (t_exit - t_enter) / n_steps as f32;
    let dt_world = dt_local * (world_len / local_len);
    let mut tau = 0.0f32;

    for i in 0..n_steps {
        let t = t_enter + (i as f32 + 0.5) * dt_local;
        let lp = local_from + rd * t;
        let d = if let Some(sp) = sparse_frame {
            sp.sample_trilinear(lp + Vec3::splat(0.5)).0
        } else {
            sample_procedural_density(
                lp,
                params.shape,
                params.fbm_octaves,
                params.fbm_scale,
                params.scroll_vel,
                params.edge_softness,
                params.time,
            )
        };
        tau += d * params.density_scale * dt_world;
        if tau > 12.0 {
            break;
        }
    }

    VolumeRayHit {
        transmittance: (-tau).exp(),
        optical_depth: tau,
        hit: tau > 1e-4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baker::{VolumeBakeConfig, VolumePresetKind, bake_preset_volume};
    use crate::brick::{DenseVolumeGrid, compile_dense_to_sparse_frame};
    use crate::format::VolumeAsset;

    #[test]
    fn cvol_binary_roundtrip_and_4bit_trilinear_accuracy() {
        let mut grid = DenseVolumeGrid::new([16, 16, 16], true);
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    let p = Vec3::new(
                        (x as f32 + 0.5) / 16.0 - 0.5,
                        (y as f32 + 0.5) / 16.0 - 0.5,
                        (z as f32 + 0.5) / 16.0 - 0.5,
                    );
                    let d = (1.0 - p.length() / 0.42).clamp(0.0, 1.0);
                    let t = (1.0 - p.length() / 0.25).clamp(0.0, 1.0);
                    let i = grid.idx(x, y, z);
                    grid.density[i] = d;
                    grid.temperature.as_mut().unwrap()[i] = t;
                }
            }
        }
        let sp = compile_dense_to_sparse_frame(&grid, 0.01);
        assert!(sp.brick_count > 0 && sp.brick_count <= 64);

        // Verify 5x5x5 in-brick trilinear interpolation matches dense reference within 4-bit quantization bound
        let mut max_err = 0.0f32;
        for iz in 2..14 {
            for iy in 2..14 {
                for ix in 2..14 {
                    let uvw = Vec3::new(
                        (ix as f32 + 0.37) / 16.0,
                        (iy as f32 + 0.61) / 16.0,
                        (iz as f32 + 0.23) / 16.0,
                    );
                    let (ref_d, _) = grid.sample_trilinear(uvw);
                    let (sp_d, _) = sp.sample_trilinear(uvw);
                    max_err = max_err.max((ref_d - sp_d).abs());
                }
            }
        }
        assert!(
            max_err < 0.07,
            "4-bit in-brick trilinear error {max_err} must stay within 1/15 (~0.067)"
        );

        // Verify binary serialization roundtrip & Mip 1 VRAM reduction >= 75%
        let asset = bake_preset_volume(&VolumeBakeConfig {
            name: "TestFire".into(),
            preset: VolumePresetKind::ExplosionFireball,
            resolution: 32,
            frames: 4,
            frame_rate: 12.0,
            empty_threshold: 0.02,
            generate_mip1: true,
        });
        assert_eq!(asset.mips.len(), 2);
        let m0 = asset.mips[0].total_memory_bytes();
        let m1 = asset.mips[1].total_memory_bytes();
        assert!(
            m1 * 4 <= m0,
            "Mip 1 ({m1}B) should achieve >=75% VRAM reduction vs Mip 0 ({m0}B)"
        );

        let bytes = asset.to_bytes();
        let rt = VolumeAsset::from_bytes(&bytes).expect("CVOL roundtrip must succeed");
        assert_eq!(rt.name, "TestFire");
        assert_eq!(rt.frame_count(), 4);
        assert_eq!(rt.mips[0].frames[0].brick_count, asset.mips[0].frames[0].brick_count);
    }

    #[test]
    fn bitmask_dda_tightens_ray_and_beer_lambert_matches_analytic() {
        let asset = bake_preset_volume(&VolumeBakeConfig {
            name: "SmokeTest".into(),
            preset: VolumePresetKind::SmokePlume,
            resolution: 24,
            frames: 1,
            frame_rate: 12.0,
            empty_threshold: 0.02,
            generate_mip1: false,
        });
        let frame = &asset.mips[0].frames[0];
        let hit_center = frame.dda_tighten_ray(Vec3::new(0.0, 0.0, -1.0), Vec3::Z, 0.5, 1.5);
        assert!(hit_center.is_some(), "Center ray must hit smoke plume bricks");

        // Uniform box Beer-Lambert analytical verification: density = 1.0 over length 2.0 -> T = exp(-2 * sigma)
        let params = VolumeEvalParams {
            world_to_local: Mat4::from_scale(Vec3::splat(2.0)).inverse(),
            shape: ProceduralShapeId::Box,
            density_scale: 1.5,
            fbm_octaves: 0,
            fbm_scale: 0.0,
            scroll_vel: Vec3::ZERO,
            edge_softness: 0.02,
            time: 0.0,
        };
        let ray = raycast_single_volume(
            Vec3::new(0.0, 0.0, -2.0),
            Vec3::new(0.0, 0.0, 2.0),
            &params,
            None,
            64,
        );
        let expected_t = (-3.0f32).exp(); // length 2.0 * density 1.5 = 3.0 (minus tiny 0.02 edge ramp)
        assert!(
            (ray.transmittance - expected_t).abs() < 0.03,
            "Expected Beer-Lambert T~{expected_t:.4}, got {:.4}",
            ray.transmittance
        );
    }

    #[test]
    fn dual_lobe_phase_and_blackbody_are_physically_bounded() {
        // Numerical integral of dual-lobe HG over cos_theta in [-1, 1] multiplied by 2*pi must equal 1.0
        let n = 512;
        let mut integral = 0.0f32;
        for i in 0..n {
            let cos_t = -1.0 + (i as f32 + 0.5) * (2.0 / n as f32);
            integral += eval_dual_lobe_hg(cos_t, 0.65, -0.25, 0.7) * (2.0 / n as f32) * std::f32::consts::TAU;
        }
        assert!(
            (integral - 1.0).abs() < 0.02,
            "Phase function spherical integral must equal 1.0, got {integral}"
        );

        let cold = eval_blackbody_rgb(600.0);
        let ember = eval_blackbody_rgb(1400.0);
        let bright_flame = eval_blackbody_rgb(3600.0);
        assert_eq!(cold, Vec3::ZERO);
        assert!(ember.x > ember.z && ember.x > 0.0);
        assert!(bright_flame.length() > ember.length() * 4.0);
    }
}
