//! Deterministic CPU Water Surface Query (`WaterQueryWorld` + `FftHeightReadback`).
//!
//! Shared across Gameplay KCC (wading/swimming), Archimedes Buoyancy, Chemistry, Audio RTPC,
//! Luau `ctx.water.*`, and MCP tools. Supports async 32x32 Cascade-0 FFT height readback
//! seamlessly blended with analytic swell fallback when headless or before first GPU readback.

use crate::components::{OceanSpectrumConfig, WaterBodyComp, WaterKind};
use glam::{Mat4, Vec2, Vec3};

/// Result of sampling the water system at a world 3D point `(wx, wy, wz)`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct WaterSurfaceSample {
    /// True if `(wx, wz)` falls inside an active water body's XZ domain.
    pub hit: bool,
    /// Owning water entity ID (`0` if no hit).
    pub water_entity_id: u64,
    /// Kind of water body hit.
    pub kind: WaterKind,
    /// Exact displaced water surface world Y at `(wx, wz, time)`.
    pub surface_y: f32,
    /// Surface normal (unit Y-up).
    pub normal: Vec3,
    /// Surface horizontal flow velocity `(vx, vz)` in m/s.
    pub flow_xz: Vec2,
    /// Submersion depth `(surface_y - wy).max(0.0)`.
    pub submersion_depth: f32,
    /// True if `wy < surface_y`.
    pub is_underwater: bool,
    /// Crest/whitecap foam hint `[0, 1]`.
    pub foam: f32,
}

/// CPU mirror of the 32x32 downsampled Cascade-0 FFT displacement texture read back asynchronously
/// from `GpuOceanFft` (1-frame latency, zero GPU stall).
#[derive(Clone, Debug)]
pub struct FftHeightReadback {
    pub res: u32,
    pub patch_length: f32,
    /// Row-major `res * res`: `[disp_x, disp_y, disp_z, folding]`.
    pub disp_fold: Vec<[f32; 4]>,
}

impl FftHeightReadback {
    pub fn new(res: u32, patch_length: f32, disp_fold: Vec<[f32; 4]>) -> Self {
        Self {
            res: res.max(2),
            patch_length: patch_length.max(1.0),
            disp_fold,
        }
    }

    /// Toroidal bilinear sample of `(height, normal, folding)` at world `(wx, wz)`.
    pub fn sample_world(&self, wx: f32, wz: f32) -> (f32, Vec3, f32) {
        let n = self.res as usize;
        if self.disp_fold.len() < n * n {
            return (0.0, Vec3::Y, 0.0);
        }
        let inv_l = 1.0 / self.patch_length;
        let u = (wx * inv_l).rem_euclid(1.0);
        let v = (wz * inv_l).rem_euclid(1.0);
        let (h, fold) = self.sample_uv(u, v);
        let du = 1.0 / (self.res as f32);
        let cell_m = self.patch_length / (self.res as f32);
        let hx0 = self.sample_uv((u - du).rem_euclid(1.0), v).0;
        let hx1 = self.sample_uv((u + du).rem_euclid(1.0), v).0;
        let hz0 = self.sample_uv(u, (v - du).rem_euclid(1.0)).0;
        let hz1 = self.sample_uv(u, (v + du).rem_euclid(1.0)).0;
        let norm = Vec3::new(hx0 - hx1, 2.0 * cell_m, hz0 - hz1).normalize_or_zero();
        let norm = if norm.is_finite() && norm.length_squared() > 0.25 {
            norm
        } else {
            Vec3::Y
        };
        (h, norm, fold)
    }

    fn sample_uv(&self, u: f32, v: f32) -> (f32, f32) {
        let r = self.res;
        let fx = u * r as f32;
        let fz = v * r as f32;
        let ix0 = (fx.floor() as u32) % r;
        let iz0 = (fz.floor() as u32) % r;
        let ix1 = (ix0 + 1) % r;
        let iz1 = (iz0 + 1) % r;
        let tx = fx - fx.floor();
        let tz = fz - fz.floor();

        let s00 = self.disp_fold[(iz0 * r + ix0) as usize];
        let s10 = self.disp_fold[(iz0 * r + ix1) as usize];
        let s01 = self.disp_fold[(iz1 * r + ix0) as usize];
        let s11 = self.disp_fold[(iz1 * r + ix1) as usize];

        let h0 = s00[1] + (s10[1] - s00[1]) * tx;
        let h1 = s01[1] + (s11[1] - s01[1]) * tx;
        let h = h0 + (h1 - h0) * tz;

        let f0 = s00[3] + (s10[3] - s00[3]) * tx;
        let f1 = s01[3] + (s11[3] - s01[3]) * tx;
        let fold = (f0 + (f1 - f0) * tz).clamp(0.0, 1.0);
        (h, fold)
    }
}

/// Deterministic lightweight analytic swell fallback (used headless or before GPU FFT readback arrives).
pub fn eval_analytic_swell(wx: f32, wz: f32, time: f32, spec: &OceanSpectrumConfig) -> (f32, Vec3, f32) {
    let s = spec.sanitized();
    let ang = s.wind_angle_deg.to_radians();
    let d0 = Vec2::new(ang.cos(), ang.sin());
    let d1 = Vec2::new((ang + 0.42).cos(), (ang + 0.42).sin());
    let d2 = Vec2::new((ang - 0.55).cos(), (ang - 0.55).sin());
    let wind_amp = (s.wind_speed / 12.0).clamp(0.1, 2.5) * s.wave_scale;

    let waves = [
        (d0, 0.24 * wind_amp, 0.14, 1.45),
        (d1, 0.13 * wind_amp, 0.27, 2.10),
        (d2, 0.06 * wind_amp, 0.52, 2.85),
    ];

    let mut h = 0.0f32;
    let mut dh_dx = 0.0f32;
    let mut dh_dz = 0.0f32;
    let mut crest = 0.0f32;
    for (dir, amp, k, omega) in waves {
        let ph = (dir.x * wx + dir.y * wz) * k - time * omega;
        let s_ph = ph.sin();
        let c_ph = ph.cos();
        h += amp * s_ph;
        dh_dx += amp * k * dir.x * c_ph;
        dh_dz += amp * k * dir.y * c_ph;
        crest += (s_ph * 0.5 + 0.5) * amp;
    }
    let normal = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero();
    (h, normal, (crest / (0.43 * wind_amp).max(0.05)).clamp(0.0, 1.0))
}

/// Pre-extracted query record for one active water body entity.
#[derive(Clone, Debug)]
pub struct WaterQueryEntry {
    pub entity_id: u64,
    pub kind: WaterKind,
    pub model: Mat4,
    pub inv_model: Mat4,
    pub base_y: f32,
    pub size_xz: [f32; 2],
    pub circular: bool,
    pub flow_speed: f32,
    pub river_width: f32,
    pub spectrum: OceanSpectrumConfig,
    /// Pre-sampled river centerline segments `(world_pos, unit_tangent_xz, half_width)` for fast river queries.
    pub river_samples: Vec<(Vec3, Vec2, f32)>,
}

impl WaterQueryEntry {
    pub fn from_comp(entity_id: u64, comp: &WaterBodyComp, global: Mat4) -> Self {
        let (m, inv) = if global.is_finite() && global.determinant().abs() > 1e-6 {
            (global, global.inverse())
        } else {
            (Mat4::IDENTITY, Mat4::IDENTITY)
        };
        let base_y = m.w_axis.y;
        let mut river_samples = Vec::new();
        if comp.kind == WaterKind::River {
            if let Some(ref sp) = comp.spline3d {
                let lut = sp.build_lut();
                for s in lut.resample_uniform(1.0) {
                    let wp = m.transform_point3(Vec3::from(s.pos));
                    let wt = m.transform_vector3(Vec3::from(s.tangent));
                    let t_xz = Vec2::new(wt.x, wt.z).normalize_or_zero();
                    let hw = if s.width.is_finite() && s.width > 0.1 {
                        s.width * 0.5
                    } else {
                        comp.river_width * 0.5
                    };
                    river_samples.push((wp, t_xz, hw));
                }
            }
        }
        Self {
            entity_id,
            kind: comp.kind,
            model: m,
            inv_model: inv,
            base_y,
            size_xz: comp.size_xz,
            circular: comp.circular,
            flow_speed: comp.flow_speed,
            river_width: comp.river_width,
            spectrum: comp.ocean_spectrum.sanitized(),
            river_samples,
        }
    }
}

/// Multi-body world water query container.
#[derive(Clone, Debug, Default)]
pub struct WaterQueryWorld {
    entries: Vec<WaterQueryEntry>,
    fft_readback: Option<FftHeightReadback>,
}

impl WaterQueryWorld {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, entry: WaterQueryEntry) {
        self.entries.push(entry);
    }

    pub fn set_fft_readback(&mut self, readback: Option<FftHeightReadback>) {
        self.fft_readback = readback;
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Sample the highest water surface covering world `(wx, wy, wz)` at `time`.
    pub fn sample_point(&self, pos: Vec3, time: f32) -> WaterSurfaceSample {
        let mut best = WaterSurfaceSample::default();
        for e in &self.entries {
            let candidate = self.sample_entry(e, pos, time);
            if candidate.hit && (!best.hit || candidate.surface_y > best.surface_y) {
                best = candidate;
            }
        }
        best
    }

    fn sample_entry(&self, e: &WaterQueryEntry, pos: Vec3, time: f32) -> WaterSurfaceSample {
        match e.kind {
            WaterKind::Ocean => {
                let (dh, normal, foam) = if let Some(ref rb) = self.fft_readback {
                    rb.sample_world(pos.x, pos.z)
                } else {
                    eval_analytic_swell(pos.x, pos.z, time, &e.spectrum)
                };
                let sy = e.base_y + dh;
                let depth = (sy - pos.y).max(0.0);
                let ang = e.spectrum.wind_angle_deg.to_radians();
                let drift = Vec2::new(ang.cos(), ang.sin()) * (e.spectrum.wind_speed * 0.04);
                WaterSurfaceSample {
                    hit: true,
                    water_entity_id: e.entity_id,
                    kind: e.kind,
                    surface_y: sy,
                    normal,
                    flow_xz: drift,
                    submersion_depth: depth,
                    is_underwater: pos.y < sy,
                    foam,
                }
            }
            WaterKind::Lake | WaterKind::Pond => {
                let loc = e.inv_model.transform_point3(pos);
                let hx = e.size_xz[0].max(0.5) * 0.5;
                let hz = e.size_xz[1].max(0.5) * 0.5;
                let inside = if e.circular {
                    let nx = loc.x / hx;
                    let nz = loc.z / hz;
                    nx * nx + nz * nz <= 1.0
                } else {
                    loc.x.abs() <= hx && loc.z.abs() <= hz
                };
                if !inside {
                    return WaterSurfaceSample::default();
                }
                let mut calm = e.spectrum.clone();
                calm.wave_scale *= 0.25;
                let (dh, normal, foam) = eval_analytic_swell(pos.x, pos.z, time, &calm);
                let sy = e.base_y + dh;
                let depth = (sy - pos.y).max(0.0);
                WaterSurfaceSample {
                    hit: true,
                    water_entity_id: e.entity_id,
                    kind: e.kind,
                    surface_y: sy,
                    normal,
                    flow_xz: Vec2::ZERO,
                    submersion_depth: depth,
                    is_underwater: pos.y < sy,
                    foam,
                }
            }
            WaterKind::River => {
                if e.river_samples.len() < 2 {
                    return WaterSurfaceSample::default();
                }
                let p_xz = Vec2::new(pos.x, pos.z);
                let mut best_d2 = f32::INFINITY;
                let mut best_y = e.base_y;
                let mut best_tan = Vec2::X;
                let mut best_hw = e.river_width * 0.5;
                for i in 0..(e.river_samples.len() - 1) {
                    let a = e.river_samples[i];
                    let b = e.river_samples[i + 1];
                    let a_xz = Vec2::new(a.0.x, a.0.z);
                    let b_xz = Vec2::new(b.0.x, b.0.z);
                    let ab = b_xz - a_xz;
                    let l2 = ab.length_squared();
                    let t = if l2 > 1e-6 {
                        ((p_xz - a_xz).dot(ab) / l2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let proj = a_xz + ab * t;
                    let d2 = p_xz.distance_squared(proj);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_y = a.0.y + (b.0.y - a.0.y) * t;
                        best_tan = a.1.lerp(b.1, t).normalize_or_zero();
                        best_hw = a.2 + (b.2 - a.2) * t;
                    }
                }
                if best_d2 > best_hw * best_hw {
                    return WaterSurfaceSample::default();
                }
                let depth = (best_y - pos.y).max(0.0);
                WaterSurfaceSample {
                    hit: true,
                    water_entity_id: e.entity_id,
                    kind: e.kind,
                    surface_y: best_y,
                    normal: Vec3::Y,
                    flow_xz: best_tan * e.flow_speed,
                    submersion_depth: depth,
                    is_underwater: pos.y < best_y,
                    foam: 0.15,
                }
            }
            WaterKind::Waterfall => WaterSurfaceSample::default(),
        }
    }
}
