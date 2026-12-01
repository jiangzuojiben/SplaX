use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Logical slice handle inside a contiguous GPU splat storage pool.
/// ECS entities hold this lightweight handle instead of storing individual splats in CPU ECS.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct SplatSliceHandle {
    pub offset: u32,
    pub count: u32,
    pub generation: u64,
}

/// Footprint silhouette shape mapped through each splat's 2D projected covariance.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema, Default)]
pub enum FootprintShape {
    #[default]
    SoftGaussian = 0,
    HardDisc = 1,
    Square = 2,
    Diamond = 3,
    Chip = 4,
    Cross = 5,
    Star = 6,
    Wedge = 7,
}

impl FootprintShape {
    pub const ALL: [FootprintShape; 8] = [
        FootprintShape::SoftGaussian,
        FootprintShape::HardDisc,
        FootprintShape::Square,
        FootprintShape::Diamond,
        FootprintShape::Chip,
        FootprintShape::Cross,
        FootprintShape::Star,
        FootprintShape::Wedge,
    ];

    pub fn label(self) -> &'static str {
        match self {
            FootprintShape::SoftGaussian => "Soft Gaussian",
            FootprintShape::HardDisc => "Hard Disc",
            FootprintShape::Square => "Square Brick",
            FootprintShape::Diamond => "Diamond",
            FootprintShape::Chip => "Chipped Stone",
            FootprintShape::Cross => "Cross",
            FootprintShape::Star => "Star",
            FootprintShape::Wedge => "Wedge",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v & 7 {
            0 => FootprintShape::SoftGaussian,
            1 => FootprintShape::HardDisc,
            2 => FootprintShape::Square,
            3 => FootprintShape::Diamond,
            4 => FootprintShape::Chip,
            5 => FootprintShape::Cross,
            6 => FootprintShape::Star,
            _ => FootprintShape::Wedge,
        }
    }
}

/// GPU-evaluated procedural animation behavior stored per splat (Edit/ambient preview).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema, Default)]
pub enum AnimMode {
    #[default]
    Static = 0,
    WindSway = 1,
    BobFloat = 2,
    WaterFall = 3,
    OrbitSwirl = 4,
    PulseBreath = 5,
}

/// Unified 64-byte (16 x f32) GPU splat structure aligned to WGSL vec4<f32> boundaries,
/// matching the shapeshift-labs-ink-studio 16-float world buffer stride.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SplatGpu {
    /// [x, y, z, density]
    pub pos_density: [f32; 4],
    /// [c00, c01, c02, packed_rgba_ramp_bits]
    pub cov0_color: [f32; 4],
    /// [c11, c12, c22, packed_kind_footprint_seed_bits]
    pub cov1_kind: [f32; 4],
    /// [phase, speed, range, packed_normal_anim_bits]
    pub anim_extra: [f32; 4],
}

impl SplatGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pos: Vec3,
        density: f32,
        cov: [f32; 6],
        rgb: [u8; 3],
        ramp_id: u8,
        kind_id: u16,
        footprint: FootprintShape,
        seed: u8,
        normal: Vec3,
        anim_mode: AnimMode,
        phase: f32,
        speed: f32,
        range: f32,
    ) -> Self {
        Self {
            pos_density: [pos.x, pos.y, pos.z, density],
            cov0_color: [cov[0], cov[1], cov[2], pack_rgb_ramp(rgb, ramp_id)],
            cov1_kind: [
                cov[3],
                cov[4],
                cov[5],
                pack_kind_footprint(kind_id, footprint, seed),
            ],
            anim_extra: [phase, speed, range, pack_normal_anim(normal, anim_mode)],
        }
    }

    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_density[0], self.pos_density[1], self.pos_density[2])
    }

    pub fn cov3d(&self) -> [f32; 6] {
        [
            self.cov0_color[0],
            self.cov0_color[1],
            self.cov0_color[2],
            self.cov1_kind[0],
            self.cov1_kind[1],
            self.cov1_kind[2],
        ]
    }
}

/// Projected 2D screen-space splat written by project_splats.wgsl and consumed by splat_raster.wgsl.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ProjectedSplat {
    pub center_depth_radius: [f32; 4],
    pub conic_opacity: [f32; 4],
    pub color_ramp: [f32; 4],
    pub normal_meta: [f32; 4],
    pub inv_axes: [f32; 4],
}

#[inline]
pub fn pack_rgb_ramp(rgb: [u8; 3], ramp_id: u8) -> f32 {
    let bits = (rgb[0] as u32)
        | ((rgb[1] as u32) << 8)
        | ((rgb[2] as u32) << 16)
        | ((ramp_id as u32) << 24);
    f32::from_bits(bits)
}

#[inline]
pub fn unpack_rgb_ramp(v: f32) -> ([u8; 3], u8) {
    let bits = v.to_bits();
    (
        [
            (bits & 0xFF) as u8,
            ((bits >> 8) & 0xFF) as u8,
            ((bits >> 16) & 0xFF) as u8,
        ],
        ((bits >> 24) & 0xFF) as u8,
    )
}

#[inline]
pub fn pack_kind_footprint(kind_id: u16, footprint: FootprintShape, seed: u8) -> f32 {
    let bits = (kind_id as u32) | ((footprint as u32) << 16) | ((seed as u32) << 24);
    f32::from_bits(bits)
}

#[inline]
pub fn unpack_kind_footprint(v: f32) -> (u16, FootprintShape, u8) {
    let bits = v.to_bits();
    (
        (bits & 0xFFFF) as u16,
        FootprintShape::from_u8(((bits >> 16) & 0xFF) as u8),
        ((bits >> 24) & 0xFF) as u8,
    )
}

#[inline]
pub fn pack_normal_anim(normal: Vec3, anim_mode: AnimMode) -> f32 {
    let n = normal.normalize_or_zero();
    let nx = (n.x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let ny = (n.y.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let nz = (n.z.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let bits = nx | (ny << 8) | (nz << 16) | ((anim_mode as u32) << 24);
    f32::from_bits(bits)
}

#[inline]
pub fn unpack_normal_anim(v: f32) -> (Vec3, u8) {
    let bits = v.to_bits();
    let nx = ((bits & 0xFF) as u8 as i8) as f32 / 127.0;
    let ny = (((bits >> 8) & 0xFF) as u8 as i8) as f32 / 127.0;
    let nz = (((bits >> 16) & 0xFF) as u8 as i8) as f32 / 127.0;
    let mode = ((bits >> 24) & 0xFF) as u8;
    let n = Vec3::new(nx, ny, nz).normalize_or_zero();
    (if n.length_squared() > 1e-4 { n } else { Vec3::Y }, mode)
}

pub fn covariance_from_basis(
    t1: Vec3,
    t2: Vec3,
    n: Vec3,
    sigma_t1: f32,
    sigma_t2: f32,
    sigma_n: f32,
) -> [f32; 6] {
    let r = Mat3::from_cols(t1, t2, n);
    let s = Mat3::from_diagonal(Vec3::new(
        sigma_t1 * sigma_t1,
        sigma_t2 * sigma_t2,
        sigma_n * sigma_n,
    ));
    let sigma = r * s * r.transpose();
    [
        sigma.x_axis.x,
        sigma.y_axis.x,
        sigma.z_axis.x,
        sigma.y_axis.y,
        sigma.z_axis.y,
        sigma.z_axis.z,
    ]
}

pub fn covariance_from_quat_scale(rot: Quat, scale: Vec3) -> [f32; 6] {
    let r = Mat3::from_quat(rot.normalize());
    let s = Mat3::from_diagonal(scale * scale);
    let sigma = r * s * r.transpose();
    [
        sigma.x_axis.x,
        sigma.y_axis.x,
        sigma.z_axis.x,
        sigma.y_axis.y,
        sigma.z_axis.y,
        sigma.z_axis.z,
    ]
}

pub fn tangent_basis(n: Vec3) -> (Vec3, Vec3) {
    let n = n.normalize_or_zero();
    let up = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let t1 = up.cross(n).normalize_or_zero();
    let t2 = n.cross(t1).normalize_or_zero();
    (t1, t2)
}

/// Baked or loaded scene buffer ready for GPU upload.
#[derive(Clone, Debug)]
pub struct WorldBuffer {
    pub name: String,
    pub splats: Vec<SplatGpu>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub background: [f32; 3],
    pub default_palette: Option<String>,
    pub source_path: Option<PathBuf>,
}

impl WorldBuffer {
    pub fn from_splats(name: impl Into<String>, splats: Vec<SplatGpu>) -> Self {
        let (bounds_min, bounds_max) = compute_bounds(&splats);
        Self {
            name: name.into(),
            splats,
            bounds_min,
            bounds_max,
            background: [0.08, 0.10, 0.16],
            default_palette: None,
            source_path: None,
        }
    }

    pub fn center(&self) -> Vec3 {
        (self.bounds_min + self.bounds_max) * 0.5
    }

    pub fn radius(&self) -> f32 {
        ((self.bounds_max - self.bounds_min).length() * 0.5).max(0.5)
    }
}

pub fn compute_bounds(splats: &[SplatGpu]) -> (Vec3, Vec3) {
    if splats.is_empty() {
        return (Vec3::splat(-1.0), Vec3::splat(1.0));
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for s in splats {
        let p = s.position();
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    (bmin, bmax)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splat_gpu_is_64_bytes() {
        assert_eq!(std::mem::size_of::<SplatGpu>(), 64);
        assert_eq!(std::mem::size_of::<ProjectedSplat>(), 80);
    }

    #[test]
    fn pack_unpack_rgb_ramp_roundtrip() {
        let packed = pack_rgb_ramp([240, 128, 37], 5);
        let (rgb, ramp) = unpack_rgb_ramp(packed);
        assert_eq!(rgb, [240, 128, 37]);
        assert_eq!(ramp, 5);
    }

    #[test]
    fn covariance_is_positive_definite() {
        let n = Vec3::new(0.3, 0.8, -0.5).normalize();
        let (t1, t2) = tangent_basis(n);
        let c = covariance_from_basis(t1, t2, n, 0.12, 0.12, 0.03);
        let m = Mat3::from_cols(
            Vec3::new(c[0], c[1], c[2]),
            Vec3::new(c[1], c[3], c[4]),
            Vec3::new(c[2], c[4], c[5]),
        );
        let det = m.determinant();
        let expected = 0.12f32.powi(4) * 0.03f32.powi(2);
        assert!((det - expected).abs() < 1e-7, "det={det} expected={expected}");
    }
}
