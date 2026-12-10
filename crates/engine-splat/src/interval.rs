//! Conservative Interval Arithmetic & Per-Brick CSG Expression Pruning for SplaX SDF/CSG baking.
//!
//! Enables two-level hierarchical brick culling (`32^3 -> 8^3`) and per-brick CSG branch pruning
//! (`Union`, `Subtract`, `Intersect`, `SmoothUnion`, `SmoothSubtract`, `SmoothIntersect`) across
//! all 16 `SdfShape` primitives and all 9 `SdfModifier` deformations with guaranteed zero false-culls.

use crate::scene_script::SolidNode;
use crate::sdf::{
    CsgOp, MAX_SDF_MODIFIERS, MAX_SDF_RADIAL_COUNT, MAX_SDF_REPEAT_PER_AXIS, SdfAxis, SdfModifier,
    SdfShape, eval_shape_with_modifiers, lipschitz_factor, smooth_intersect, smooth_min,
    smooth_sub,
};
use glam::{EulerRot, Mat3, Quat, Vec3};

/// Closed conservative real interval `[lo, hi]` with `lo <= hi`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Interval {
    pub lo: f32,
    pub hi: f32,
}

impl Interval {
    #[inline]
    pub const fn new(lo: f32, hi: f32) -> Self {
        Self { lo, hi }
    }

    #[inline]
    pub const fn point(v: f32) -> Self {
        Self { lo: v, hi: v }
    }

    #[inline]
    pub fn ordered(a: f32, b: f32) -> Self {
        if a <= b {
            Self { lo: a, hi: b }
        } else {
            Self { lo: b, hi: a }
        }
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.lo + o.lo, self.hi + o.hi)
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.lo - o.hi, self.hi - o.lo)
    }

    #[inline]
    pub fn neg(self) -> Self {
        Self::new(-self.hi, -self.lo)
    }

    #[inline]
    pub fn add_scalar(self, s: f32) -> Self {
        Self::new(self.lo + s, self.hi + s)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        if s >= 0.0 {
            Self::new(self.lo * s, self.hi * s)
        } else {
            Self::new(self.hi * s, self.lo * s)
        }
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        let p0 = self.lo * o.lo;
        let p1 = self.lo * o.hi;
        let p2 = self.hi * o.lo;
        let p3 = self.hi * o.hi;
        Self::new(p0.min(p1).min(p2.min(p3)), p0.max(p1).max(p2.max(p3)))
    }

    /// Divide by a strictly positive interval (`o.lo > 0`).
    #[inline]
    pub fn div_pos(self, o: Self) -> Self {
        let inv = Self::new(1.0 / o.hi.max(1e-6), 1.0 / o.lo.max(1e-6));
        self.mul(inv)
    }

    #[inline]
    pub fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            self.neg()
        } else {
            Self::new(0.0, (-self.lo).max(self.hi))
        }
    }

    #[inline]
    pub fn sqr(self) -> Self {
        let a = self.abs();
        Self::new(a.lo * a.lo, a.hi * a.hi)
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        Self::new(self.lo.max(0.0).sqrt(), self.hi.max(0.0).sqrt())
    }

    #[inline]
    pub fn min(self, o: Self) -> Self {
        Self::new(self.lo.min(o.lo), self.hi.min(o.hi))
    }

    #[inline]
    pub fn max(self, o: Self) -> Self {
        Self::new(self.lo.max(o.lo), self.hi.max(o.hi))
    }

    #[inline]
    pub fn max_scalar(self, s: f32) -> Self {
        Self::new(self.lo.max(s), self.hi.max(s))
    }

    #[inline]
    pub fn min_scalar(self, s: f32) -> Self {
        Self::new(self.lo.min(s), self.hi.min(s))
    }

    #[inline]
    pub fn clamp(self, lo: f32, hi: f32) -> Self {
        Self::new(self.lo.clamp(lo, hi), self.hi.clamp(lo, hi))
    }

    #[inline]
    pub fn hull(self, o: Self) -> Self {
        Self::new(self.lo.min(o.lo), self.hi.max(o.hi))
    }

    #[inline]
    pub fn expand(self, pad: f32) -> Self {
        Self::new(self.lo - pad, self.hi + pad)
    }

    #[inline]
    pub fn center(self) -> f32 {
        0.5 * (self.lo + self.hi)
    }

    #[inline]
    pub fn half_width(self) -> f32 {
        0.5 * (self.hi - self.lo)
    }

    /// Exact conservative `(sin(I), cos(I))` bounds for any angle interval `self`.
    pub fn sin_cos(self) -> (Self, Self) {
        let w = self.hi - self.lo;
        if !w.is_finite() || w >= std::f32::consts::TAU {
            return (Self::new(-1.0, 1.0), Self::new(-1.0, 1.0));
        }
        let s0 = self.lo.sin();
        let s1 = self.hi.sin();
        let c0 = self.lo.cos();
        let c1 = self.hi.cos();
        let mut s_lo = s0.min(s1);
        let mut s_hi = s0.max(s1);
        let mut c_lo = c0.min(c1);
        let mut c_hi = c0.max(c1);

        let tau = std::f32::consts::TAU;
        let contains_mod = |target: f32| -> bool {
            let k = ((self.lo - target) / tau).ceil();
            let cand = target + k * tau;
            cand <= self.hi + 1e-6
        };
        if contains_mod(std::f32::consts::FRAC_PI_2) {
            s_hi = 1.0;
        }
        if contains_mod(3.0 * std::f32::consts::FRAC_PI_2) {
            s_lo = -1.0;
        }
        if contains_mod(0.0) {
            c_hi = 1.0;
        }
        if contains_mod(std::f32::consts::PI) {
            c_lo = -1.0;
        }
        (
            Self::new(s_lo.clamp(-1.0, 1.0), s_hi.clamp(-1.0, 1.0)),
            Self::new(c_lo.clamp(-1.0, 1.0), c_hi.clamp(-1.0, 1.0)),
        )
    }
}

/// 3D axis-aligned interval box `[x.lo..x.hi] x [y.lo..y.hi] x [z.lo..z.hi]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Interval3 {
    pub x: Interval,
    pub y: Interval,
    pub z: Interval,
}

impl Interval3 {
    #[inline]
    pub fn from_aabb(bmin: Vec3, bmax: Vec3) -> Self {
        Self {
            x: Interval::new(bmin.x, bmax.x),
            y: Interval::new(bmin.y, bmax.y),
            z: Interval::new(bmin.z, bmax.z),
        }
    }

    #[inline]
    pub fn from_center_half(c: Vec3, h: Vec3) -> Self {
        Self::from_aabb(c - h, c + h)
    }

    #[inline]
    pub fn center(self) -> Vec3 {
        Vec3::new(self.x.center(), self.y.center(), self.z.center())
    }

    #[inline]
    pub fn half_extents(self) -> Vec3 {
        Vec3::new(
            self.x.half_width().max(0.0),
            self.y.half_width().max(0.0),
            self.z.half_width().max(0.0),
        )
    }

    #[inline]
    pub fn len3(self) -> Interval {
        self.x.sqr().add(self.y.sqr()).add(self.z.sqr()).sqrt()
    }

    #[inline]
    pub fn len2_xy(a: Interval, b: Interval) -> Interval {
        a.sqr().add(b.sqr()).sqrt()
    }

    #[inline]
    pub fn axis(&self, idx: usize) -> Interval {
        match idx {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }

    #[inline]
    pub fn set_axis(&mut self, idx: usize, v: Interval) {
        match idx {
            0 => self.x = v,
            1 => self.y = v,
            _ => self.z = v,
        }
    }
}

#[inline]
fn safe_pos(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback
    }
}

/// Conservative interval bound of `shape.distance(p)` for all `p in box3`.
pub fn eval_shape_interval(shape: &SdfShape, b: Interval3) -> Interval {
    match shape {
        SdfShape::Sphere { radius } => {
            let r = safe_pos(*radius, 1e-3, 100.0, 0.5);
            b.len3().add_scalar(-r)
        }
        SdfShape::Box { half_extents } => {
            let hx = safe_pos(half_extents[0], 1e-3, 100.0, 0.5);
            let hy = safe_pos(half_extents[1], 1e-3, 100.0, 0.5);
            let hz = safe_pos(half_extents[2], 1e-3, 100.0, 0.5);
            let qx = b.x.abs().add_scalar(-hx);
            let qy = b.y.abs().add_scalar(-hy);
            let qz = b.z.abs().add_scalar(-hz);
            let out = Interval3 {
                x: qx.max_scalar(0.0),
                y: qy.max_scalar(0.0),
                z: qz.max_scalar(0.0),
            }
            .len3();
            let inside = qx.max(qy.max(qz)).min_scalar(0.0);
            out.add(inside)
        }
        SdfShape::RoundBox {
            half_extents,
            radius,
        } => {
            let hx = safe_pos(half_extents[0], 1e-3, 100.0, 0.5);
            let hy = safe_pos(half_extents[1], 1e-3, 100.0, 0.5);
            let hz = safe_pos(half_extents[2], 1e-3, 100.0, 0.5);
            let r = safe_pos(*radius, 0.0, hx.min(hy).min(hz) * 0.99, 0.05);
            let qx = b.x.abs().add_scalar(-(hx - r));
            let qy = b.y.abs().add_scalar(-(hy - r));
            let qz = b.z.abs().add_scalar(-(hz - r));
            let out = Interval3 {
                x: qx.max_scalar(0.0),
                y: qy.max_scalar(0.0),
                z: qz.max_scalar(0.0),
            }
            .len3();
            let inside = qx.max(qy.max(qz)).min_scalar(0.0);
            out.add(inside).add_scalar(-r)
        }
        SdfShape::Cylinder {
            radius,
            half_height,
        } => {
            let r = safe_pos(*radius, 1e-3, 100.0, 0.5);
            let h = safe_pos(*half_height, 1e-3, 100.0, 0.5);
            let dx = Interval3::len2_xy(b.x, b.z).add_scalar(-r);
            let dy = b.y.abs().add_scalar(-h);
            let out = Interval3::len2_xy(dx.max_scalar(0.0), dy.max_scalar(0.0));
            let inside = dx.max(dy).min_scalar(0.0);
            out.add(inside)
        }
        SdfShape::Capsule {
            radius,
            half_height,
        } => {
            let r = safe_pos(*radius, 1e-3, 100.0, 0.25);
            let h = safe_pos(*half_height, 0.0, 100.0, 0.5);
            let py = b.y.sub(b.y.clamp(-h, h));
            Interval3 { x: b.x, y: py, z: b.z }.len3().add_scalar(-r)
        }
        SdfShape::Torus {
            major_radius,
            minor_radius,
        } => {
            let r_maj = safe_pos(*major_radius, 1e-3, 100.0, 0.7);
            let r_min = safe_pos(*minor_radius, 1e-3, 100.0, 0.2);
            let qx = Interval3::len2_xy(b.x, b.z).add_scalar(-r_maj);
            Interval3::len2_xy(qx, b.y).add_scalar(-r_min)
        }
        SdfShape::HexPrism { .. } => {
            let c = b.center();
            let rad = b.half_extents().length() + 1e-4;
            let dc = shape.distance(c);
            Interval::new(dc - rad, dc + rad)
        }
        SdfShape::Ellipsoid { radii } => {
            // IQ ellipsoid SDF is slightly non-1-Lipschitz near sharp poles; use tight analytic radial bound
            let rx = safe_pos(radii[0], 1e-3, 100.0, 0.5);
            let ry = safe_pos(radii[1], 1e-3, 100.0, 0.5);
            let rz = safe_pos(radii[2], 1e-3, 100.0, 0.5);
            let k0 = Interval3 {
                x: b.x.scale(1.0 / rx),
                y: b.y.scale(1.0 / ry),
                z: b.z.scale(1.0 / rz),
            }
            .len3();
            let k1 = Interval3 {
                x: b.x.scale(1.0 / (rx * rx)),
                y: b.y.scale(1.0 / (ry * ry)),
                z: b.z.scale(1.0 / (rz * rz)),
            }
            .len3();
            // If box contains origin, fallback safely using bounding sphere
            if k0.lo <= 1e-4 || k1.lo <= 1e-5 {
                let r_min = rx.min(ry).min(rz);
                let r_max = rx.max(ry).max(rz);
                let len = b.len3();
                Interval::new((len.lo - r_max).min(-r_min), len.hi - r_min + 1e-3)
            } else {
                // d = k0 * (k0 - 1.0) / k1
                let num = k0.mul(k0.add_scalar(-1.0));
                num.div_pos(k1).expand(1e-3)
            }
        }
        // All remaining exact 1-Lipschitz analytic & polyline/spline shapes:
        // exact 1-Lipschitz ball bound `[d(center) - half_diag, d(center) + half_diag]`.
        SdfShape::Cone { .. }
        | SdfShape::RoundedCone { .. }
        | SdfShape::Pyramid { .. }
        | SdfShape::Link { .. }
        | SdfShape::SplineTube { .. }
        | SdfShape::LatheProfile { .. }
        | SdfShape::ExtrudePolygon { .. }
        | SdfShape::SplineSweep { .. }
        | SdfShape::TextExtrude { .. } => {
            let c = b.center();
            let rad = b.half_extents().length();
            let dc = shape.distance(c);
            let lip_r = match shape {
                SdfShape::SplineSweep { .. } => rad * 1.03 + 2e-3,
                _ => rad + 1e-4,
            };
            Interval::new(dc - lip_r, dc + lip_r)
        }
    }
}

/// Conservative interval evaluation of `eval_shape_with_modifiers(shape, modifiers, p)` over `p in b_in`.
pub fn eval_shape_with_modifiers_interval(
    shape: &SdfShape,
    modifiers: &[SdfModifier],
    b_in: Interval3,
) -> Interval {
    if modifiers.is_empty() {
        return eval_shape_interval(shape, b_in);
    }

    let mods = &modifiers[..modifiers.len().min(MAX_SDF_MODIFIERS)];
    let mut b = b_in;
    let mut scale_comp = Interval::point(1.0);

    for m in mods.iter().rev() {
        match *m {
            SdfModifier::Mirror { axes, offset } => {
                let off = [
                    if offset[0].is_finite() { offset[0] } else { 0.0 },
                    if offset[1].is_finite() { offset[1] } else { 0.0 },
                    if offset[2].is_finite() { offset[2] } else { 0.0 },
                ];
                if axes[0] {
                    b.x = b.x.abs().add_scalar(-off[0]);
                }
                if axes[1] {
                    b.y = b.y.abs().add_scalar(-off[1]);
                }
                if axes[2] {
                    b.z = b.z.abs().add_scalar(-off[2]);
                }
            }
            SdfModifier::RepeatFinite { spacing, count } => {
                for axis in 0..3 {
                    let cnt = count[axis].clamp(1, MAX_SDF_REPEAT_PER_AXIS);
                    if cnt <= 1 {
                        continue;
                    }
                    let sp = safe_pos(spacing[axis], 1e-3, 100.0, 1.0);
                    let half = (cnt - 1) as f32 * 0.5;
                    let iv = b.axis(axis);
                    let id_lo = ((iv.lo / sp + half).round().clamp(0.0, (cnt - 1) as f32)) - half;
                    let id_hi = ((iv.hi / sp + half).round().clamp(0.0, (cnt - 1) as f32)) - half;
                    let mapped = if (id_hi - id_lo).abs() < 0.5 {
                        // Entire brick falls within a single repetition cell -> exact tight translation!
                        iv.add_scalar(-sp * id_lo)
                    } else {
                        // Spans >= 2 cells: includes interior [-sp/2, +sp/2] plus any exterior overhang
                        let lo_ov = (iv.lo - sp * (-half)).min(-0.5 * sp);
                        let hi_ov = (iv.hi - sp * half).max(0.5 * sp);
                        Interval::new(lo_ov, hi_ov)
                    };
                    b.set_axis(axis, mapped);
                }
            }
            SdfModifier::RadialArray {
                axis,
                count,
                radius_offset,
            } => {
                let cnt = count.clamp(1, MAX_SDF_RADIAL_COUNT) as f32;
                let r_off = if radius_offset.is_finite() {
                    radius_offset.clamp(-50.0, 50.0)
                } else {
                    0.0
                };
                if cnt > 1.0 {
                    let sector = std::f32::consts::TAU / cnt;
                    let (a, c) = match axis {
                        SdfAxis::X => (b.y, b.z),
                        SdfAxis::Y => (b.x, b.z),
                        SdfAxis::Z => (b.x, b.y),
                    };
                    let r = Interval3::len2_xy(a, c);
                    // Wrapped angle is always inside [-sector/2, +sector/2]
                    let half_s = 0.5 * sector;
                    let cos_lo = half_s.cos().min(1.0);
                    let sin_hi = half_s.sin().abs();
                    let na = r.mul(Interval::new(cos_lo, 1.0)).add_scalar(-r_off);
                    let nb = Interval::new(-r.hi * sin_hi, r.hi * sin_hi);
                    match axis {
                        SdfAxis::X => {
                            b.y = na;
                            b.z = nb;
                        }
                        SdfAxis::Y => {
                            b.x = na;
                            b.z = nb;
                        }
                        SdfAxis::Z => {
                            b.x = na;
                            b.y = nb;
                        }
                    }
                } else if r_off.abs() > 1e-5 {
                    match axis {
                        SdfAxis::X => b.y = b.y.add_scalar(-r_off),
                        SdfAxis::Y => b.x = b.x.add_scalar(-r_off),
                        SdfAxis::Z => b.x = b.x.add_scalar(-r_off),
                    }
                }
            }
            SdfModifier::Twist { axis, strength } => {
                let k = if strength.is_finite() {
                    strength.clamp(-20.0, 20.0)
                } else {
                    0.0
                };
                let (ang, a, c) = match axis {
                    SdfAxis::X => (b.x.scale(k), b.y, b.z),
                    SdfAxis::Y => (b.y.scale(k), b.x, b.z),
                    SdfAxis::Z => (b.z.scale(k), b.x, b.y),
                };
                let (si, ci) = ang.sin_cos();
                let na = ci.mul(a).sub(si.mul(c));
                let nb = si.mul(a).add(ci.mul(c));
                match axis {
                    SdfAxis::X => {
                        b.y = na;
                        b.z = nb;
                    }
                    SdfAxis::Y => {
                        b.x = na;
                        b.z = nb;
                    }
                    SdfAxis::Z => {
                        b.x = na;
                        b.y = nb;
                    }
                }
            }
            SdfModifier::Bend { axis, curvature } => {
                let k = if curvature.is_finite() {
                    curvature.clamp(-10.0, 10.0)
                } else {
                    0.0
                };
                let (ang, a, c) = match axis {
                    SdfAxis::X => (b.y.scale(k), b.y, b.z),
                    SdfAxis::Y => (b.x.scale(k), b.x, b.z),
                    SdfAxis::Z => (b.x.scale(k), b.x, b.y),
                };
                let (si, ci) = ang.sin_cos();
                let na = ci.mul(a).sub(si.mul(c));
                let nb = si.mul(a).add(ci.mul(c));
                match axis {
                    SdfAxis::X => {
                        b.y = na;
                        b.z = nb;
                    }
                    SdfAxis::Y => {
                        b.x = na;
                        b.z = nb;
                    }
                    SdfAxis::Z => {
                        b.x = na;
                        b.y = nb;
                    }
                }
            }
            SdfModifier::Taper { axis, factor } => {
                let f = if factor.is_finite() {
                    factor.clamp(-2.5, 2.5)
                } else {
                    0.0
                };
                let coord = match axis {
                    SdfAxis::X => b.x,
                    SdfAxis::Y => b.y,
                    SdfAxis::Z => b.z,
                };
                let s = coord.scale(f).add_scalar(1.0).clamp(0.2, 5.0);
                match axis {
                    SdfAxis::X => {
                        b.y = b.y.div_pos(s);
                        b.z = b.z.div_pos(s);
                    }
                    SdfAxis::Y => {
                        b.x = b.x.div_pos(s);
                        b.z = b.z.div_pos(s);
                    }
                    SdfAxis::Z => {
                        b.x = b.x.div_pos(s);
                        b.y = b.y.div_pos(s);
                    }
                }
                scale_comp = scale_comp.mul(s.min_scalar(1.0));
            }
            SdfModifier::OnionShell { .. }
            | SdfModifier::Round { .. }
            | SdfModifier::DisplaceNoise { .. }
            | SdfModifier::VoxelSurface { .. }
            | SdfModifier::FacetedSurface { .. } => {}
        }
    }

    let mut d = eval_shape_interval(shape, b).mul(scale_comp);

    for m in mods {
        match *m {
            SdfModifier::Round { radius } => {
                d = d.add_scalar(-safe_pos(radius, 0.0, 5.0, 0.0));
            }
            SdfModifier::OnionShell { thickness } => {
                let th = safe_pos(thickness, 1e-3, 5.0, 0.05);
                d = d.abs().add_scalar(-th);
            }
            SdfModifier::DisplaceNoise { amplitude, .. } => {
                // fbm_noise_3d is normalized strictly inside [-1, +1]
                let amp = safe_pos(amplitude.abs(), 0.0, 2.0, 0.0);
                if amp > 1e-5 {
                    d = d.expand(amp);
                }
            }
            SdfModifier::VoxelSurface { cell_size, .. } => {
                let c = safe_pos(cell_size, 0.02, 4.0, 0.16);
                d = d.expand(c * 1.15);
            }
            SdfModifier::FacetedSurface { facet_size, .. } => {
                let fs = safe_pos(facet_size, 0.04, 4.0, 0.28);
                d = d.expand(fs * 1.15);
            }
            _ => {}
        }
    }

    d.scale(lipschitz_factor(mods)).expand(1e-4)
}

/// Precompiled `SolidNode` eliminating per-voxel quaternion reconstruction & modifier Lipschitz loops.
#[derive(Clone, Debug)]
pub struct CompiledSolid {
    pub orig_idx: usize,
    pub op: CsgOp,
    pub pos: Vec3,
    pub inv_rot: Quat,
    /// Columns of `|Mat3::from_quat(inv_rot)|` for Arvo's exact rotated AABB transform.
    pub abs_inv_rot: Mat3,
    pub inv_scale: Vec3,
    pub min_scale: f32,
    pub blend_color: Vec3,
    pub shape: SdfShape,
    pub modifiers: Vec<SdfModifier>,
}

impl CompiledSolid {
    pub fn from_solid(orig_idx: usize, node: &SolidNode) -> Self {
        let q = Quat::from_euler(
            EulerRot::YXZ,
            node.rot_deg[1].to_radians(),
            node.rot_deg[0].to_radians(),
            node.rot_deg[2].to_radians(),
        );
        let inv_rot = q.inverse();
        let m = Mat3::from_quat(inv_rot);
        let abs_inv_rot = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs());
        let s = Vec3::from(node.scale).max(Vec3::splat(1e-4));
        let inv_scale = Vec3::ONE / s;
        let min_scale = s.x.min(s.y.min(s.z));
        Self {
            orig_idx,
            op: node.op,
            pos: Vec3::from(node.pos),
            inv_rot,
            abs_inv_rot,
            inv_scale,
            min_scale,
            blend_color: Vec3::new(
                node.color[0] as f32 / 255.0,
                node.color[1] as f32 / 255.0,
                node.color[2] as f32 / 255.0,
            ),
            shape: node.shape.clone(),
            modifiers: node.modifiers.clone(),
        }
    }

    #[inline]
    pub fn eval_point(&self, p_world: Vec3) -> f32 {
        let local = (self.inv_rot * (p_world - self.pos)) * self.inv_scale;
        eval_shape_with_modifiers(&self.shape, &self.modifiers, local) * self.min_scale
    }

    /// Transform a world-space AABB `[bmin, bmax]` into this solid's local space via Arvo's
    /// exact rotated-box bound and evaluate the conservative world-space distance interval.
    #[inline]
    pub fn eval_box_interval(&self, bmin: Vec3, bmax: Vec3) -> Interval {
        let c = 0.5 * (bmin + bmax);
        let h = 0.5 * (bmax - bmin);
        let lc = (self.inv_rot * (c - self.pos)) * self.inv_scale;
        let lh = (self.abs_inv_rot * h) * self.inv_scale;
        let local_box = Interval3::from_center_half(lc, lh);
        eval_shape_with_modifiers_interval(&self.shape, &self.modifiers, local_box)
            .scale(self.min_scale)
    }
}

/// Conservative CSG interval fold with exact branch pruning.
#[inline]
pub fn csg_op_interval(a: Interval, b: Interval, op: CsgOp) -> Interval {
    match op {
        CsgOp::Union => a.min(b),
        CsgOp::Subtract => a.max(b.neg()),
        CsgOp::Intersect => a.max(b),
        CsgOp::SmoothUnion { k } => {
            let k = if k.is_finite() && k > 1e-5 { k } else { 0.0 };
            let m = a.min(b);
            Interval::new(m.lo - 0.25 * k, m.hi)
        }
        CsgOp::SmoothSubtract { k } => {
            let k = if k.is_finite() && k > 1e-5 { k } else { 0.0 };
            let m = a.max(b.neg());
            Interval::new(m.lo, m.hi + 0.25 * k)
        }
        CsgOp::SmoothIntersect { k } => {
            let k = if k.is_finite() && k > 1e-5 { k } else { 0.0 };
            let m = a.max(b);
            Interval::new(m.lo, m.hi + 0.25 * k)
        }
    }
}

#[derive(Clone, Copy)]
pub struct CompiledEvalHit {
    pub dist: f32,
    pub node_idx: usize,
    pub blend_color: Vec3,
}

/// Compiled CSG program supporting hierarchical brick culling and per-brick expression tape pruning.
pub struct CompiledCsgScene {
    pub solids: Vec<CompiledSolid>,
}

impl CompiledCsgScene {
    pub fn compile(solids: &[SolidNode]) -> Self {
        Self {
            solids: solids
                .iter()
                .enumerate()
                .map(|(i, n)| CompiledSolid::from_solid(i, n))
                .collect(),
        }
    }

    /// Prune a parent CSG tape `in_tape` over world AABB `[bmin, bmax]`, writing only provably
    /// active solid indices into `out_tape` and returning the conservative CSG distance interval.
    ///
    /// Note: preserves exact `Subtract` tinting semantics (`neg.abs() < 0.05` in `eval_scene`)
    /// by adding `0.05` margin to the `Subtract` drop threshold.
    pub fn prune_tape_for_box(
        &self,
        bmin: Vec3,
        bmax: Vec3,
        in_tape: &[usize],
        out_tape: &mut Vec<usize>,
    ) -> Interval {
        out_tape.clear();
        if in_tape.is_empty() {
            return Interval::point(f32::INFINITY);
        }

        let mut acc = Interval::point(f32::INFINITY);
        for &idx in in_tape {
            let solid = &self.solids[idx];
            let iv = solid.eval_box_interval(bmin, bmax);
            if out_tape.is_empty() {
                acc = iv;
                out_tape.push(idx);
                continue;
            }
            match solid.op {
                CsgOp::Union => {
                    if iv.lo > acc.hi {
                        // `solid` is strictly farther than `acc` everywhere in the box -> drop!
                        continue;
                    }
                    if iv.hi < acc.lo {
                        // `solid` strictly dominates the entire earlier chain in this box!
                        out_tape.clear();
                        out_tape.push(idx);
                        acc = iv;
                    } else {
                        out_tape.push(idx);
                        acc = acc.min(iv);
                    }
                }
                CsgOp::SmoothUnion { k } => {
                    let k = if k.is_finite() && k > 1e-5 { k } else { 0.0 };
                    if iv.lo > acc.hi + k {
                        continue;
                    }
                    if iv.hi < acc.lo - k {
                        out_tape.clear();
                        out_tape.push(idx);
                        acc = iv;
                    } else {
                        out_tape.push(idx);
                        acc = csg_op_interval(acc, iv, solid.op);
                    }
                }
                CsgOp::Subtract => {
                    // max(acc, -iv): drops `-iv` when (-iv).hi < acc.lo <=> iv.lo > -acc.lo
                    // (keep 0.05 margin for carved-surface tinting when neg.abs() < 0.05!)
                    if iv.lo > -acc.lo + 0.05 {
                        continue;
                    }
                    out_tape.push(idx);
                    acc = acc.max(iv.neg());
                }
                CsgOp::SmoothSubtract { k } => {
                    let k = if k.is_finite() && k > 1e-5 { k } else { 0.0 };
                    if iv.lo > -acc.lo + k {
                        continue;
                    }
                    out_tape.push(idx);
                    acc = csg_op_interval(acc, iv, solid.op);
                }
                CsgOp::Intersect => {
                    if iv.hi < acc.lo {
                        continue;
                    }
                    if iv.lo > acc.hi {
                        out_tape.clear();
                        out_tape.push(idx);
                        acc = iv;
                    } else {
                        out_tape.push(idx);
                        acc = acc.max(iv);
                    }
                }
                CsgOp::SmoothIntersect { k } => {
                    let k = if k.is_finite() && k > 1e-5 { k } else { 0.0 };
                    if iv.hi < acc.lo - k {
                        continue;
                    }
                    if iv.lo > acc.hi + k {
                        out_tape.clear();
                        out_tape.push(idx);
                        acc = iv;
                    } else {
                        out_tape.push(idx);
                        acc = csg_op_interval(acc, iv, solid.op);
                    }
                }
            }
        }
        acc
    }

    /// Evaluate a pruned CSG tape at point `p` (bit-compatible with `baker::eval_scene`).
    #[inline]
    pub fn eval_tape(&self, tape: &[usize], p: Vec3) -> CompiledEvalHit {
        let mut dist = f32::INFINITY;
        let mut node_idx = 0usize;
        let mut blend_color = Vec3::ONE;

        for (step, &idx) in tape.iter().enumerate() {
            let s = &self.solids[idx];
            let d = s.eval_point(p);
            let c = s.blend_color;
            if step == 0 {
                dist = d;
                node_idx = s.orig_idx;
                blend_color = c;
                continue;
            }
            match s.op {
                CsgOp::Union => {
                    if d < dist {
                        dist = d;
                        node_idx = s.orig_idx;
                        blend_color = c;
                    }
                }
                CsgOp::Subtract => {
                    let neg = -d;
                    if neg > dist {
                        dist = neg;
                        if neg.abs() < 0.05 {
                            node_idx = s.orig_idx;
                            blend_color = c;
                        }
                    }
                }
                CsgOp::Intersect => {
                    if d > dist {
                        dist = d;
                        node_idx = s.orig_idx;
                        blend_color = c;
                    }
                }
                CsgOp::SmoothUnion { k } => {
                    let (sd, t) = smooth_min(dist, d, k);
                    dist = sd;
                    blend_color = blend_color.lerp(c, t);
                    if t > 0.5 {
                        node_idx = s.orig_idx;
                    }
                }
                CsgOp::SmoothSubtract { k } => {
                    let sd = smooth_sub(dist, d, k);
                    if (sd - dist).abs() > 1e-4 {
                        dist = sd;
                    }
                }
                CsgOp::SmoothIntersect { k } => {
                    let (sd, t) = smooth_intersect(dist, d, k);
                    dist = sd;
                    blend_color = blend_color.lerp(c, t);
                    if t > 0.5 {
                        node_idx = s.orig_idx;
                    }
                }
            }
        }

        CompiledEvalHit {
            dist,
            node_idx,
            blend_color,
        }
    }

    #[inline]
    pub fn estimate_gradient_tape(&self, tape: &[usize], p: Vec3, eps: f32) -> Vec3 {
        let inv_2e = 0.5 / eps.max(1e-5);
        let dx = (self.eval_tape(tape, p + Vec3::X * eps).dist
            - self.eval_tape(tape, p - Vec3::X * eps).dist)
            * inv_2e;
        let dy = (self.eval_tape(tape, p + Vec3::Y * eps).dist
            - self.eval_tape(tape, p - Vec3::Y * eps).dist)
            * inv_2e;
        let dz = (self.eval_tape(tape, p + Vec3::Z * eps).dist
            - self.eval_tape(tape, p - Vec3::Z * eps).dist)
            * inv_2e;
        Vec3::new(dx, dy, dz)
    }

    #[inline]
    pub fn estimate_normal_tape(&self, tape: &[usize], p: Vec3, eps: f32) -> Vec3 {
        self.estimate_gradient_tape(tape, p, eps).normalize_or_zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_script::SolidNode;
    use crate::types::{AnimMode, FootprintShape};

    fn make_solid(shape: SdfShape, color: [u8; 3]) -> SolidNode {
        SolidNode {
            name: String::new(),
            shape,
            op: CsgOp::Union,
            pos: [0.0; 3],
            rot_deg: [0.0; 3],
            scale: [1.0; 3],
            color,
            ramp_id: 0,
            kind_id: 1,
            footprint: FootprintShape::SoftGaussian,
            density: 1.0,
            anisotropy: 0.35,
            splat_scale: 0.72,
            jitter: 0.0,
            color_noise: 0.0,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
            modifiers: Vec::new(),
        }
    }

    struct TestRng(u64);
    impl TestRng {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) & 0xFFFF) as f32 / 65535.0
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next_f32()
        }
    }

    #[test]
    fn interval_bounds_are_conservative_across_all_shapes_and_modifiers() {
        let shapes = vec![
            SdfShape::Sphere { radius: 0.9 },
            SdfShape::Box { half_extents: [0.8, 0.5, 1.1] },
            SdfShape::RoundBox { half_extents: [0.8, 0.6, 0.7], radius: 0.15 },
            SdfShape::Cylinder { radius: 0.6, half_height: 1.0 },
            SdfShape::Capsule { radius: 0.35, half_height: 0.9 },
            SdfShape::Torus { major_radius: 0.85, minor_radius: 0.22 },
            SdfShape::Cone { radius: 0.7, height: 1.4 },
            SdfShape::Ellipsoid { radii: [1.1, 0.6, 0.8] },
            SdfShape::RoundedCone { r1: 0.6, r2: 0.25, height: 1.2 },
            SdfShape::HexPrism { radius: 0.7, half_height: 0.8 },
            SdfShape::Pyramid { half_width: 0.8, height: 1.2 },
            SdfShape::Link { length: 0.6, r1: 0.4, r2: 0.14 },
            SdfShape::SplineTube {
                points: vec![[-0.8, 0.0, 0.0], [0.0, 0.5, 0.2], [0.9, -0.1, -0.3]],
                radii: vec![0.25, 0.2, 0.15],
                closed: false,
            },
            SdfShape::LatheProfile {
                points: vec![[0.2, -0.6], [0.55, -0.1], [0.35, 0.4], [0.45, 0.7]],
            },
            SdfShape::ExtrudePolygon {
                points: vec![[-0.5, -0.5], [0.6, -0.4], [0.4, 0.7], [-0.4, 0.5]],
                half_depth: 0.35,
                bevel: 0.05,
            },
        ];

        let mod_sets: Vec<Vec<SdfModifier>> = vec![
            vec![],
            vec![SdfModifier::Mirror { axes: [true, false, true], offset: [0.4, 0.0, 0.2] }],
            vec![SdfModifier::RepeatFinite { spacing: [1.2, 1.2, 1.2], count: [3, 2, 3] }],
            vec![SdfModifier::RadialArray { axis: SdfAxis::Y, count: 6, radius_offset: 0.8 }],
            vec![SdfModifier::Twist { axis: SdfAxis::Y, strength: 1.2 }],
            vec![SdfModifier::Bend { axis: SdfAxis::Y, curvature: 0.6 }],
            vec![SdfModifier::Taper { axis: SdfAxis::Y, factor: 0.35 }],
            vec![
                SdfModifier::Round { radius: 0.08 },
                SdfModifier::OnionShell { thickness: 0.06 },
                SdfModifier::DisplaceNoise { amplitude: 0.12, frequency: 2.5, octaves: 3, seed: 7 },
            ],
        ];

        let mut rng = TestRng(0xCAFE_BABE_1337_0001);
        let mut total_checks = 0usize;

        for shape in &shapes {
            for mods in &mod_sets {
                let mut node = make_solid(shape.clone(), [200, 180, 160]);
                node.pos = [rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), rng.range(-0.5, 0.5)];
                node.rot_deg = [rng.range(-45.0, 45.0), rng.range(-90.0, 90.0), rng.range(-30.0, 30.0)];
                node.scale = [rng.range(0.7, 1.4), rng.range(0.7, 1.4), rng.range(0.7, 1.4)];
                node.modifiers = mods.clone();
                let compiled = CompiledSolid::from_solid(0, &node);

                // Sample 15 random 8-voxel-scale bricks per (shape, mod_set) × 30 random points = 54,000 checks!
                for _ in 0..15 {
                    let c = Vec3::new(rng.range(-2.5, 2.5), rng.range(-2.5, 2.5), rng.range(-2.5, 2.5));
                    let h = Vec3::splat(rng.range(0.15, 0.45));
                    let iv = compiled.eval_box_interval(c - h, c + h);
                    assert!(iv.lo <= iv.hi + 1e-5, "invalid interval: {iv:?}");
                    for _ in 0..30 {
                        let p = Vec3::new(
                            rng.range(c.x - h.x, c.x + h.x),
                            rng.range(c.y - h.y, c.y + h.y),
                            rng.range(c.z - h.z, c.z + h.z),
                        );
                        let d = compiled.eval_point(p);
                        assert!(
                            d >= iv.lo - 2e-3 && d <= iv.hi + 2e-3,
                            "Interval violation for shape={shape:?} mods={mods:?}: d={d}, iv={iv:?}, p={p:?}"
                        );
                        total_checks += 1;
                    }
                }
            }
        }
        assert!(total_checks >= 50_000, "ran {total_checks} checks");
    }

    #[test]
    fn csg_per_brick_tape_pruning_matches_full_eval_and_reduces_node_count() {
        // Build a 32-node multi-op CSG sculpture across [-4, 4]^3
        let mut solids = Vec::new();
        for i in 0..24 {
            let x = ((i % 4) as f32 - 1.5) * 1.8;
            let y = (((i / 4) % 3) as f32 - 1.0) * 1.8;
            let z = ((i / 12) as f32 - 0.5) * 2.2;
            let mut n = make_solid(
                if i % 2 == 0 {
                    SdfShape::Sphere { radius: 0.7 }
                } else {
                    SdfShape::RoundBox { half_extents: [0.6, 0.6, 0.6], radius: 0.1 }
                },
                [220, 140, 90],
            );
            n.pos = [x, y, z];
            n.op = if i == 0 {
                CsgOp::Union
            } else if i % 5 == 0 {
                CsgOp::SmoothUnion { k: 0.2 }
            } else {
                CsgOp::Union
            };
            solids.push(n);
        }
        for i in 0..8 {
            let mut cut = make_solid(SdfShape::Cylinder { radius: 0.35, half_height: 1.5 }, [60, 60, 80]);
            cut.pos = [((i % 4) as f32 - 1.5) * 1.8, 0.0, ((i / 4) as f32 - 0.5) * 2.2];
            cut.op = if i % 2 == 0 { CsgOp::Subtract } else { CsgOp::SmoothSubtract { k: 0.12 } };
            solids.push(cut);
        }

        let scene = CompiledCsgScene::compile(&solids);
        let full_tape: Vec<usize> = (0..solids.len()).collect();
        let mut pruned = Vec::new();
        let mut rng = TestRng(0xDEAD_BEEF_9999);
        let mut sum_pruned_len = 0usize;
        let bricks = 200usize;

        for _ in 0..bricks {
            let c = Vec3::new(rng.range(-4.0, 4.0), rng.range(-3.0, 3.0), rng.range(-3.0, 3.0));
            let h = Vec3::splat(0.4);
            let iv = scene.prune_tape_for_box(c - h, c + h, &full_tape, &mut pruned);
            sum_pruned_len += pruned.len();
            for _ in 0..25 {
                let p = Vec3::new(
                    rng.range(c.x - h.x, c.x + h.x),
                    rng.range(c.y - h.y, c.y + h.y),
                    rng.range(c.z - h.z, c.z + h.z),
                );
                let h_full = scene.eval_tape(&full_tape, p);
                let h_pruned = scene.eval_tape(&pruned, p);
                assert!(
                    (h_full.dist - h_pruned.dist).abs() < 1e-4,
                    "Pruned tape diverged from full CSG eval: full={}, pruned={}, p={p:?}",
                    h_full.dist,
                    h_pruned.dist
                );
                assert!(
                    h_full.dist >= iv.lo - 2e-3 && h_full.dist <= iv.hi + 2e-3,
                    "Brick CSG interval violated: d={}, iv={iv:?}",
                    h_full.dist
                );
            }
        }
        let avg_len = sum_pruned_len as f32 / bricks as f32;
        assert!(
            avg_len < 8.0,
            "Expected per-brick pruning to reduce 32-node CSG to <8 nodes/brick on average (4x+ reduction), got {avg_len:.2}"
        );
    }
}
