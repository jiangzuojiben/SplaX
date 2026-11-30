use glam::{EulerRot, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SdfShape {
    Sphere { radius: f32 },
    Box { half_extents: [f32; 3] },
    RoundBox { half_extents: [f32; 3], radius: f32 },
    Cylinder { radius: f32, half_height: f32 },
    Capsule { radius: f32, half_height: f32 },
    Torus { major_radius: f32, minor_radius: f32 },
    Cone { radius: f32, height: f32 },
    Ellipsoid { radii: [f32; 3] },
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize, Default)]
pub enum CsgOp {
    #[default]
    Union,
    Subtract,
    Intersect,
    SmoothUnion { k: f32 },
    SmoothSubtract { k: f32 },
}

impl SdfShape {
    /// Evaluate signed distance at local point `p`.
    pub fn distance(&self, p: Vec3) -> f32 {
        match *self {
            SdfShape::Sphere { radius } => p.length() - radius,
            SdfShape::Box { half_extents } => {
                let b = Vec3::from(half_extents);
                let q = p.abs() - b;
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            }
            SdfShape::RoundBox {
                half_extents,
                radius,
            } => {
                let b = Vec3::from(half_extents) - Vec3::splat(radius);
                let q = p.abs() - b.max(Vec3::ZERO);
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0) - radius
            }
            SdfShape::Cylinder {
                radius,
                half_height,
            } => {
                let d = Vec2::new(Vec2::new(p.x, p.z).length() - radius, p.y.abs() - half_height);
                d.x.max(d.y).min(0.0) + d.max(Vec2::ZERO).length()
            }
            SdfShape::Capsule {
                radius,
                half_height,
            } => {
                let py = p.y - p.y.clamp(-half_height, half_height);
                Vec3::new(p.x, py, p.z).length() - radius
            }
            SdfShape::Torus {
                major_radius,
                minor_radius,
            } => {
                let q = Vec2::new(Vec2::new(p.x, p.z).length() - major_radius, p.y);
                q.length() - minor_radius
            }
            SdfShape::Cone { radius, height } => {
                // Cone with base at y = -height/2 and apex at y = +height/2
                let q = Vec2::new(Vec2::new(p.x, p.z).length(), p.y - height * 0.5);
                let tip = Vec2::new(radius, -height);
                let t = (q.dot(tip) / tip.dot(tip)).clamp(0.0, 1.0);
                let a = q - tip * t;
                let b = q - Vec2::new(radius * (q.x / radius).clamp(0.0, 1.0), -height);
                let k = (-height).signum();
                let d = a.length_squared().min(b.length_squared());
                let s = (k * (q.x * tip.y - q.y * tip.x)).max(k * (q.y - (-height)));
                d.sqrt() * s.signum()
            }
            SdfShape::Ellipsoid { radii } => {
                let r = Vec3::from(radii).max(Vec3::splat(1e-4));
                let k0 = (p / r).length();
                let k1 = (p / (r * r)).length();
                if k1 < 1e-6 {
                    -r.x.min(r.y.min(r.z))
                } else {
                    k0 * (k0 - 1.0) / k1
                }
            }
        }
    }

    /// Conservative local AABB half-extents for bounding-box culling during baking.
    pub fn local_half_extents(&self) -> Vec3 {
        match *self {
            SdfShape::Sphere { radius } => Vec3::splat(radius),
            SdfShape::Box { half_extents } => Vec3::from(half_extents),
            SdfShape::RoundBox { half_extents, .. } => Vec3::from(half_extents),
            SdfShape::Cylinder {
                radius,
                half_height,
            } => Vec3::new(radius, half_height, radius),
            SdfShape::Capsule {
                radius,
                half_height,
            } => Vec3::new(radius, half_height + radius, radius),
            SdfShape::Torus {
                major_radius,
                minor_radius,
            } => Vec3::new(
                major_radius + minor_radius,
                minor_radius,
                major_radius + minor_radius,
            ),
            SdfShape::Cone { radius, height } => Vec3::new(radius, height * 0.5, radius),
            SdfShape::Ellipsoid { radii } => Vec3::from(radii),
        }
    }
}

/// Smooth polynomial minimum (IQ's smin).
#[inline]
pub fn smooth_min(a: f32, b: f32, k: f32) -> (f32, f32) {
    if k <= 1e-5 {
        return if a < b { (a, 0.0) } else { (b, 1.0) };
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    let d = b * (1.0 - h) + a * h - k * h * (1.0 - h);
    (d, 1.0 - h)
}

/// Smooth polynomial subtraction of `b` from `a`.
#[inline]
pub fn smooth_sub(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-5 {
        return a.max(-b);
    }
    let h = (0.5 - 0.5 * (a + b) / k).clamp(0.0, 1.0);
    a * (1.0 - h) + (-b) * h + k * h * (1.0 - h)
}

/// Transform world point into solid local space (translation, Euler deg XYZ, uniform/non-uniform scale).
#[inline]
pub fn world_to_local(p: Vec3, pos: Vec3, rot_deg: [f32; 3], scale: [f32; 3]) -> (Vec3, f32) {
    let q = Quat::from_euler(
        EulerRot::YXZ,
        rot_deg[1].to_radians(),
        rot_deg[0].to_radians(),
        rot_deg[2].to_radians(),
    );
    let local = q.inverse() * (p - pos);
    let s = Vec3::from(scale).max(Vec3::splat(1e-4));
    let min_scale = s.x.min(s.y.min(s.z));
    (local / s, min_scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_sdf_and_gradient() {
        let s = SdfShape::Sphere { radius: 1.5 };
        assert!((s.distance(Vec3::new(1.5, 0.0, 0.0))).abs() < 1e-5);
        assert!((s.distance(Vec3::ZERO) + 1.5).abs() < 1e-5);

        let p = Vec3::new(1.0, 1.0, 1.0).normalize() * 1.5;
        let eps = 1e-3;
        let grad = Vec3::new(
            s.distance(p + Vec3::X * eps) - s.distance(p - Vec3::X * eps),
            s.distance(p + Vec3::Y * eps) - s.distance(p - Vec3::Y * eps),
            s.distance(p + Vec3::Z * eps) - s.distance(p - Vec3::Z * eps),
        )
        .normalize();
        assert!((grad - p.normalize()).length() < 1e-3);
    }

    #[test]
    fn box_sdf_boundaries() {
        let b = SdfShape::Box {
            half_extents: [1.0, 2.0, 3.0],
        };
        assert!((b.distance(Vec3::new(1.0, 0.0, 0.0))).abs() < 1e-5);
        assert!((b.distance(Vec3::ZERO) + 1.0).abs() < 1e-5);
        assert!((b.distance(Vec3::new(2.0, 0.0, 0.0)) - 1.0).abs() < 1e-5);
    }
}
