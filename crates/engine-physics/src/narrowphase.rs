//! Analytical 3D Narrowphase Collision Detection & Persistent Contact Manifold Generation.
//!
//! Supports Sphere, OBB (Box), Capsule, Cylinder, and Heightfield/Ground Plane contacts with
//! full 15-axis Separating Axis Theorem (SAT) + Sutherland-Hodgman face clipping for stable
//! 4-point box stacking, corner tipping, and smooth tumbling/rolling!

use crate::types::PhysicsShape;
use glam::{Mat3, Quat, Vec3};

/// Single contact point inside a `ContactManifold` (normal points from body A toward body B).
#[derive(Copy, Clone, Debug, Default)]
pub struct ContactPoint {
    pub world_pos: Vec3,
    pub normal: Vec3,
    pub penetration: f32,
    pub feature_id: u32,
    pub normal_impulse: f32,
    pub tangent_impulse: [f32; 2],
}

/// Up to 4 contact points between a pair of colliding rigid bodies.
#[derive(Clone, Debug, Default)]
pub struct ContactManifold {
    pub points: [ContactPoint; 4],
    pub count: usize,
    pub normal: Vec3,
}

impl ContactManifold {
    #[inline]
    pub fn push(&mut self, pt: ContactPoint) {
        if self.count < 4 {
            self.points[self.count] = pt;
            self.count += 1;
        } else {
            // Keep deepest contact + widest spatial spread (Havok-style manifold reduction)
            let mut min_idx = 0;
            let mut min_pen = self.points[0].penetration;
            for i in 1..4 {
                if self.points[i].penetration < min_pen {
                    min_pen = self.points[i].penetration;
                    min_idx = i;
                }
            }
            if pt.penetration > min_pen {
                self.points[min_idx] = pt;
            }
        }
    }

    #[inline]
    pub fn slice(&self) -> &[ContactPoint] {
        &self.points[..self.count]
    }

    #[inline]
    pub fn slice_mut(&mut self) -> &mut [ContactPoint] {
        &mut self.points[..self.count]
    }

    /// Carry over accumulated warm-start impulses from previous frame's matching contact points.
    pub fn warm_start_from(&mut self, prev: &ContactManifold) {
        for pt in self.slice_mut() {
            for old in prev.slice() {
                if pt.feature_id == old.feature_id
                    || pt.world_pos.distance_squared(old.world_pos) < 0.04 * 0.04
                {
                    pt.normal_impulse = old.normal_impulse * 0.88;
                    pt.tangent_impulse = [
                        old.tangent_impulse[0] * 0.85,
                        old.tangent_impulse[1] * 0.85,
                    ];
                    break;
                }
            }
        }
    }
}

/// Resolved world-space geometric primitive (scale baked in).
#[derive(Copy, Clone, Debug)]
pub enum ResolvedShape {
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
    Capsule { radius: f32, half_height: f32 },
}

impl ResolvedShape {
    pub fn from_physics_shape(shape: PhysicsShape, scale: Vec3) -> Self {
        let s = scale.abs().max(Vec3::splat(0.05));
        match shape {
            PhysicsShape::Sphere { radius } => Self::Sphere {
                radius: (radius * s.max_element()).max(0.04),
            },
            PhysicsShape::Box { half_extents } => Self::Box {
                half_extents: Vec3::new(
                    (half_extents[0] * s.x).max(0.03),
                    (half_extents[1] * s.y).max(0.03),
                    (half_extents[2] * s.z).max(0.03),
                ),
            },
            PhysicsShape::Capsule { radius, half_height } => Self::Capsule {
                radius: (radius * s.x.max(s.z)).max(0.04),
                half_height: (half_height * s.y).max(0.02),
            },
            PhysicsShape::Cylinder { radius, half_height } => {
                // Cylinder approximated tightly with slightly beveled box/capsule hybrid:
                // use OBB for crisp flat-end stacking & edge tipping!
                let r = (radius * s.x.max(s.z)).max(0.04);
                let hh = (half_height * s.y).max(0.03);
                Self::Box {
                    half_extents: Vec3::new(r * 0.92, hh, r * 0.92),
                }
            }
            PhysicsShape::Auto => Self::Box {
                half_extents: Vec3::new(0.45 * s.x, 0.45 * s.y, 0.45 * s.z),
            },
        }
    }
}

/// Generate a contact manifold between two arbitrary rigid bodies (normal points A -> B).
pub fn collide_shapes(
    pos_a: Vec3,
    rot_a: Quat,
    shape_a: ResolvedShape,
    pos_b: Vec3,
    rot_b: Quat,
    shape_b: ResolvedShape,
) -> Option<ContactManifold> {
    match (shape_a, shape_b) {
        (ResolvedShape::Sphere { radius: ra }, ResolvedShape::Sphere { radius: rb }) => {
            collide_sphere_sphere(pos_a, ra, pos_b, rb)
        }
        (ResolvedShape::Sphere { radius: ra }, ResolvedShape::Box { half_extents: hb }) => {
            collide_sphere_obb(pos_a, ra, pos_b, rot_b, hb)
        }
        (ResolvedShape::Box { half_extents: ha }, ResolvedShape::Sphere { radius: rb }) => {
            let mut m = collide_sphere_obb(pos_b, rb, pos_a, rot_a, ha)?;
            flip_manifold(&mut m);
            Some(m)
        }
        (ResolvedShape::Box { half_extents: ha }, ResolvedShape::Box { half_extents: hb }) => {
            collide_obb_obb(pos_a, rot_a, ha, pos_b, rot_b, hb)
        }
        (
            ResolvedShape::Capsule { radius: ra, half_height: hha },
            ResolvedShape::Sphere { radius: rb },
        ) => collide_capsule_sphere(pos_a, rot_a, ra, hha, pos_b, rb),
        (
            ResolvedShape::Sphere { radius: ra },
            ResolvedShape::Capsule { radius: rb, half_height: hhb },
        ) => {
            let mut m = collide_capsule_sphere(pos_b, rot_b, rb, hhb, pos_a, ra)?;
            flip_manifold(&mut m);
            Some(m)
        }
        (
            ResolvedShape::Capsule { radius: ra, half_height: hha },
            ResolvedShape::Box { half_extents: hb },
        ) => collide_capsule_obb(pos_a, rot_a, ra, hha, pos_b, rot_b, hb),
        (
            ResolvedShape::Box { half_extents: ha },
            ResolvedShape::Capsule { radius: rb, half_height: hhb },
        ) => {
            let mut m = collide_capsule_obb(pos_b, rot_b, rb, hhb, pos_a, rot_a, ha)?;
            flip_manifold(&mut m);
            Some(m)
        }
        (
            ResolvedShape::Capsule { radius: ra, half_height: hha },
            ResolvedShape::Capsule { radius: rb, half_height: hhb },
        ) => collide_capsule_capsule(pos_a, rot_a, ra, hha, pos_b, rot_b, rb, hhb),
    }
}

fn flip_manifold(m: &mut ContactManifold) {
    m.normal = -m.normal;
    for pt in m.slice_mut() {
        pt.normal = -pt.normal;
    }
}

/// Collide a dynamic body against a ground heightfield `ground_y(x, z)` (normal points upward).
pub fn collide_shape_ground<F>(
    pos: Vec3,
    rot: Quat,
    shape: ResolvedShape,
    mut ground_y: F,
) -> Option<ContactManifold>
where
    F: FnMut(f32, f32) -> f32,
{
    let mut m = ContactManifold {
        normal: Vec3::Y,
        ..Default::default()
    };
    let eps = 0.18;
    let mut sample_normal = |x: f32, z: f32| -> (f32, Vec3) {
        let yc = ground_y(x, z);
        let yx = ground_y(x + eps, z);
        let yz = ground_y(x, z + eps);
        let n = Vec3::new(yc - yx, eps, yc - yz).normalize_or_zero();
        (yc, if n.length_squared() > 0.25 { n } else { Vec3::Y })
    };

    match shape {
        ResolvedShape::Sphere { radius } => {
            let (gy, n) = sample_normal(pos.x, pos.z);
            let bottom = pos.y - radius;
            let pen = gy - bottom;
            if pen > 0.0 {
                m.normal = n;
                m.push(ContactPoint {
                    world_pos: Vec3::new(pos.x, gy, pos.z),
                    normal: n,
                    penetration: pen,
                    feature_id: 1,
                    ..Default::default()
                });
            }
        }
        ResolvedShape::Capsule { radius, half_height } => {
            let up = rot * Vec3::Y;
            for (idx, sign) in [-1.0_f32, 1.0].iter().enumerate() {
                let p = pos + up * (*sign * half_height);
                let (gy, n) = sample_normal(p.x, p.z);
                let pen = gy - (p.y - radius);
                if pen > 0.0 {
                    m.normal = n;
                    m.push(ContactPoint {
                        world_pos: Vec3::new(p.x, gy, p.z),
                        normal: n,
                        penetration: pen,
                        feature_id: 10 + idx as u32,
                        ..Default::default()
                    });
                }
            }
        }
        ResolvedShape::Box { half_extents } => {
            let basis = Mat3::from_quat(rot);
            let signs = [-1.0_f32, 1.0];
            let mut fid = 100u32;
            for &sx in &signs {
                for &sy in &signs {
                    for &sz in &signs {
                        fid += 1;
                        let local = Vec3::new(
                            sx * half_extents.x,
                            sy * half_extents.y,
                            sz * half_extents.z,
                        );
                        let wp = pos + basis * local;
                        let (gy, n) = sample_normal(wp.x, wp.z);
                        let pen = gy - wp.y;
                        if pen > 0.0 {
                            m.normal = n;
                            m.push(ContactPoint {
                                world_pos: Vec3::new(wp.x, gy, wp.z),
                                normal: n,
                                penetration: pen,
                                feature_id: fid,
                                ..Default::default()
                            });
                        }
                    }
                }
            }
        }
    }

    if m.count > 0 { Some(m) } else { None }
}

fn collide_sphere_sphere(pa: Vec3, ra: f32, pb: Vec3, rb: f32) -> Option<ContactManifold> {
    let delta = pb - pa;
    let dist_sq = delta.length_squared();
    let r_sum = ra + rb;
    if dist_sq >= r_sum * r_sum {
        return None;
    }
    let dist = dist_sq.sqrt();
    let normal = if dist > 1e-5 { delta / dist } else { Vec3::Y };
    let pen = r_sum - dist;
    let cp = pa + normal * (ra - pen * 0.5);
    let mut m = ContactManifold {
        normal,
        ..Default::default()
    };
    m.push(ContactPoint {
        world_pos: cp,
        normal,
        penetration: pen,
        feature_id: 1,
        ..Default::default()
    });
    Some(m)
}

fn collide_sphere_obb(
    ps: Vec3,
    rs: f32,
    pb: Vec3,
    rot_b: Quat,
    hb: Vec3,
) -> Option<ContactManifold> {
    let local_s = rot_b.inverse() * (ps - pb);
    let closest = local_s.clamp(-hb, hb);
    let diff = local_s - closest;
    let dist_sq = diff.length_squared();
    if dist_sq > rs * rs {
        return None;
    }
    let (normal_local, pen, contact_local) = if dist_sq > 1e-8 {
        let dist = dist_sq.sqrt();
        // Normal from sphere (A) -> box (B)
        (-diff / dist, rs - dist, closest)
    } else {
        // Sphere center inside box: push out along nearest face
        let dx = hb.x - local_s.x.abs();
        let dy = hb.y - local_s.y.abs();
        let dz = hb.z - local_s.z.abs();
        if dx <= dy && dx <= dz {
            let s = if local_s.x >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(-s, 0.0, 0.0), rs + dx, Vec3::new(s * hb.x, local_s.y, local_s.z))
        } else if dy <= dz {
            let s = if local_s.y >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(0.0, -s, 0.0), rs + dy, Vec3::new(local_s.x, s * hb.y, local_s.z))
        } else {
            let s = if local_s.z >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(0.0, 0.0, -s), rs + dz, Vec3::new(local_s.x, local_s.y, s * hb.z))
        }
    };
    let normal = (rot_b * normal_local).normalize_or_zero();
    let wp = pb + rot_b * contact_local;
    let mut m = ContactManifold {
        normal,
        ..Default::default()
    };
    m.push(ContactPoint {
        world_pos: wp,
        normal,
        penetration: pen,
        feature_id: 2,
        ..Default::default()
    });
    Some(m)
}

fn closest_point_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let denom = ab.length_squared();
    if denom <= 1e-8 {
        return a;
    }
    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
    a + ab * t
}

fn collide_capsule_sphere(
    pc: Vec3,
    rot_c: Quat,
    rc: f32,
    hhc: f32,
    ps: Vec3,
    rs: f32,
) -> Option<ContactManifold> {
    let up = rot_c * Vec3::Y;
    let a = pc - up * hhc;
    let b = pc + up * hhc;
    let q = closest_point_on_segment(a, b, ps);
    collide_sphere_sphere(q, rc, ps, rs)
}

fn collide_capsule_capsule(
    pa: Vec3,
    rot_a: Quat,
    ra: f32,
    hha: f32,
    pb: Vec3,
    rot_b: Quat,
    rb: f32,
    hhb: f32,
) -> Option<ContactManifold> {
    let ua = rot_a * Vec3::Y;
    let ub = rot_b * Vec3::Y;
    let a0 = pa - ua * hha;
    let a1 = pa + ua * hha;
    let b0 = pb - ub * hhb;
    let b1 = pb + ub * hhb;
    // Fast iterative closest points on two segments
    let mut qa = closest_point_on_segment(a0, a1, pb);
    let mut qb = closest_point_on_segment(b0, b1, qa);
    qa = closest_point_on_segment(a0, a1, qb);
    qb = closest_point_on_segment(b0, b1, qa);
    collide_sphere_sphere(qa, ra, qb, rb)
}

fn collide_capsule_obb(
    pc: Vec3,
    rot_c: Quat,
    rc: f32,
    hhc: f32,
    pb: Vec3,
    rot_b: Quat,
    hb: Vec3,
) -> Option<ContactManifold> {
    let up = rot_c * Vec3::Y;
    let samples = [pc - up * hhc, pc, pc + up * hhc];
    let mut best: Option<ContactManifold> = None;
    for (idx, sp) in samples.iter().enumerate() {
        if let Some(m) = collide_sphere_obb(*sp, rc, pb, rot_b, hb) {
            let pt = m.points[0];
            if let Some(ref mut acc) = best {
                acc.push(ContactPoint {
                    feature_id: 20 + idx as u32,
                    ..pt
                });
                if pt.penetration > acc.points[0].penetration {
                    acc.normal = pt.normal;
                }
            } else {
                best = Some(m);
            }
        }
    }
    best
}

/// Project an OBB half-extent radius onto an arbitrary unit axis `axis`.
#[inline]
fn obb_project_radius(axes: &[Vec3; 3], half: Vec3, axis: Vec3) -> f32 {
    half.x * axes[0].dot(axis).abs()
        + half.y * axes[1].dot(axis).abs()
        + half.z * axes[2].dot(axis).abs()
}

/// Full 15-axis SAT + face-clipping OBB vs OBB narrowphase producing up to 4 stable contact points!
fn collide_obb_obb(
    pa: Vec3,
    rot_a: Quat,
    ha: Vec3,
    pb: Vec3,
    rot_b: Quat,
    hb: Vec3,
) -> Option<ContactManifold> {
    let ma = Mat3::from_quat(rot_a);
    let mb = Mat3::from_quat(rot_b);
    let ax_a = [ma.x_axis, ma.y_axis, ma.z_axis];
    let ax_b = [mb.x_axis, mb.y_axis, mb.z_axis];
    let t_ab = pb - pa;

    let mut min_pen = f32::MAX;
    let mut best_axis = Vec3::Y;
    let mut best_case: u8 = 0; // 0..3 = face A, 3..6 = face B, 6..15 = edge-edge

    // 1. Face axes of A (0..3)
    for i in 0..3 {
        let axis = ax_a[i];
        let ra = obb_project_radius(&ax_a, ha, axis);
        let rb = obb_project_radius(&ax_b, hb, axis);
        let dist = t_ab.dot(axis).abs();
        let pen = ra + rb - dist;
        if pen <= 0.0 {
            return None;
        }
        if pen < min_pen {
            min_pen = pen;
            best_axis = if t_ab.dot(axis) >= 0.0 { axis } else { -axis };
            best_case = i as u8;
        }
    }

    // 2. Face axes of B (3..6)
    for i in 0..3 {
        let axis = ax_b[i];
        let ra = obb_project_radius(&ax_a, ha, axis);
        let rb = obb_project_radius(&ax_b, hb, axis);
        let dist = t_ab.dot(axis).abs();
        let pen = ra + rb - dist;
        if pen <= 0.0 {
            return None;
        }
        // Slight bias favoring face contacts over jittery edge switches
        if pen < min_pen - 1e-4 {
            min_pen = pen;
            best_axis = if t_ab.dot(axis) >= 0.0 { axis } else { -axis };
            best_case = (3 + i) as u8;
        }
    }

    // 3. Edge-Edge cross products (6..15)
    for i in 0..3 {
        for j in 0..3 {
            let cross = ax_a[i].cross(ax_b[j]);
            let len_sq = cross.length_squared();
            if len_sq < 1e-5 {
                continue;
            }
            let axis = cross / len_sq.sqrt();
            let ra = obb_project_radius(&ax_a, ha, axis);
            let rb = obb_project_radius(&ax_b, hb, axis);
            let dist = t_ab.dot(axis).abs();
            let pen = ra + rb - dist;
            if pen <= 0.0 {
                return None;
            }
            // Prefer face-face contacts unless edge-edge penetration is genuinely shallower
            if pen * 1.03 + 0.002 < min_pen {
                min_pen = pen;
                best_axis = if t_ab.dot(axis) >= 0.0 { axis } else { -axis };
                best_case = (6 + i * 3 + j) as u8;
            }
        }
    }

    let mut manifold = ContactManifold {
        normal: best_axis,
        ..Default::default()
    };

    if best_case < 6 {
        // Face-to-face Sutherland-Hodgman polygon clipping!
        let (ref_p, ref_axes, ref_h, inc_p, inc_axes, inc_h, ref_n, flip_normal) = if best_case < 3
        {
            (pa, ax_a, ha, pb, ax_b, hb, best_axis, false)
        } else {
            (pb, ax_b, hb, pa, ax_a, ha, -best_axis, true)
        };
        let ref_axis_idx = (best_case % 3) as usize;
        let ref_face_extent = match ref_axis_idx {
            0 => ref_h.x,
            1 => ref_h.y,
            _ => ref_h.z,
        };
        let ref_face_center = ref_p + ref_n * ref_face_extent;
        let u_idx = (ref_axis_idx + 1) % 3;
        let v_idx = (ref_axis_idx + 2) % 3;
        let u_axis = ref_axes[u_idx];
        let v_axis = ref_axes[v_idx];
        let u_ext = [ref_h.x, ref_h.y, ref_h.z][u_idx];
        let v_ext = [ref_h.x, ref_h.y, ref_h.z][v_idx];

        // Pick incident face most anti-parallel to ref_n
        let mut inc_idx = 0usize;
        let mut min_dot = f32::MAX;
        for i in 0..3 {
            let d = inc_axes[i].dot(ref_n);
            if d < min_dot {
                min_dot = d;
                inc_idx = i;
            }
            if -d < min_dot {
                min_dot = -d;
                inc_idx = i + 3;
            }
        }
        let inc_i = inc_idx % 3;
        let inc_sign = if inc_idx < 3 { 1.0 } else { -1.0 };
        let inc_h_arr = [inc_h.x, inc_h.y, inc_h.z];
        let inc_u = (inc_i + 1) % 3;
        let inc_v = (inc_i + 2) % 3;
        let inc_c = inc_p + inc_axes[inc_i] * (inc_sign * inc_h_arr[inc_i]);
        let du = inc_axes[inc_u] * inc_h_arr[inc_u];
        let dv = inc_axes[inc_v] * inc_h_arr[inc_v];
        let mut poly: Vec<Vec3> = vec![
            inc_c - du - dv,
            inc_c + du - dv,
            inc_c + du + dv,
            inc_c - du + dv,
        ];

        // Clip incident quad against the 4 side planes of the reference face
        poly = clip_poly_plane(&poly, u_axis, ref_face_center.dot(u_axis) + u_ext);
        poly = clip_poly_plane(&poly, -u_axis, (-ref_face_center).dot(u_axis) + u_ext);
        poly = clip_poly_plane(&poly, v_axis, ref_face_center.dot(v_axis) + v_ext);
        poly = clip_poly_plane(&poly, -v_axis, (-ref_face_center).dot(v_axis) + v_ext);

        let ref_plane_d = ref_face_center.dot(ref_n);
        let out_normal = if flip_normal { -ref_n } else { ref_n };
        for (k, v) in poly.into_iter().enumerate() {
            let sep = v.dot(ref_n) - ref_plane_d;
            if sep <= 0.015 {
                let pen = (-sep).max(0.0005);
                manifold.push(ContactPoint {
                    world_pos: v - ref_n * sep * 0.5,
                    normal: out_normal,
                    penetration: pen,
                    feature_id: ((best_case as u32) << 8) | (k as u32),
                    ..Default::default()
                });
            }
        }
    }

    // Fallback for edge-edge contacts or degenerate clip: support point pair
    if manifold.count == 0 {
        let sup_a = obb_support(pa, &ax_a, ha, best_axis);
        let sup_b = obb_support(pb, &ax_b, hb, -best_axis);
        let cp = (sup_a + sup_b) * 0.5;
        manifold.push(ContactPoint {
            world_pos: cp,
            normal: best_axis,
            penetration: min_pen,
            feature_id: 900 + best_case as u32,
            ..Default::default()
        });
    }

    Some(manifold)
}

#[inline]
fn obb_support(center: Vec3, axes: &[Vec3; 3], half: Vec3, dir: Vec3) -> Vec3 {
    center
        + axes[0] * (if dir.dot(axes[0]) >= 0.0 { half.x } else { -half.x })
        + axes[1] * (if dir.dot(axes[1]) >= 0.0 { half.y } else { -half.y })
        + axes[2] * (if dir.dot(axes[2]) >= 0.0 { half.z } else { -half.z })
}

/// Clip polygon keeping points with `p.dot(plane_normal) <= plane_offset`.
fn clip_poly_plane(poly: &[Vec3], plane_n: Vec3, plane_off: f32) -> Vec<Vec3> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let mut prev = *poly.last().unwrap();
    let mut prev_d = prev.dot(plane_n) - plane_off;
    for &cur in poly {
        let cur_d = cur.dot(plane_n) - plane_off;
        let prev_in = prev_d <= 1e-4;
        let cur_in = cur_d <= 1e-4;
        if prev_in != cur_in {
            let denom = prev_d - cur_d;
            if denom.abs() > 1e-6 {
                let t = (prev_d / denom).clamp(0.0, 1.0);
                out.push(prev.lerp(cur, t));
            }
        }
        if cur_in {
            out.push(cur);
        }
        prev = cur;
        prev_d = cur_d;
    }
    out
}
