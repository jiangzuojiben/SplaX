//! 3D parametric spline families (Polyline, Catmull-Rom, Cubic Bezier) compiled into
//! uniform arc-length LUTs with Parallel Transport (Rotation Minimizing) frames.

use crate::curve1d::{clean_clamp, clean_f32};
use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

pub const MAX_SPLINE_POINTS: usize = 512;
pub const MAX_LUT_SAMPLES: usize = 4096;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CurveKind {
    Polyline,
    #[default]
    CatmullRom,
    CubicBezier,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FrameMode {
    #[default]
    ParallelTransport,
    FixedUp,
    Frenet,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TangentMode {
    #[default]
    Auto,
    Aligned,
    Broken,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ControlPoint {
    pub pos: [f32; 3],
    /// Relative incoming Bezier tangent offset (used when `CurveKind::CubicBezier`).
    #[serde(default)]
    pub handle_in: [f32; 3],
    /// Relative outgoing Bezier tangent offset (used when `CurveKind::CubicBezier`).
    #[serde(default)]
    pub handle_out: [f32; 3],
    /// Cross-section radius (SDF sweep / vine / rope / pipe).
    #[serde(default = "default_radius")]
    pub radius: f32,
    /// Horizontal width (Terrain road/river or ribbon bridge half-width).
    #[serde(default = "default_width")]
    pub width: f32,
    /// Local roll/bank angle in degrees around the spline tangent.
    #[serde(default)]
    pub bank_deg: f32,
    #[serde(default)]
    pub tangent_mode: TangentMode,
}

fn default_radius() -> f32 {
    0.25
}
fn default_width() -> f32 {
    1.5
}

impl Default for ControlPoint {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            handle_in: [-0.5, 0.0, 0.0],
            handle_out: [0.5, 0.0, 0.0],
            radius: default_radius(),
            width: default_width(),
            bank_deg: 0.0,
            tangent_mode: TangentMode::Auto,
        }
    }
}

impl ControlPoint {
    pub fn at(pos: [f32; 3]) -> Self {
        Self {
            pos,
            ..Default::default()
        }
    }

    pub fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    pub fn with_width(mut self, width: f32) -> Self {
        self.width = width;
        self
    }

    pub fn with_bank(mut self, bank_deg: f32) -> Self {
        self.bank_deg = bank_deg;
        self
    }

    pub fn sanitize(&mut self) {
        for i in 0..3 {
            self.pos[i] = clean_f32(self.pos[i], 0.0);
            self.handle_in[i] = clean_f32(self.handle_in[i], 0.0);
            self.handle_out[i] = clean_f32(self.handle_out[i], 0.0);
        }
        self.radius = clean_clamp(self.radius, 0.01, 50.0, 0.25);
        self.width = clean_clamp(self.width, 0.05, 100.0, 1.5);
        self.bank_deg = clean_clamp(self.bank_deg, -720.0, 720.0, 0.0);
    }
}

/// Evaluated point & orthonormal frame along a 3D spline.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SplineSample {
    pub distance: f32,
    pub t: f32,
    pub pos: [f32; 3],
    pub tangent: [f32; 3],
    pub normal: [f32; 3],
    pub binormal: [f32; 3],
    pub radius: f32,
    pub width: f32,
    pub bank_deg: f32,
}

impl SplineSample {
    pub fn pos_vec(&self) -> Vec3 {
        Vec3::from(self.pos)
    }
    pub fn tangent_vec(&self) -> Vec3 {
        Vec3::from(self.tangent)
    }
    pub fn normal_vec(&self) -> Vec3 {
        Vec3::from(self.normal)
    }
    pub fn binormal_vec(&self) -> Vec3 {
        Vec3::from(self.binormal)
    }

    /// Orientation quaternion whose `-Z` forward aligns with `tangent` (engine standard)
    /// and `+Y` aligns with `normal`.
    pub fn rotation_quat(&self) -> Quat {
        let fwd = self.tangent_vec().normalize_or_zero();
        let up = self.normal_vec().normalize_or_zero();
        if fwd.length_squared() < 1e-6 || up.length_squared() < 1e-6 {
            return Quat::IDENTITY;
        }
        let right = fwd.cross(up).normalize_or_zero();
        let right = if right.length_squared() > 1e-6 {
            right
        } else {
            Vec3::X
        };
        let ortho_up = right.cross(fwd).normalize_or_zero();
        let m = Mat3::from_cols(right, ortho_up, -fwd);
        Quat::from_mat3(&m).normalize()
    }

    pub fn euler_deg(&self) -> [f32; 3] {
        let (rx, ry, rz) = self.rotation_quat().to_euler(EulerRot::XYZ);
        [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
    }

    pub fn transform_world(&self, world: Mat4) -> Self {
        if !world.is_finite() {
            return *self;
        }
        let p = world.transform_point3(self.pos_vec());
        let t = world.transform_vector3(self.tangent_vec()).normalize_or_zero();
        let b = world.transform_vector3(self.binormal_vec()).normalize_or_zero();
        let t = if t.length_squared() > 1e-6 { t } else { Vec3::Z };
        let b = if b.length_squared() > 1e-6 {
            b
        } else {
            any_perp(t)
        };
        let n = t.cross(b).normalize_or_zero();
        let b = n.cross(t).normalize_or_zero();
        let scale_max = world.x_axis.truncate().length()
            .max(world.y_axis.truncate().length())
            .max(world.z_axis.truncate().length())
            .max(1e-4);
        Self {
            distance: self.distance * scale_max,
            t: self.t,
            pos: p.to_array(),
            tangent: t.to_array(),
            normal: n.to_array(),
            binormal: b.to_array(),
            radius: self.radius * scale_max,
            width: self.width * scale_max,
            bank_deg: self.bank_deg,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClosestPointResult {
    pub pos: [f32; 3],
    pub distance: f32,
    pub t: f32,
    pub dist_sq: f32,
    pub sample: SplineSample,
}

#[derive(Clone, Debug)]
pub struct LutSegmentAabb {
    pub start_idx: usize,
    pub end_idx: usize,
    pub min: Vec3,
    pub max: Vec3,
    pub max_radius: f32,
}

/// Compiled arc-length lookup table with precomputed Parallel Transport frames and coarse segment AABBs.
#[derive(Clone, Debug)]
pub struct ArcLengthLut {
    pub samples: Vec<SplineSample>,
    pub total_length: f32,
    pub closed: bool,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub max_radius: f32,
    pub max_width: f32,
    pub segment_aabbs: Vec<LutSegmentAabb>,
}

impl ArcLengthLut {
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn sample_by_distance(&self, dist: f32) -> SplineSample {
        if self.samples.is_empty() {
            return SplineSample {
                distance: 0.0,
                t: 0.0,
                pos: [0.0; 3],
                tangent: [0.0, 0.0, 1.0],
                normal: [0.0, 1.0, 0.0],
                binormal: [1.0, 0.0, 0.0],
                radius: 0.25,
                width: 1.5,
                bank_deg: 0.0,
            };
        }
        if self.samples.len() == 1 || self.total_length <= 1e-6 {
            return self.samples[0];
        }
        let mut s = clean_f32(dist, 0.0);
        if self.closed {
            s = s.rem_euclid(self.total_length);
        } else {
            s = s.clamp(0.0, self.total_length);
        }
        let idx = self
            .samples
            .partition_point(|sp| sp.distance <= s)
            .saturating_sub(1)
            .min(self.samples.len() - 2);
        let a = &self.samples[idx];
        let b = &self.samples[idx + 1];
        let seg_len = (b.distance - a.distance).max(1e-6);
        let u = ((s - a.distance) / seg_len).clamp(0.0, 1.0);
        lerp_sample(a, b, u)
    }

    pub fn sample_normalized(&self, t: f32) -> SplineSample {
        let t = clean_f32(t, 0.0);
        let u = if self.closed {
            t.rem_euclid(1.0)
        } else {
            t.clamp(0.0, 1.0)
        };
        self.sample_by_distance(u * self.total_length)
    }

    pub fn resample_uniform(&self, step: f32) -> Vec<SplineSample> {
        if self.samples.is_empty() {
            return Vec::new();
        }
        if self.total_length <= 1e-5 {
            return vec![self.samples[0]];
        }
        let step = clean_clamp(step, 0.02, 100.0, 0.25);
        let count = ((self.total_length / step).ceil() as usize).clamp(2, MAX_LUT_SAMPLES);
        let denom = if self.closed { count } else { count - 1 };
        (0..count)
            .map(|i| {
                let d = (i as f32 / denom as f32) * self.total_length;
                self.sample_by_distance(d)
            })
            .collect()
    }

    pub fn closest_point(&self, query: Vec3) -> ClosestPointResult {
        if self.samples.is_empty() {
            let sp = self.sample_by_distance(0.0);
            return ClosestPointResult {
                pos: sp.pos,
                distance: 0.0,
                t: 0.0,
                dist_sq: query.length_squared(),
                sample: sp,
            };
        }
        if self.samples.len() == 1 {
            let sp = self.samples[0];
            return ClosestPointResult {
                pos: sp.pos,
                distance: 0.0,
                t: 0.0,
                dist_sq: (query - sp.pos_vec()).length_squared(),
                sample: sp,
            };
        }

        let q = Vec3::new(
            clean_f32(query.x, 0.0),
            clean_f32(query.y, 0.0),
            clean_f32(query.z, 0.0),
        );
        let mut best_d2 = f32::INFINITY;
        let mut best_idx = 0usize;
        let mut best_u = 0.0f32;

        // Coarse AABB chunk culling
        for chunk in &self.segment_aabbs {
            let clamped = q.clamp(chunk.min, chunk.max);
            let box_d2 = (q - clamped).length_squared();
            if box_d2 > best_d2 {
                continue;
            }
            for i in chunk.start_idx..chunk.end_idx {
                let p0 = self.samples[i].pos_vec();
                let p1 = self.samples[i + 1].pos_vec();
                let ab = p1 - p0;
                let ab2 = ab.length_squared();
                let u = if ab2 > 1e-10 {
                    ((q - p0).dot(ab) / ab2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let proj = p0 + ab * u;
                let d2 = (q - proj).length_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = i;
                    best_u = u;
                }
            }
        }

        let sp = lerp_sample(&self.samples[best_idx], &self.samples[best_idx + 1], best_u);
        ClosestPointResult {
            pos: sp.pos,
            distance: sp.distance,
            t: sp.t,
            dist_sq: best_d2,
            sample: sp,
        }
    }
}

/// Authored 3D parametric spline definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Spline3D {
    #[serde(default)]
    pub kind: CurveKind,
    #[serde(default)]
    pub closed: bool,
    #[serde(default)]
    pub frame_mode: FrameMode,
    #[serde(default = "default_res_per_seg")]
    pub resolution_per_seg: u16,
    #[serde(default = "default_spline_points")]
    pub points: Vec<ControlPoint>,
}

fn default_res_per_seg() -> u16 {
    16
}

fn default_spline_points() -> Vec<ControlPoint> {
    vec![
        ControlPoint::at([-2.0, 0.0, 0.0]),
        ControlPoint::at([0.0, 0.8, 0.8]),
        ControlPoint::at([2.0, 0.0, 0.0]),
    ]
}

impl Default for Spline3D {
    fn default() -> Self {
        Self {
            kind: CurveKind::CatmullRom,
            closed: false,
            frame_mode: FrameMode::ParallelTransport,
            resolution_per_seg: default_res_per_seg(),
            points: default_spline_points(),
        }
    }
}

impl Spline3D {
    pub fn from_points(kind: CurveKind, closed: bool, pts: impl IntoIterator<Item = [f32; 3]>) -> Self {
        let mut s = Self {
            kind,
            closed,
            frame_mode: FrameMode::ParallelTransport,
            resolution_per_seg: default_res_per_seg(),
            points: pts.into_iter().map(ControlPoint::at).collect(),
        };
        s.sanitize();
        s
    }

    pub fn circle_xz(radius: f32, y: f32, count: usize) -> Self {
        let n = count.clamp(4, 64);
        let r = clean_clamp(radius, 0.2, 200.0, 3.0);
        let pts = (0..n).map(|i| {
            let a = (i as f32 / n as f32) * std::f32::consts::TAU;
            [a.cos() * r, y, a.sin() * r]
        });
        Self::from_points(CurveKind::CatmullRom, true, pts)
    }

    pub fn sanitize(&mut self) {
        if self.points.len() > MAX_SPLINE_POINTS {
            self.points.truncate(MAX_SPLINE_POINTS);
        }
        for p in &mut self.points {
            p.sanitize();
        }
        self.resolution_per_seg = self.resolution_per_seg.clamp(2, 64);
        // Recompute auto handles for CubicBezier when TangentMode::Auto
        if self.kind == CurveKind::CubicBezier && self.points.len() >= 2 {
            let n = self.points.len();
            let positions: Vec<Vec3> = self.points.iter().map(|p| Vec3::from(p.pos)).collect();
            for i in 0..n {
                if self.points[i].tangent_mode == TangentMode::Auto {
                    let prev = if i > 0 {
                        positions[i - 1]
                    } else if self.closed {
                        positions[n - 1]
                    } else {
                        positions[i]
                    };
                    let next = if i + 1 < n {
                        positions[i + 1]
                    } else if self.closed {
                        positions[0]
                    } else {
                        positions[i]
                    };
                    let tan = (next - prev) * (1.0 / 6.0);
                    self.points[i].handle_out = tan.to_array();
                    self.points[i].handle_in = (-tan).to_array();
                } else if self.points[i].tangent_mode == TangentMode::Aligned {
                    let hout = Vec3::from(self.points[i].handle_out);
                    let hin_len = Vec3::from(self.points[i].handle_in).length();
                    if hout.length_squared() > 1e-8 && hin_len > 1e-8 {
                        self.points[i].handle_in = (-hout.normalize() * hin_len).to_array();
                    }
                }
            }
        }
    }

    pub fn content_hash(&self) -> u64 {
        let mut h = DefaultHasher::new();
        (self.kind as u8).hash(&mut h);
        self.closed.hash(&mut h);
        (self.frame_mode as u8).hash(&mut h);
        self.resolution_per_seg.hash(&mut h);
        self.points.len().hash(&mut h);
        for p in &self.points {
            for v in p.pos.iter().chain(&p.handle_in).chain(&p.handle_out) {
                v.to_bits().hash(&mut h);
            }
            p.radius.to_bits().hash(&mut h);
            p.width.to_bits().hash(&mut h);
            p.bank_deg.to_bits().hash(&mut h);
        }
        h.finish()
    }

    pub fn segment_count(&self) -> usize {
        let n = self.points.len();
        if n < 2 {
            0
        } else if self.closed {
            n
        } else {
            n - 1
        }
    }

    /// Compile the spline into an arc-length LUT with Parallel Transport frames & segment AABBs.
    pub fn build_lut(&self) -> ArcLengthLut {
        let mut copy = self.clone();
        copy.sanitize();
        let n = copy.points.len();
        if n == 0 {
            return ArcLengthLut {
                samples: Vec::new(),
                total_length: 0.0,
                closed: false,
                bounds_min: Vec3::ZERO,
                bounds_max: Vec3::ZERO,
                max_radius: 0.25,
                max_width: 1.5,
                segment_aabbs: Vec::new(),
            };
        }
        if n == 1 {
            let p = &copy.points[0];
            let pv = Vec3::from(p.pos);
            let sp = SplineSample {
                distance: 0.0,
                t: 0.0,
                pos: p.pos,
                tangent: [0.0, 0.0, 1.0],
                normal: [0.0, 1.0, 0.0],
                binormal: [1.0, 0.0, 0.0],
                radius: p.radius,
                width: p.width,
                bank_deg: p.bank_deg,
            };
            return ArcLengthLut {
                samples: vec![sp],
                total_length: 0.0,
                closed: false,
                bounds_min: pv - Vec3::splat(p.radius),
                bounds_max: pv + Vec3::splat(p.radius),
                max_radius: p.radius,
                max_width: p.width,
                segment_aabbs: Vec::new(),
            };
        }

        let segs = copy.segment_count();
        let max_per_seg = (MAX_LUT_SAMPLES / segs.max(1)).clamp(2, 64);
        let steps = (copy.resolution_per_seg as usize).min(max_per_seg).max(2);
        let total_pts = segs * steps + 1;

        let mut raw_pos = Vec::with_capacity(total_pts);
        let mut raw_tan = Vec::with_capacity(total_pts);
        let mut raw_rad = Vec::with_capacity(total_pts);
        let mut raw_wid = Vec::with_capacity(total_pts);
        let mut raw_bank = Vec::with_capacity(total_pts);

        for seg in 0..segs {
            let i1 = seg;
            let i2 = (seg + 1) % n;
            let i0 = if seg == 0 {
                if copy.closed { n - 1 } else { 0 }
            } else {
                seg - 1
            };
            let i3 = if seg + 2 < n {
                seg + 2
            } else if copy.closed {
                (seg + 2) % n
            } else {
                n - 1
            };

            let p0 = Vec3::from(copy.points[i0].pos);
            let p1 = Vec3::from(copy.points[i1].pos);
            let p2 = Vec3::from(copy.points[i2].pos);
            let p3 = Vec3::from(copy.points[i3].pos);
            let c1 = p1 + Vec3::from(copy.points[i1].handle_out);
            let c2 = p2 + Vec3::from(copy.points[i2].handle_in);

            let end_k = if seg + 1 == segs { steps + 1 } else { steps };
            for k in 0..end_k {
                let u = k as f32 / steps as f32;
                let (pos, tan) = match copy.kind {
                    CurveKind::Polyline => (p1.lerp(p2, u), p2 - p1),
                    CurveKind::CatmullRom => (
                        eval_catmull_rom(p0, p1, p2, p3, u),
                        eval_catmull_rom_deriv(p0, p1, p2, p3, u),
                    ),
                    CurveKind::CubicBezier => (
                        eval_bezier(p1, c1, c2, p2, u),
                        eval_bezier_deriv(p1, c1, c2, p2, u),
                    ),
                };
                raw_pos.push(pos);
                raw_tan.push(tan);
                raw_rad.push(copy.points[i1].radius + (copy.points[i2].radius - copy.points[i1].radius) * u);
                raw_wid.push(copy.points[i1].width + (copy.points[i2].width - copy.points[i1].width) * u);
                raw_bank.push(copy.points[i1].bank_deg + (copy.points[i2].bank_deg - copy.points[i1].bank_deg) * u);
            }
        }

        // Accumulate arc lengths & sanitize tangents
        let m = raw_pos.len();
        let mut dists = vec![0.0f32; m];
        for i in 1..m {
            dists[i] = dists[i - 1] + (raw_pos[i] - raw_pos[i - 1]).length();
        }
        let total_length = dists[m - 1];

        let mut tangents = vec![Vec3::Z; m];
        for i in 0..m {
            let mut t = raw_tan[i];
            if t.length_squared() < 1e-8 {
                let prev = if i > 0 { raw_pos[i - 1] } else { raw_pos[i] };
                let next = if i + 1 < m { raw_pos[i + 1] } else { raw_pos[i] };
                t = next - prev;
            }
            tangents[i] = if t.length_squared() > 1e-8 {
                t.normalize()
            } else if i > 0 {
                tangents[i - 1]
            } else {
                Vec3::Z
            };
        }

        // Build orthonormal frames according to FrameMode
        let mut normals = vec![Vec3::Y; m];
        let mut binormals = vec![Vec3::X; m];

        match copy.frame_mode {
            FrameMode::FixedUp => {
                for i in 0..m {
                    let t = tangents[i];
                    let up_ref = if t.y.abs() < 0.98 { Vec3::Y } else { Vec3::Z };
                    let b = up_ref.cross(t).normalize_or_zero();
                    let b = if b.length_squared() > 1e-6 { b } else { any_perp(t) };
                    let n = t.cross(b).normalize_or_zero();
                    normals[i] = n;
                    binormals[i] = b;
                }
            }
            FrameMode::Frenet => {
                let mut prev_n = initial_up(tangents[0]);
                for i in 0..m {
                    let t = tangents[i];
                    let prev_t = if i > 0 { tangents[i - 1] } else { t };
                    let next_t = if i + 1 < m { tangents[i + 1] } else { t };
                    let acc = next_t - prev_t;
                    let n_cand = acc - t * acc.dot(t);
                    let n = if n_cand.length_squared() > 1e-7 {
                        let cand = n_cand.normalize();
                        if cand.dot(prev_n) < 0.0 { -cand } else { cand }
                    } else {
                        let proj = prev_n - t * prev_n.dot(t);
                        if proj.length_squared() > 1e-7 {
                            proj.normalize()
                        } else {
                            initial_up(t)
                        }
                    };
                    prev_n = n;
                    normals[i] = n;
                    binormals[i] = n.cross(t).normalize_or_zero();
                }
            }
            FrameMode::ParallelTransport => {
                normals[0] = initial_up(tangents[0]);
                binormals[0] = normals[0].cross(tangents[0]).normalize_or_zero();
                for i in 1..m {
                    let t0 = tangents[i - 1];
                    let t1 = tangents[i];
                    let q = Quat::from_rotation_arc(t0, t1);
                    let mut n1 = q * normals[i - 1];
                    n1 = (n1 - t1 * n1.dot(t1)).normalize_or_zero();
                    if n1.length_squared() < 1e-6 {
                        n1 = initial_up(t1);
                    }
                    normals[i] = n1;
                    binormals[i] = n1.cross(t1).normalize_or_zero();
                }
                // Closed-loop twist closure so end frame matches start frame seamlessly!
                if copy.closed && total_length > 1e-5 {
                    let n_start = normals[0];
                    let n_end = normals[m - 1];
                    let t_end = tangents[m - 1];
                    let cos_a = n_end.dot(n_start).clamp(-1.0, 1.0);
                    let sin_a = n_end.cross(n_start).dot(t_end);
                    let twist_err = sin_a.atan2(cos_a);
                    if twist_err.abs() > 1e-5 {
                        for i in 0..m {
                            let frac = dists[i] / total_length;
                            let q = Quat::from_axis_angle(tangents[i], twist_err * frac);
                            normals[i] = (q * normals[i]).normalize_or_zero();
                            binormals[i] = normals[i].cross(tangents[i]).normalize_or_zero();
                        }
                    }
                }
            }
        }

        // Apply per-point bank_deg around tangent and assemble final samples + AABB
        let mut samples = Vec::with_capacity(m);
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut max_radius = 0.01f32;
        let mut max_width = 0.05f32;

        for i in 0..m {
            let t = tangents[i];
            let mut n = normals[i];
            let bank = raw_bank[i];
            if bank.abs() > 1e-4 {
                n = (Quat::from_axis_angle(t, bank.to_radians()) * n).normalize_or_zero();
            }
            let b = n.cross(t).normalize_or_zero();
            let rad = raw_rad[i];
            let wid = raw_wid[i];
            max_radius = max_radius.max(rad);
            max_width = max_width.max(wid);
            let pad = rad.max(wid * 0.5);
            bmin = bmin.min(raw_pos[i] - Vec3::splat(pad));
            bmax = bmax.max(raw_pos[i] + Vec3::splat(pad));
            samples.push(SplineSample {
                distance: dists[i],
                t: if total_length > 1e-6 {
                    dists[i] / total_length
                } else {
                    0.0
                },
                pos: raw_pos[i].to_array(),
                tangent: t.to_array(),
                normal: n.to_array(),
                binormal: b.to_array(),
                radius: rad,
                width: wid,
                bank_deg: bank,
            });
        }

        // Build coarse segment AABB chunks (chunk size 8 segments) for O(log N)/pruned SDF & closest-point queries
        let chunk_size = 8usize;
        let mut segment_aabbs = Vec::new();
        let num_segs = m.saturating_sub(1);
        let mut start = 0usize;
        while start < num_segs {
            let end = (start + chunk_size).min(num_segs);
            let mut cmin = Vec3::splat(f32::INFINITY);
            let mut cmax = Vec3::splat(f32::NEG_INFINITY);
            let mut crad = 0.01f32;
            for idx in start..=end {
                let p = samples[idx].pos_vec();
                let r = samples[idx].radius.max(samples[idx].width * 0.5);
                crad = crad.max(r);
                cmin = cmin.min(p - Vec3::splat(r));
                cmax = cmax.max(p + Vec3::splat(r));
            }
            segment_aabbs.push(LutSegmentAabb {
                start_idx: start,
                end_idx: end,
                min: cmin,
                max: cmax,
                max_radius: crad,
            });
            start = end;
        }

        ArcLengthLut {
            samples,
            total_length,
            closed: copy.closed,
            bounds_min: bmin,
            bounds_max: bmax,
            max_radius,
            max_width,
            segment_aabbs,
        }
    }
}

fn any_perp(v: Vec3) -> Vec3 {
    let ref_v = if v.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    v.cross(ref_v).normalize_or_zero()
}

fn initial_up(t: Vec3) -> Vec3 {
    let up = if t.y.abs() < 0.95 { Vec3::Y } else { Vec3::Z };
    let b = up.cross(t).normalize_or_zero();
    t.cross(b).normalize_or_zero()
}

fn eval_catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

fn eval_catmull_rom_deriv(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    0.5 * ((-p0 + p2)
        + 2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t
        + 3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t2)
}

fn eval_bezier(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let inv = 1.0 - t;
    let inv2 = inv * inv;
    let t2 = t * t;
    p0 * (inv2 * inv) + p1 * (3.0 * inv2 * t) + p2 * (3.0 * inv * t2) + p3 * (t2 * t)
}

fn eval_bezier_deriv(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let inv = 1.0 - t;
    3.0 * inv * inv * (p1 - p0) + 6.0 * inv * t * (p2 - p1) + 3.0 * t * t * (p3 - p2)
}

fn lerp_sample(a: &SplineSample, b: &SplineSample, u: f32) -> SplineSample {
    let t = a.tangent_vec().lerp(b.tangent_vec(), u).normalize_or_zero();
    let t = if t.length_squared() > 1e-6 { t } else { Vec3::Z };
    let mut n = a.normal_vec().lerp(b.normal_vec(), u);
    n = (n - t * n.dot(t)).normalize_or_zero();
    if n.length_squared() < 1e-6 {
        n = initial_up(t);
    }
    let bn = n.cross(t).normalize_or_zero();
    SplineSample {
        distance: a.distance + (b.distance - a.distance) * u,
        t: a.t + (b.t - a.t) * u,
        pos: a.pos_vec().lerp(b.pos_vec(), u).to_array(),
        tangent: t.to_array(),
        normal: n.to_array(),
        binormal: bn.to_array(),
        radius: a.radius + (b.radius - a.radius) * u,
        width: a.width + (b.width - a.width) * u,
        bank_deg: a.bank_deg + (b.bank_deg - a.bank_deg) * u,
    }
}
