//! Open ECS components for splines, arc-length rail followers, and direct parametric ring-sweep geometry.

use crate::curve1d::{clean_clamp, clean_f32};
use crate::spline3d::{ArcLengthLut, Spline3D};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SplineLoopMode {
    Once,
    #[default]
    Loop,
    PingPong,
}

/// Cross-section profile swept along a `Spline3D`.
/// Externally tagged for 100% compatibility with `ron 0.8` + `serde_json::Value` roundtrips.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SweepProfile {
    Circle,
    RoundedRect {
        /// Half-width / half-height aspect ratio (multiplies point `width` vs `radius`).
        #[serde(default = "default_aspect")]
        aspect: f32,
        #[serde(default = "default_corner")]
        corner_radius: f32,
    },
    Ribbon {
        #[serde(default = "default_thickness")]
        thickness: f32,
    },
    Polygon2D {
        verts: Vec<[f32; 2]>,
    },
}

fn default_aspect() -> f32 {
    1.5
}
fn default_corner() -> f32 {
    0.2
}
fn default_thickness() -> f32 {
    0.12
}

impl Default for SweepProfile {
    fn default() -> Self {
        Self::Circle
    }
}

impl SweepProfile {
    pub fn sanitize(&mut self) {
        match self {
            Self::Circle => {}
            Self::RoundedRect {
                aspect,
                corner_radius,
            } => {
                *aspect = clean_clamp(*aspect, 0.2, 20.0, 1.5);
                *corner_radius = clean_clamp(*corner_radius, 0.0, 0.95, 0.2);
            }
            Self::Ribbon { thickness } => {
                *thickness = clean_clamp(*thickness, 0.01, 4.0, 0.12);
            }
            Self::Polygon2D { verts } => {
                if verts.len() > 32 {
                    verts.truncate(32);
                }
                for v in verts.iter_mut() {
                    v[0] = clean_clamp(v[0], -10.0, 10.0, 0.0);
                    v[1] = clean_clamp(v[1], -10.0, 10.0, 0.0);
                }
            }
        }
    }

    /// Generate 2D cross-section loop `(x_binormal, y_normal)` + outward 2D normal for ring-sweep baking.
    pub fn sample_ring_2d(&self, radius: f32, width: f32, radial_segments: usize) -> Vec<([f32; 2], [f32; 2])> {
        let segs = radial_segments.clamp(4, 48);
        let r = clean_clamp(radius, 0.02, 50.0, 0.25);
        let hw = (clean_clamp(width, 0.05, 100.0, 1.0) * 0.5).max(r);
        match self {
            Self::Circle => (0..segs)
                .map(|i| {
                    let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
                    let (c, s) = (a.cos(), a.sin());
                    ([c * r, s * r], [c, s])
                })
                .collect(),
            Self::RoundedRect { aspect, .. } => {
                let rx = (r * clean_clamp(*aspect, 0.2, 20.0, 1.5)).max(hw * 0.5);
                let ry = r;
                // Sample perimeter of rounded rectangle (bridge plank / beam / curb)
                let corners = [
                    [rx, ry],
                    [-rx, ry],
                    [-rx, -ry],
                    [rx, -ry],
                ];
                let per_side = (segs / 4).max(2);
                let mut out = Vec::with_capacity(per_side * 4);
                let normals = [[0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]];
                for side in 0..4 {
                    let a = corners[side];
                    let b = corners[(side + 1) % 4];
                    for k in 0..per_side {
                        let u = k as f32 / per_side as f32;
                        out.push((
                            [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u],
                            normals[side],
                        ));
                    }
                }
                out
            }
            Self::Ribbon { thickness } => {
                let th = clean_clamp(*thickness, 0.02, 4.0, 0.12) * 0.5;
                let per_side = (segs / 2).max(3);
                let mut out = Vec::with_capacity(per_side * 2);
                // Top surface left->right, bottom surface right->left
                for k in 0..per_side {
                    let u = k as f32 / (per_side - 1) as f32;
                    let x = -hw + 2.0 * hw * u;
                    out.push(([x, th], [0.0, 1.0]));
                }
                for k in 0..per_side {
                    let u = k as f32 / (per_side - 1) as f32;
                    let x = hw - 2.0 * hw * u;
                    out.push(([x, -th], [0.0, -1.0]));
                }
                out
            }
            Self::Polygon2D { verts } => {
                if verts.len() < 3 {
                    return Self::Circle.sample_ring_2d(r, width, segs);
                }
                let n = verts.len();
                let mut out = Vec::with_capacity(n * 2);
                for i in 0..n {
                    let a = [verts[i][0] * r, verts[i][1] * r];
                    let b = [verts[(i + 1) % n][0] * r, verts[(i + 1) % n][1] * r];
                    let dx = b[0] - a[0];
                    let dy = b[1] - a[1];
                    let len = (dx * dx + dy * dy).sqrt().max(1e-5);
                    let nrm = [dy / len, -dx / len];
                    out.push((a, nrm));
                    out.push(([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5], nrm));
                }
                out
            }
        }
    }
}

/// First-class 3D spline ECS component (`type_id = "spline"`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SplineComp {
    #[serde(default)]
    pub spline: Spline3D,
    #[serde(default = "default_spline_color")]
    pub gizmo_color: [u8; 4],
    #[serde(default = "default_true")]
    pub show_width_ribbon: bool,
    #[serde(skip)]
    #[schemars(skip)]
    lut_cache: Option<(u64, Arc<ArcLengthLut>)>,
}

impl PartialEq for SplineComp {
    fn eq(&self, other: &Self) -> bool {
        self.spline == other.spline
            && self.gizmo_color == other.gizmo_color
            && self.show_width_ribbon == other.show_width_ribbon
    }
}

fn default_spline_color() -> [u8; 4] {
    [95, 225, 255, 235]
}
fn default_true() -> bool {
    true
}

impl Default for SplineComp {
    fn default() -> Self {
        Self {
            spline: Spline3D::default(),
            gizmo_color: default_spline_color(),
            show_width_ribbon: true,
            lut_cache: None,
        }
    }
}

impl SplineComp {
    pub fn from_spline(spline: Spline3D) -> Self {
        Self {
            spline,
            ..Default::default()
        }
    }

    pub fn sanitize(&mut self) {
        self.spline.sanitize();
        self.lut_cache = None;
    }

    pub fn reset_runtime(&mut self) {
        self.lut_cache = None;
    }

    /// Returns a cached `Arc<ArcLengthLut>` (rebuilds automatically if control points changed).
    pub fn lut(&mut self) -> Arc<ArcLengthLut> {
        let h = self.spline.content_hash();
        if let Some((cached_h, ref arc)) = self.lut_cache {
            if cached_h == h {
                return Arc::clone(arc);
            }
        }
        let built = Arc::new(self.spline.build_lut());
        self.lut_cache = Some((h, Arc::clone(&built)));
        built
    }

    /// Read-only LUT access (uses cache if valid, else builds on demand).
    pub fn lut_readonly(&self) -> Arc<ArcLengthLut> {
        let h = self.spline.content_hash();
        if let Some((cached_h, ref arc)) = self.lut_cache {
            if cached_h == h {
                return Arc::clone(arc);
            }
        }
        Arc::new(self.spline.build_lut())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SplineFollowerRuntime {
    pub initialized: bool,
    pub current_distance: f32,
    pub direction: f32,
    pub finished: bool,
}

/// Smooth arc-length rail follower component (`type_id = "spline_follower"`).
/// Moves platforms, patrol actors, camera dollies, or dynamic props along any `SplineComp` entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SplineFollowerComp {
    pub spline_entity_id: u64,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default)]
    pub loop_mode: SplineLoopMode,
    #[serde(default = "default_true")]
    pub orient_to_tangent: bool,
    #[serde(default)]
    pub apply_bank: bool,
    #[serde(default)]
    pub offset: [f32; 3],
    #[serde(default)]
    pub start_distance: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(skip)]
    #[schemars(skip)]
    pub runtime: SplineFollowerRuntime,
}

fn default_speed() -> f32 {
    2.5
}

impl Default for SplineFollowerComp {
    fn default() -> Self {
        Self {
            spline_entity_id: 0,
            speed: default_speed(),
            loop_mode: SplineLoopMode::Loop,
            orient_to_tangent: true,
            apply_bank: false,
            offset: [0.0; 3],
            start_distance: 0.0,
            enabled: true,
            runtime: SplineFollowerRuntime::default(),
        }
    }
}

impl SplineFollowerComp {
    pub fn sanitize(&mut self) {
        self.speed = clean_clamp(self.speed, -200.0, 200.0, 2.5);
        self.start_distance = clean_clamp(self.start_distance, 0.0, 100_000.0, 0.0);
        for v in &mut self.offset {
            *v = clean_f32(*v, 0.0);
        }
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = SplineFollowerRuntime::default();
    }

    /// Advance along a spline of `total_length` by `dt` seconds and return the new arc-length distance.
    pub fn step_distance(&mut self, total_length: f32, closed: bool, dt: f32) -> f32 {
        if total_length <= 1e-5 {
            return 0.0;
        }
        if !self.runtime.initialized {
            self.runtime.initialized = true;
            self.runtime.current_distance = self.start_distance.clamp(0.0, total_length);
            self.runtime.direction = if self.speed < 0.0 { -1.0 } else { 1.0 };
            self.runtime.finished = false;
        }
        if !self.enabled || self.runtime.finished {
            return self.runtime.current_distance;
        }
        let dt = clean_clamp(dt, 0.0, 0.5, 0.0);
        let spd = self.speed.abs();
        let mut next = self.runtime.current_distance + self.runtime.direction * spd * dt;
        match self.loop_mode {
            SplineLoopMode::Once => {
                if next >= total_length {
                    next = total_length;
                    self.runtime.finished = true;
                } else if next <= 0.0 {
                    next = 0.0;
                    self.runtime.finished = true;
                }
            }
            SplineLoopMode::Loop => {
                next = next.rem_euclid(total_length);
            }
            SplineLoopMode::PingPong => {
                if closed {
                    next = next.rem_euclid(total_length);
                } else if next >= total_length {
                    next = (2.0 * total_length - next).clamp(0.0, total_length);
                    self.runtime.direction = -1.0;
                } else if next <= 0.0 {
                    next = (-next).clamp(0.0, total_length);
                    self.runtime.direction = 1.0;
                }
            }
        }
        self.runtime.current_distance = next;
        next
    }
}

/// Direct parametric ring-sweep surfel geometry component (`type_id = "spline_sweep"`, `4A` Path 2).
/// Sweeps a 2D cross-section directly along a sibling `SplineComp` (or referenced `spline_entity_id`)
/// bypassing `220^3` dense voxel limits for high-resolution vines, ropes, cables, bridges, and rivers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SplineSweepComp {
    #[serde(default)]
    pub profile: SweepProfile,
    /// Optional external spline entity ID; when `None`, uses `SplineComp` on the same entity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spline_entity_id: Option<u64>,
    #[serde(default = "default_ring_step")]
    pub ring_step: f32,
    #[serde(default = "default_radial_segs")]
    pub radial_segments: u8,
    #[serde(default = "default_true")]
    pub cap_ends: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_ring_step() -> f32 {
    0.14
}
fn default_radial_segs() -> u8 {
    12
}

impl Default for SplineSweepComp {
    fn default() -> Self {
        Self {
            profile: SweepProfile::Circle,
            spline_entity_id: None,
            ring_step: default_ring_step(),
            radial_segments: default_radial_segs(),
            cap_ends: true,
            enabled: true,
        }
    }
}

impl SplineSweepComp {
    pub fn sanitize(&mut self) {
        self.profile.sanitize();
        self.ring_step = clean_clamp(self.ring_step, 0.03, 4.0, 0.14);
        self.radial_segments = self.radial_segments.clamp(4, 48);
    }
}
