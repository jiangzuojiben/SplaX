use glam::{EulerRot, Quat, Vec2, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Hard safety caps to prevent OOM / DoS from untrusted RON/JSON scene files.
pub const MAX_SDF_POLY_POINTS: usize = 256;
pub const MAX_SDF_REPEAT_PER_AXIS: u32 = 16;
pub const MAX_SDF_RADIAL_COUNT: u32 = 64;
pub const MAX_SDF_MODIFIERS: usize = 16;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SdfAxis {
    X,
    #[default]
    Y,
    Z,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum SdfShape {
    Sphere { radius: f32 },
    Box { half_extents: [f32; 3] },
    RoundBox { half_extents: [f32; 3], radius: f32 },
    Cylinder { radius: f32, half_height: f32 },
    Capsule { radius: f32, half_height: f32 },
    Torus { major_radius: f32, minor_radius: f32 },
    Cone { radius: f32, height: f32 },
    Ellipsoid { radii: [f32; 3] },
    /// Tapered rounded cone from bottom radius `r1` (`y = -height/2`) to top radius `r2` (`y = +height/2`).
    RoundedCone { r1: f32, r2: f32, height: f32 },
    /// Hexagonal prism along Y axis.
    HexPrism { radius: f32, half_height: f32 },
    /// Four-sided square pyramid centered vertically around `y = 0`.
    Pyramid { half_width: f32, height: f32 },
    /// Elongated chain link oriented in the XY plane.
    Link { length: f32, r1: f32, r2: f32 },
    /// Piecewise tapered organic tube along a 3D polyline (vines, staffs, tails, ropes).
    SplineTube {
        points: Vec<[f32; 3]>,
        radii: Vec<f32>,
        #[serde(default)]
        closed: bool,
    },
    /// 2D `(radius, y)` polyline revolved 360 degrees around the Y axis (goblets, vases, helmets).
    LatheProfile { points: Vec<[f32; 2]> },
    /// 2D closed polygon in the XY plane extruded along Z (`[-half_depth, +half_depth]`) with optional bevel.
    ExtrudePolygon {
        points: Vec<[f32; 2]>,
        half_depth: f32,
        #[serde(default)]
        bevel: f32,
    },
    /// Smooth 2D cross-section swept along a parametric `Spline3D` (vines, ropes, pipes, bridges).
    SplineSweep {
        spline: engine_curve::Spline3D,
        #[serde(default)]
        profile: engine_curve::SweepProfile,
        #[serde(default)]
        cap_ends: bool,
    },
    /// Ink Studio `typography`-inspired 3D beveled text extrusion (TTF/OTF via `ab_glyph` or built-in vector font).
    TextExtrude {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        font_path: Option<String>,
        #[serde(default = "default_text_size")]
        size: f32,
        #[serde(default = "default_text_depth")]
        depth: f32,
        #[serde(default = "default_text_bevel")]
        bevel: f32,
        #[serde(default)]
        letter_spacing: f32,
        #[serde(default)]
        align: crate::text_sdf::TextAlign,
    },
}

fn default_text_size() -> f32 {
    0.8
}
fn default_text_depth() -> f32 {
    0.22
}
fn default_text_bevel() -> f32 {
    0.025
}

/// Discretization geometry style for `SdfModifier::VoxelSurface` (Ink Studio `voxel.surface`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VoxelSurfaceStyle {
    /// Full 3D cubic voxel shell with optional edge bevel.
    #[default]
    Cubes,
    /// XZ-quantized vertical basalt/voxel columns with continuous Y height.
    Columns,
    /// Y-quantized horizontal terraced slabs/steps with continuous XZ contours.
    Slabs,
    /// Z-quantized 2.5D carved bas-relief layers.
    Relief,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema, Default)]
pub enum CsgOp {
    #[default]
    Union,
    Subtract,
    Intersect,
    SmoothUnion { k: f32 },
    SmoothSubtract { k: f32 },
    SmoothIntersect { k: f32 },
}

/// Composable local-space SDF domain distortion, repetition, and shell modifiers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum SdfModifier {
    /// Bilateral mirror symmetry across selected local axes with optional offset.
    Mirror {
        axes: [bool; 3],
        #[serde(default)]
        offset: [f32; 3],
    },
    /// Helical twist around `axis` (`strength` in radians per local unit).
    Twist {
        #[serde(default)]
        axis: SdfAxis,
        strength: f32,
    },
    /// Smooth arc bend around `axis` (`curvature` in radians per local unit).
    Bend {
        #[serde(default)]
        axis: SdfAxis,
        curvature: f32,
    },
    /// Linear radial taper along `axis` (`factor` scales perpendicular axes by `1 + factor * coord`).
    Taper {
        #[serde(default)]
        axis: SdfAxis,
        factor: f32,
    },
    /// Hollows any solid into a shell of wall half-thickness `thickness`.
    OnionShell { thickness: f32 },
    /// Inflates/fillets sharp edges by `radius` (`d - radius`).
    Round { radius: f32 },
    /// Bounded 3D grid repetition (`count` copies per axis, clamped to `1..=16`).
    RepeatFinite { spacing: [f32; 3], count: [u32; 3] },
    /// Polar/radial array around `axis` (`count` clones clamped to `1..=64`, shifted outward by `radius_offset`).
    RadialArray {
        #[serde(default)]
        axis: SdfAxis,
        count: u32,
        #[serde(default)]
        radius_offset: f32,
    },
    /// Deterministic 3D gradient-value fBm surface displacement (rocks, bark, coral, clouds).
    DisplaceNoise {
        amplitude: f32,
        frequency: f32,
        #[serde(default = "default_octaves")]
        octaves: u8,
        #[serde(default)]
        seed: u32,
    },
    /// Ink Studio `voxel.surface` discretization (Cubes / Columns / Slabs / Relief) with zero internal seams.
    VoxelSurface {
        #[serde(default)]
        style: VoxelSurfaceStyle,
        #[serde(default = "default_voxel_cell")]
        cell_size: f32,
        #[serde(default = "default_voxel_bevel")]
        bevel: f32,
    },
    /// Ink Studio `K.facets.fromSdf` low-poly hard planar facet carving & ridge shading.
    FacetedSurface {
        #[serde(default = "default_facet_size")]
        facet_size: f32,
        #[serde(default = "default_facet_deg")]
        angular_quant_deg: f32,
        #[serde(default = "default_ridge_darken")]
        ridge_darken: f32,
    },
}

fn default_voxel_cell() -> f32 {
    0.16
}
fn default_voxel_bevel() -> f32 {
    0.015
}
fn default_facet_size() -> f32 {
    0.28
}
fn default_facet_deg() -> f32 {
    30.0
}
fn default_ridge_darken() -> f32 {
    0.18
}

fn default_octaves() -> u8 {
    3
}

#[inline]
fn safe_pos(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback
    }
}

impl SdfShape {
    pub fn distance(&self, p: Vec3) -> f32 {
        if !p.is_finite() {
            return 1.0e6;
        }
        match self {
            SdfShape::Sphere { radius } => p.length() - safe_pos(*radius, 1e-4, 1e4, 0.5),
            SdfShape::Box { half_extents } => {
                let b = Vec3::new(
                    safe_pos(half_extents[0], 1e-4, 1e4, 0.5),
                    safe_pos(half_extents[1], 1e-4, 1e4, 0.5),
                    safe_pos(half_extents[2], 1e-4, 1e4, 0.5),
                );
                let q = p.abs() - b;
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            }
            SdfShape::RoundBox {
                half_extents,
                radius,
            } => {
                let r = safe_pos(*radius, 0.0, 1e4, 0.05);
                let b = Vec3::new(
                    safe_pos(half_extents[0], 1e-4, 1e4, 0.5),
                    safe_pos(half_extents[1], 1e-4, 1e4, 0.5),
                    safe_pos(half_extents[2], 1e-4, 1e4, 0.5),
                ) - Vec3::splat(r);
                let q = p.abs() - b.max(Vec3::ZERO);
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0) - r
            }
            SdfShape::Cylinder {
                radius,
                half_height,
            } => {
                let r = safe_pos(*radius, 1e-4, 1e4, 0.5);
                let hh = safe_pos(*half_height, 1e-4, 1e4, 0.5);
                let d = Vec2::new(Vec2::new(p.x, p.z).length() - r, p.y.abs() - hh);
                d.x.max(d.y).min(0.0) + d.max(Vec2::ZERO).length()
            }
            SdfShape::Capsule {
                radius,
                half_height,
            } => {
                let r = safe_pos(*radius, 1e-4, 1e4, 0.25);
                let hh = safe_pos(*half_height, 0.0, 1e4, 0.5);
                let py = p.y - p.y.clamp(-hh, hh);
                Vec3::new(p.x, py, p.z).length() - r
            }
            SdfShape::Torus {
                major_radius,
                minor_radius,
            } => {
                let maj = safe_pos(*major_radius, 1e-4, 1e4, 0.5);
                let min = safe_pos(*minor_radius, 1e-4, 1e4, 0.15);
                let q = Vec2::new(Vec2::new(p.x, p.z).length() - maj, p.y);
                q.length() - min
            }
            SdfShape::Cone { radius, height } => {
                let r = safe_pos(*radius, 1e-4, 1e4, 0.5);
                let h = safe_pos(*height, 1e-4, 1e4, 1.0);
                let q = Vec2::new(Vec2::new(p.x, p.z).length(), p.y - h * 0.5);
                let tip = Vec2::new(r, -h);
                let t = (q.dot(tip) / tip.dot(tip)).clamp(0.0, 1.0);
                let a = q - tip * t;
                let b = q - Vec2::new(r * (q.x / r).clamp(0.0, 1.0), -h);
                let k = (-h).signum();
                let d = a.length_squared().min(b.length_squared());
                let s = (k * (q.x * tip.y - q.y * tip.x)).max(k * (q.y - (-h)));
                d.sqrt() * s.signum()
            }
            SdfShape::Ellipsoid { radii } => {
                let r = Vec3::new(
                    safe_pos(radii[0], 1e-4, 1e4, 0.5),
                    safe_pos(radii[1], 1e-4, 1e4, 0.5),
                    safe_pos(radii[2], 1e-4, 1e4, 0.5),
                );
                let k0 = (p / r).length();
                let k1 = (p / (r * r)).length();
                if k1 < 1e-6 {
                    -r.x.min(r.y.min(r.z))
                } else {
                    k0 * (k0 - 1.0) / k1
                }
            }
            SdfShape::RoundedCone { r1, r2, height } => {
                let r1 = safe_pos(*r1, 1e-4, 1e4, 0.4);
                let r2 = safe_pos(*r2, 1e-4, 1e4, 0.18);
                let h = safe_pos(*height, 1e-4, 1e4, 1.0);
                let q = Vec2::new(Vec2::new(p.x, p.z).length(), p.y + h * 0.5);
                let b = (r1 - r2) / h;
                if b.abs() >= 1.0 {
                    // Larger cap sphere strictly encloses the smaller cap sphere
                    return if r1 >= r2 {
                        q.length() - r1
                    } else {
                        (q - Vec2::new(0.0, h)).length() - r2
                    };
                }
                let a = (1.0 - b * b).max(0.0).sqrt();
                let k = q.dot(Vec2::new(-b, a));
                if k < 0.0 {
                    q.length() - r1
                } else if k > a * h {
                    (q - Vec2::new(0.0, h)).length() - r2
                } else {
                    q.dot(Vec2::new(a, b)) - r1
                }
            }
            SdfShape::HexPrism {
                radius,
                half_height,
            } => {
                let r = safe_pos(*radius, 1e-4, 1e4, 0.5);
                let hh = safe_pos(*half_height, 1e-4, 1e4, 0.5);
                // Exact IQ hexagonal prism in XZ, extruded along Y
                const KX: f32 = -0.866_025_4;
                const KY: f32 = 0.5;
                const KZ: f32 = 0.577_350_26;
                let mut q = Vec2::new(p.x.abs(), p.z.abs());
                let k = Vec2::new(KX, KY);
                q -= 2.0 * k.dot(q).min(0.0) * k;
                let d_xz = (q - Vec2::new(q.x.clamp(-KZ * r, KZ * r), r)).length()
                    * (q.y - r).signum();
                let d_y = p.y.abs() - hh;
                let d = Vec2::new(d_xz, d_y);
                d.x.max(d.y).min(0.0) + d.max(Vec2::ZERO).length()
            }
            SdfShape::Pyramid { half_width, height } => {
                let hw = safe_pos(*half_width, 1e-4, 1e4, 0.5);
                let h = safe_pos(*height, 1e-4, 1e4, 1.0);
                // Normalize to unit base width (2*hw) so IQ's exact pyramid formula applies at any aspect ratio
                let scale = hw * 2.0;
                let h_n = (h / scale).max(1e-3);
                let m2 = h_n * h_n + 0.25;
                let py = (p.y + h * 0.5) / scale;
                let mut px = p.x.abs() / scale;
                let mut pz = p.z.abs() / scale;
                if pz > px {
                    std::mem::swap(&mut px, &mut pz);
                }
                px -= 0.5;
                pz -= 0.5;

                let q = Vec3::new(pz, h_n * py - 0.5 * px, h_n * px + 0.5 * py);
                let s = (-q.x).max(0.0);
                let t = ((q.y - 0.5 * pz) / (m2 + 0.25)).clamp(0.0, 1.0);
                let a = m2 * (q.x + s) * (q.x + s) + q.y * q.y;
                let b = m2 * (q.x + 0.5 * t) * (q.x + 0.5 * t) + (q.y - m2 * t) * (q.y - m2 * t);
                let d2 = if q.y.min(-q.x * m2 - q.y * 0.5) > 0.0 {
                    0.0
                } else {
                    a.min(b)
                };
                let d_n = ((d2 + q.z * q.z) / m2).sqrt() * q.z.max(-py).signum();
                d_n * scale
            }
            SdfShape::Link { length, r1, r2 } => {
                let le = safe_pos(*length, 0.0, 1e4, 0.3);
                let r1 = safe_pos(*r1, 1e-4, 1e4, 0.35);
                let r2 = safe_pos(*r2, 1e-4, 1e4, 0.12);
                let q = Vec3::new(p.x, (p.y.abs() - le).max(0.0), p.z);
                Vec2::new(Vec2::new(q.x, q.y).length() - r1, q.z).length() - r2
            }
            SdfShape::SplineTube {
                points,
                radii,
                closed,
            } => eval_spline_tube(p, points, radii, *closed),
            SdfShape::LatheProfile { points } => eval_lathe_profile(p, points),
            SdfShape::ExtrudePolygon {
                points,
                half_depth,
                bevel,
            } => eval_extrude_polygon(p, points, *half_depth, *bevel),
            SdfShape::SplineSweep {
                spline,
                profile,
                cap_ends,
            } => eval_spline_sweep(p, spline, profile, *cap_ends),
            SdfShape::TextExtrude {
                text,
                font_path,
                size,
                depth,
                bevel,
                letter_spacing,
                align,
            } => crate::text_sdf::eval_text_extrude_sdf(
                p,
                text,
                font_path.as_deref(),
                *size,
                *depth,
                *bevel,
                *letter_spacing,
                *align,
            ),
        }
    }

    pub fn local_half_extents(&self) -> Vec3 {
        match self {
            SdfShape::Sphere { radius } => Vec3::splat(safe_pos(*radius, 1e-4, 1e4, 0.5)),
            SdfShape::Box { half_extents } | SdfShape::RoundBox { half_extents, .. } => Vec3::new(
                safe_pos(half_extents[0], 1e-4, 1e4, 0.5),
                safe_pos(half_extents[1], 1e-4, 1e4, 0.5),
                safe_pos(half_extents[2], 1e-4, 1e4, 0.5),
            ),
            SdfShape::Cylinder {
                radius,
                half_height,
            } => {
                let r = safe_pos(*radius, 1e-4, 1e4, 0.5);
                Vec3::new(r, safe_pos(*half_height, 1e-4, 1e4, 0.5), r)
            }
            SdfShape::Capsule {
                radius,
                half_height,
            } => {
                let r = safe_pos(*radius, 1e-4, 1e4, 0.25);
                let hh = safe_pos(*half_height, 0.0, 1e4, 0.5);
                Vec3::new(r, hh + r, r)
            }
            SdfShape::Torus {
                major_radius,
                minor_radius,
            } => {
                let maj = safe_pos(*major_radius, 1e-4, 1e4, 0.5);
                let min = safe_pos(*minor_radius, 1e-4, 1e4, 0.15);
                Vec3::new(maj + min, min, maj + min)
            }
            SdfShape::Cone { radius, height } => {
                let r = safe_pos(*radius, 1e-4, 1e4, 0.5);
                let h = safe_pos(*height, 1e-4, 1e4, 1.0);
                Vec3::new(r, h * 0.5, r)
            }
            SdfShape::Ellipsoid { radii } => Vec3::new(
                safe_pos(radii[0], 1e-4, 1e4, 0.5),
                safe_pos(radii[1], 1e-4, 1e4, 0.5),
                safe_pos(radii[2], 1e-4, 1e4, 0.5),
            ),
            SdfShape::RoundedCone { r1, r2, height } => {
                let r1 = safe_pos(*r1, 1e-4, 1e4, 0.4);
                let r2 = safe_pos(*r2, 1e-4, 1e4, 0.18);
                let h = safe_pos(*height, 1e-4, 1e4, 1.0);
                let rmax = r1.max(r2);
                Vec3::new(rmax, h * 0.5 + rmax, rmax)
            }
            SdfShape::HexPrism {
                radius,
                half_height,
            } => {
                // Circumradius of a hexagon with inradius `r` is `r / cos(30°) = 1.1547 * r`
                let r = safe_pos(*radius, 1e-4, 1e4, 0.5) * 1.16;
                Vec3::new(r, safe_pos(*half_height, 1e-4, 1e4, 0.5), r)
            }
            SdfShape::Pyramid { half_width, height } => {
                let hw = safe_pos(*half_width, 1e-4, 1e4, 0.5);
                let h = safe_pos(*height, 1e-4, 1e4, 1.0);
                Vec3::new(hw, h * 0.5, hw)
            }
            SdfShape::Link { length, r1, r2 } => {
                let le = safe_pos(*length, 0.0, 1e4, 0.3);
                let r1 = safe_pos(*r1, 1e-4, 1e4, 0.35);
                let r2 = safe_pos(*r2, 1e-4, 1e4, 0.12);
                Vec3::new(r1 + r2, le + r1 + r2, r2)
            }
            SdfShape::SplineTube { points, radii, .. } => {
                if points.is_empty() {
                    return Vec3::splat(0.25);
                }
                let mut ext = Vec3::splat(0.05);
                for (i, pt) in points.iter().take(MAX_SDF_POLY_POINTS).enumerate() {
                    let v = Vec3::from(*pt);
                    if !v.is_finite() {
                        continue;
                    }
                    let r = radii
                        .get(i)
                        .copied()
                        .or_else(|| radii.last().copied())
                        .unwrap_or(0.12);
                    let r = safe_pos(r, 1e-3, 1e3, 0.12);
                    ext = ext.max(v.abs() + Vec3::splat(r));
                }
                ext
            }
            SdfShape::LatheProfile { points } => {
                if points.is_empty() {
                    return Vec3::splat(0.4);
                }
                let mut max_r = 0.05f32;
                let mut max_y = 0.05f32;
                for pt in points.iter().take(MAX_SDF_POLY_POINTS) {
                    if pt[0].is_finite() && pt[1].is_finite() {
                        max_r = max_r.max(pt[0].abs());
                        max_y = max_y.max(pt[1].abs());
                    }
                }
                Vec3::new(max_r, max_y, max_r)
            }
            SdfShape::ExtrudePolygon {
                points,
                half_depth,
                bevel,
            } => {
                let hd = safe_pos(*half_depth, 1e-4, 1e4, 0.12);
                let bv = safe_pos(*bevel, 0.0, 1e3, 0.0);
                let mut max_x = 0.05f32;
                let mut max_y = 0.05f32;
                for pt in points.iter().take(MAX_SDF_POLY_POINTS) {
                    if pt[0].is_finite() && pt[1].is_finite() {
                        max_x = max_x.max(pt[0].abs());
                        max_y = max_y.max(pt[1].abs());
                    }
                }
                Vec3::new(max_x + bv, max_y + bv, hd + bv)
            }
            SdfShape::SplineSweep { spline, .. } => {
                let lut = spline.build_lut();
                if lut.is_empty() {
                    return Vec3::splat(0.25);
                }
                lut.bounds_min.abs().max(lut.bounds_max.abs()).max(Vec3::splat(0.1))
            }
            SdfShape::TextExtrude {
                text,
                font_path,
                size,
                depth,
                bevel,
                letter_spacing,
                align,
            } => crate::text_sdf::text_extrude_bounds(
                text,
                font_path.as_deref(),
                *size,
                *depth,
                *bevel,
                *letter_spacing,
                *align,
            ),
        }
    }
}

/// Evaluate swept 2D profile SDF along a parametric `Spline3D` using a thread-local LUT cache
/// (keyed by `spline.content_hash()`) and segment-AABB culling for fast voxel baking & raycasting.
fn eval_spline_sweep(
    p: Vec3,
    spline: &engine_curve::Spline3D,
    profile: &engine_curve::SweepProfile,
    _cap_ends: bool,
) -> f32 {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::sync::Arc;

    thread_local! {
        static LUT_CACHE: RefCell<HashMap<u64, Arc<engine_curve::ArcLengthLut>>> =
            RefCell::new(HashMap::new());
    }

    let key = spline.content_hash();
    let lut = LUT_CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        if let Some(cached) = map.get(&key) {
            return Arc::clone(cached);
        }
        if map.len() >= 32 {
            map.clear();
        }
        let built = Arc::new(spline.build_lut());
        map.insert(key, Arc::clone(&built));
        built
    });
    if lut.samples.is_empty() {
        return p.length() - 0.25;
    }
    let cp = lut.closest_point(p);
    let sp = cp.sample;
    let rel = p - sp.pos_vec();
    let x = rel.dot(sp.binormal_vec());
    let y = rel.dot(sp.normal_vec());
    let z = rel.dot(sp.tangent_vec());
    let r = sp.radius.max(0.02);
    let hw = (sp.width * 0.5).max(r);

    let d2d = match profile {
        engine_curve::SweepProfile::Circle => Vec2::new(x, y).length() - r,
        engine_curve::SweepProfile::RoundedRect {
            aspect,
            corner_radius,
        } => {
            let rx = (r * aspect.clamp(0.2, 20.0)).max(hw * 0.5);
            let ry = r;
            let cr = corner_radius.clamp(0.0, 0.95) * rx.min(ry);
            let q = Vec2::new(x.abs() - (rx - cr), y.abs() - (ry - cr));
            q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0) - cr
        }
        engine_curve::SweepProfile::Ribbon { thickness } => {
            let th = (thickness.clamp(0.01, 4.0) * 0.5).max(0.01);
            let q = Vec2::new(x.abs() - hw, y.abs() - th);
            q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0)
        }
        engine_curve::SweepProfile::Polygon2D { verts } => {
            if verts.len() >= 3 {
                let scaled: Vec<Vec2> = verts
                    .iter()
                    .map(|v| Vec2::new(v[0] * r, v[1] * r))
                    .collect();
                sd_polygon_2d(Vec2::new(x, y), &scaled)
            } else {
                Vec2::new(x, y).length() - r
            }
        }
    };
    // Combine cross-section distance with axial overhang beyond open endpoints
    if z.abs() > 1e-4 && !lut.closed && (cp.t <= 1e-4 || cp.t >= 1.0 - 1e-4) {
        let w = Vec2::new(d2d.max(0.0), z.abs());
        d2d.max(z.abs()).min(0.0) + w.length()
    } else {
        d2d
    }
}

/// Exact 3D rounded cone segment from `a` (radius `r1`) to `b` (radius `r2`).
#[inline]
fn sd_round_cone_segment(p: Vec3, a: Vec3, b: Vec3, r1: f32, r2: f32) -> f32 {
    let ba = b - a;
    let l2 = ba.dot(ba);
    if l2 < 1e-8 {
        return (p - a).length() - r1.max(r2);
    }
    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    if a2 <= 1e-8 {
        return if r1 >= r2 {
            (p - a).length() - r1
        } else {
            (p - b).length() - r2
        };
    }
    let il2 = 1.0 / l2;
    let pa = p - a;
    let y = pa.dot(ba);
    let z = y - l2;
    let x2 = (pa * l2 - ba * y).length_squared();
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = rr.signum() * rr * rr * x2;
    if z.signum() * a2 * z2 > k {
        (x2 + z2).sqrt() * il2 - r2
    } else if y.signum() * a2 * y2 < k {
        (x2 + y2).sqrt() * il2 - r1
    } else {
        ((x2 * a2 * il2).sqrt() + y * rr) * il2 - r1
    }
}

/// Exact distance to a piecewise tapered rounded-cone spline tube.
fn eval_spline_tube(p: Vec3, points: &[[f32; 3]], radii: &[f32], closed: bool) -> f32 {
    let n = points.len().min(MAX_SDF_POLY_POINTS);
    if n == 0 {
        return p.length() - 0.15;
    }
    let rad_at = |i: usize| -> f32 {
        let r = radii
            .get(i)
            .copied()
            .or_else(|| radii.last().copied())
            .unwrap_or(0.12);
        safe_pos(r, 1e-3, 1e3, 0.12)
    };
    if n == 1 {
        let a = Vec3::from(points[0]);
        if !a.is_finite() {
            return 1.0e6;
        }
        return (p - a).length() - rad_at(0);
    }
    let seg_count = if closed && n >= 3 { n } else { n - 1 };
    let mut best = f32::INFINITY;
    for i in 0..seg_count {
        let j = (i + 1) % n;
        let a = Vec3::from(points[i]);
        let b = Vec3::from(points[j]);
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let d = sd_round_cone_segment(p, a, b, rad_at(i), rad_at(j));
        if d < best {
            best = d;
        }
    }
    if best.is_finite() { best } else { 1.0e6 }
}

/// 2D signed distance to a closed polygon using exact IQ winding-number test.
pub fn sd_polygon_2d(p: Vec2, pts: &[Vec2]) -> f32 {
    if !p.is_finite() {
        return 1.0e6;
    }
    let n = pts.len().min(MAX_SDF_POLY_POINTS);
    if n < 3 {
        return p.length() - 0.25;
    }
    let mut d = (p - pts[0]).length_squared();
    let mut s = 1.0f32;
    let mut j = n - 1;
    for i in 0..n {
        let vi = pts[i];
        let vj = pts[j];
        let e = vj - vi;
        let w = p - vi;
        let denom = e.dot(e);
        let b = if denom > 1e-10 {
            w - e * (w.dot(e) / denom).clamp(0.0, 1.0)
        } else {
            w
        };
        d = d.min(b.length_squared());
        let c0 = p.y >= vi.y;
        let c1 = p.y < vj.y;
        let c2 = e.x * w.y > e.y * w.x;
        if (c0 && c1 && c2) || (!c0 && !c1 && !c2) {
            s = -s;
        }
        j = i;
    }
    s * d.sqrt()
}

/// 2D profile `(r, y)` revolved 360° around the Y axis.
/// Reflects the profile symmetrically across `r = 0` to form the true 2D meridional cross-section
/// so the axis of revolution (`r = 0`) is strictly interior (zero phantom axis wall!).
fn eval_lathe_profile(p: Vec3, points: &[[f32; 2]]) -> f32 {
    let raw: Vec<Vec2> = points
        .iter()
        .take(MAX_SDF_POLY_POINTS / 2)
        .filter(|pt| pt[0].is_finite() && pt[1].is_finite())
        .map(|pt| Vec2::new(pt[0].max(0.0), pt[1]))
        .collect();
    if raw.len() < 2 {
        return p.length() - 0.35;
    }
    // Build the full mirrored cross-section polygon: right side ascending + left side descending
    let mut poly: Vec<Vec2> = Vec::with_capacity(raw.len() * 2);
    poly.extend_from_slice(&raw);
    for pt in raw.iter().rev() {
        if pt.x > 1e-5 {
            poly.push(Vec2::new(-pt.x, pt.y));
        }
    }
    let q = Vec2::new(Vec2::new(p.x, p.z).length(), p.y);
    sd_polygon_2d(q, &poly)
}

/// 2D closed polygon extruded along local Z with optional rounded bevel.
fn eval_extrude_polygon(p: Vec3, points: &[[f32; 2]], half_depth: f32, bevel: f32) -> f32 {
    let hd = safe_pos(half_depth, 1e-4, 1e4, 0.12);
    let bv = safe_pos(bevel, 0.0, 1e3, 0.0);
    let poly: Vec<Vec2> = points
        .iter()
        .take(MAX_SDF_POLY_POINTS)
        .filter(|pt| pt[0].is_finite() && pt[1].is_finite())
        .map(|pt| Vec2::new(pt[0], pt[1]))
        .collect();
    let d_xy = sd_polygon_2d(Vec2::new(p.x, p.y), &poly);
    let w = Vec2::new(d_xy, p.z.abs() - hd);
    w.x.max(w.y).min(0.0) + w.max(Vec2::ZERO).length() - bv
}

/// Deterministic 3D gradient-value hash noise in `[-1, 1]`.
#[inline]
fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x27D4_EB2D)
        ^ (iy as u32).wrapping_mul(0x1656_67B1)
        ^ (iz as u32).wrapping_mul(0x9E37_79B9)
        ^ seed.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h & 0x00FF_FFFF) as f32 / 8_388_608.0 - 1.0
}

fn value_noise_3d(p: Vec3, seed: u32) -> f32 {
    let f = p.floor();
    let ix = f.x as i32;
    let iy = f.y as i32;
    let iz = f.z as i32;
    let u = p - f;
    let u = u * u * (Vec3::splat(3.0) - 2.0 * u);

    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let n000 = hash3(ix, iy, iz, seed);
    let n100 = hash3(ix + 1, iy, iz, seed);
    let n010 = hash3(ix, iy + 1, iz, seed);
    let n110 = hash3(ix + 1, iy + 1, iz, seed);
    let n001 = hash3(ix, iy, iz + 1, seed);
    let n101 = hash3(ix + 1, iy, iz + 1, seed);
    let n011 = hash3(ix, iy + 1, iz + 1, seed);
    let n111 = hash3(ix + 1, iy + 1, iz + 1, seed);

    let nx00 = lerp(n000, n100, u.x);
    let nx10 = lerp(n010, n110, u.x);
    let nx01 = lerp(n001, n101, u.x);
    let nx11 = lerp(n011, n111, u.x);
    let nxy0 = lerp(nx00, nx10, u.y);
    let nxy1 = lerp(nx01, nx11, u.y);
    lerp(nxy0, nxy1, u.z)
}

pub fn fbm_noise_3d(p: Vec3, octaves: u8, seed: u32) -> f32 {
    let octs = octaves.clamp(1, 5);
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut q = p;
    for i in 0..octs {
        sum += amp * value_noise_3d(q, seed.wrapping_add((i as u32) * 1013));
        norm += amp;
        q = q * 2.03 + Vec3::new(13.7, 29.3, 7.1);
        amp *= 0.5;
    }
    if norm > 1e-6 { sum / norm } else { 0.0 }
}

/// Conservative Lipschitz inverse factor (`<= 1.0`) for a modifier stack so sphere-tracing
/// and Newton projection stay stable under domain warps (`Twist`, `Bend`, `Taper`, `DisplaceNoise`).
pub fn lipschitz_factor(modifiers: &[SdfModifier]) -> f32 {
    let mut inv_lip = 1.0f32;
    for m in modifiers.iter().take(MAX_SDF_MODIFIERS) {
        match *m {
            SdfModifier::Twist { strength, .. } => {
                let s = strength.abs().min(20.0);
                inv_lip *= 1.0 / (1.0 + s * 0.65);
            }
            SdfModifier::Bend { curvature, .. } => {
                let c = curvature.abs().min(10.0);
                inv_lip *= 1.0 / (1.0 + c * 0.75);
            }
            SdfModifier::Taper { factor, .. } => {
                let f = factor.abs().min(4.0);
                inv_lip *= 1.0 / (1.0 + f * 0.6);
            }
            SdfModifier::DisplaceNoise {
                amplitude,
                frequency,
                ..
            } => {
                let a = safe_pos(amplitude.abs(), 0.0, 2.0, 0.0);
                let freq = safe_pos(frequency.abs(), 0.0, 32.0, 0.0);
                inv_lip *= 1.0 / (1.0 + a * freq * 1.4);
            }
            _ => {}
        }
    }
    inv_lip.clamp(0.15, 1.0)
}

/// Evaluate `shape` under an ordered stack of local-space `modifiers` with Lipschitz compensation.
///
/// Order semantics:
/// - Domain modifiers (`Mirror`, `RepeatFinite`, `RadialArray`, `Twist`, `Bend`, `Taper`) warp `p`
///   in reverse stack order (outermost modifier applied to incoming `p` first).
/// - Post-distance modifiers (`Round`, `OnionShell`, `DisplaceNoise`) modify the evaluated distance
///   in forward stack order.
pub fn eval_shape_with_modifiers(shape: &SdfShape, modifiers: &[SdfModifier], p_in: Vec3) -> f32 {
    if !p_in.is_finite() {
        return 1.0e6;
    }
    if modifiers.is_empty() {
        return shape.distance(p_in);
    }

    let mods = &modifiers[..modifiers.len().min(MAX_SDF_MODIFIERS)];
    let mut p = p_in;
    let mut scale_comp = 1.0f32;

    // Apply domain warps from outermost to innermost
    for m in mods.iter().rev() {
        match *m {
            SdfModifier::Mirror { axes, offset } => {
                let off = Vec3::new(
                    if offset[0].is_finite() { offset[0] } else { 0.0 },
                    if offset[1].is_finite() { offset[1] } else { 0.0 },
                    if offset[2].is_finite() { offset[2] } else { 0.0 },
                );
                if axes[0] {
                    p.x = p.x.abs() - off.x;
                }
                if axes[1] {
                    p.y = p.y.abs() - off.y;
                }
                if axes[2] {
                    p.z = p.z.abs() - off.z;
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
                    let id = (p[axis] / sp + half).round().clamp(0.0, (cnt - 1) as f32) - half;
                    p[axis] -= sp * id;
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
                    let (a, b) = match axis {
                        SdfAxis::X => (p.y, p.z),
                        SdfAxis::Y => (p.x, p.z),
                        SdfAxis::Z => (p.x, p.y),
                    };
                    let r = a.hypot(b);
                    let ang = b.atan2(a);
                    let wrapped = ((ang + sector * 0.5).rem_euclid(sector)) - sector * 0.5;
                    let na = r * wrapped.cos() - r_off;
                    let nb = r * wrapped.sin();
                    match axis {
                        SdfAxis::X => {
                            p.y = na;
                            p.z = nb;
                        }
                        SdfAxis::Y => {
                            p.x = na;
                            p.z = nb;
                        }
                        SdfAxis::Z => {
                            p.x = na;
                            p.y = nb;
                        }
                    }
                } else if r_off.abs() > 1e-5 {
                    match axis {
                        SdfAxis::X => p.y -= r_off,
                        SdfAxis::Y => p.x -= r_off,
                        SdfAxis::Z => p.x -= r_off,
                    }
                }
            }
            SdfModifier::Twist { axis, strength } => {
                let k = if strength.is_finite() {
                    strength.clamp(-20.0, 20.0)
                } else {
                    0.0
                };
                let (angle, a, b) = match axis {
                    SdfAxis::X => (k * p.x, p.y, p.z),
                    SdfAxis::Y => (k * p.y, p.x, p.z),
                    SdfAxis::Z => (k * p.z, p.x, p.y),
                };
                let (s, c) = angle.sin_cos();
                let na = c * a - s * b;
                let nb = s * a + c * b;
                match axis {
                    SdfAxis::X => {
                        p.y = na;
                        p.z = nb;
                    }
                    SdfAxis::Y => {
                        p.x = na;
                        p.z = nb;
                    }
                    SdfAxis::Z => {
                        p.x = na;
                        p.y = nb;
                    }
                }
            }
            SdfModifier::Bend { axis, curvature } => {
                let k = if curvature.is_finite() {
                    curvature.clamp(-10.0, 10.0)
                } else {
                    0.0
                };
                // Bend rotates the plane perpendicular to `axis`:
                // X -> (y, z), Y -> (x, z), Z -> (x, y)
                let (angle, a, b) = match axis {
                    SdfAxis::X => (k * p.y, p.y, p.z),
                    SdfAxis::Y => (k * p.x, p.x, p.z),
                    SdfAxis::Z => (k * p.x, p.x, p.y),
                };
                let (s, c) = angle.sin_cos();
                let na = c * a - s * b;
                let nb = s * a + c * b;
                match axis {
                    SdfAxis::X => {
                        p.y = na;
                        p.z = nb;
                    }
                    SdfAxis::Y => {
                        p.x = na;
                        p.z = nb;
                    }
                    SdfAxis::Z => {
                        p.x = na;
                        p.y = nb;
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
                    SdfAxis::X => p.x,
                    SdfAxis::Y => p.y,
                    SdfAxis::Z => p.z,
                };
                let s = (1.0 + f * coord).clamp(0.2, 5.0);
                match axis {
                    SdfAxis::X => {
                        p.y /= s;
                        p.z /= s;
                    }
                    SdfAxis::Y => {
                        p.x /= s;
                        p.z /= s;
                    }
                    SdfAxis::Z => {
                        p.x /= s;
                        p.y /= s;
                    }
                }
                scale_comp *= s.min(1.0);
            }
            SdfModifier::OnionShell { .. }
            | SdfModifier::Round { .. }
            | SdfModifier::DisplaceNoise { .. }
            | SdfModifier::VoxelSurface { .. }
            | SdfModifier::FacetedSurface { .. } => {}
        }
    }

    let mut d = shape.distance(p) * scale_comp;

    // Apply post-distance & discretization modifiers in forward order
    for m in mods {
        match *m {
            SdfModifier::Round { radius } => {
                d -= safe_pos(radius, 0.0, 5.0, 0.0);
            }
            SdfModifier::OnionShell { thickness } => {
                let th = safe_pos(thickness, 1e-3, 5.0, 0.05);
                d = d.abs() - th;
            }
            SdfModifier::DisplaceNoise {
                amplitude,
                frequency,
                octaves,
                seed,
            } => {
                let amp = safe_pos(amplitude.abs(), 0.0, 2.0, 0.0);
                let freq = safe_pos(frequency.abs(), 0.05, 32.0, 1.0);
                if amp > 1e-5 {
                    d += amp * fbm_noise_3d(p_in * freq, octaves, seed);
                }
            }
            SdfModifier::VoxelSurface {
                style,
                cell_size,
                bevel,
            } => {
                let c = safe_pos(cell_size, 0.02, 4.0, 0.16);
                let h = c * 0.5;
                let bv = safe_pos(bevel, 0.0, h * 0.45, 0.015);
                let eval_base = |q: Vec3| -> f32 { shape.distance(q) * scale_comp };
                d = match style {
                    VoxelSurfaceStyle::Cubes => {
                        let cell_c = ((p / c).floor() + Vec3::splat(0.5)) * c;
                        let dc = eval_base(cell_c);
                        let rel = p - cell_c;
                        if dc <= 0.0 {
                            // Only expose faces bordering an empty neighbor cell (zero internal seam walls!)
                            let mut fd = [-1.0e4f32; 3];
                            let dirs = [Vec3::X, Vec3::Y, Vec3::Z];
                            let mut any_exposed = false;
                            for a in 0..3 {
                                let sgn = if rel[a] >= 0.0 { 1.0 } else { -1.0 };
                                if eval_base(cell_c + dirs[a] * (sgn * c)) > 0.0 {
                                    fd[a] = rel[a].abs() - (h - bv);
                                    any_exposed = true;
                                }
                            }
                            if any_exposed {
                                let v = Vec3::from(fd);
                                v.max(Vec3::ZERO).length() + v.x.max(v.y.max(v.z)).min(0.0) - bv
                            } else {
                                d.min(-h)
                            }
                        } else {
                            // Empty cell: compute exact distance to nearest solid neighbor face when adjacent
                            let mut min_out = dc;
                            let dirs = [Vec3::X, Vec3::Y, Vec3::Z];
                            for a in 0..3 {
                                let sgn = if rel[a] >= 0.0 { 1.0 } else { -1.0 };
                                let nb = cell_c + dirs[a] * (sgn * c);
                                if eval_base(nb) <= 0.0 {
                                    let q_nb = (p - nb).abs() - Vec3::splat(h - bv);
                                    let d_nb = q_nb.max(Vec3::ZERO).length()
                                        + q_nb.x.max(q_nb.y.max(q_nb.z)).min(0.0)
                                        - bv;
                                    min_out = min_out.min(d_nb);
                                }
                            }
                            min_out.max(0.001)
                        }
                    }
                    VoxelSurfaceStyle::Columns => {
                        // Discretize XZ into columns, keep smooth continuous Y
                        let cx = ((p.x / c).floor() + 0.5) * c;
                        let cz = ((p.z / c).floor() + 0.5) * c;
                        let col_p = Vec3::new(cx, p.y, cz);
                        let dc = eval_base(col_p);
                        let rx = p.x - cx;
                        let rz = p.z - cz;
                        if dc <= 0.0 {
                            let mut fx = -1.0e4f32;
                            let mut fz = -1.0e4f32;
                            let sx = if rx >= 0.0 { 1.0 } else { -1.0 };
                            let sz = if rz >= 0.0 { 1.0 } else { -1.0 };
                            if eval_base(Vec3::new(cx + sx * c, p.y, cz)) > 0.0 {
                                fx = rx.abs() - (h - bv);
                            }
                            if eval_base(Vec3::new(cx, p.y, cz + sz * c)) > 0.0 {
                                fz = rz.abs() - (h - bv);
                            }
                            let side = Vec2::new(fx, fz).max(Vec2::ZERO).length()
                                + fx.max(fz).min(0.0)
                                - bv;
                            side.max(dc)
                        } else {
                            dc
                        }
                    }
                    VoxelSurfaceStyle::Slabs => {
                        // Terraced horizontal slabs along Y
                        let cy = ((p.y / c).floor() + 0.5) * c;
                        let slab_d = eval_base(Vec3::new(p.x, cy, p.z));
                        let ry = p.y - cy;
                        let sy = if ry >= 0.0 { 1.0 } else { -1.0 };
                        if slab_d <= 0.0 && eval_base(Vec3::new(p.x, cy + sy * c, p.z)) > 0.0 {
                            let fy = ry.abs() - (h - bv);
                            Vec2::new(slab_d, fy).max(Vec2::ZERO).length()
                                + slab_d.max(fy).min(0.0)
                                - bv
                        } else {
                            slab_d
                        }
                    }
                    VoxelSurfaceStyle::Relief => {
                        // Stepped bas-relief terraces along Z
                        let cz = ((p.z / c).floor() + 0.5) * c;
                        let rel_d = eval_base(Vec3::new(p.x, p.y, cz));
                        let rz = p.z - cz;
                        let sz = if rz >= 0.0 { 1.0 } else { -1.0 };
                        if rel_d <= 0.0 && eval_base(Vec3::new(p.x, p.y, cz + sz * c)) > 0.0 {
                            let fz = rz.abs() - (h - bv);
                            Vec2::new(rel_d, fz).max(Vec2::ZERO).length()
                                + rel_d.max(fz).min(0.0)
                                - bv
                        } else {
                            rel_d
                        }
                    }
                };
            }
            SdfModifier::FacetedSurface {
                facet_size,
                angular_quant_deg,
                ..
            } => {
                // Ink Studio `K.facets.fromSdf`: carve crisp planar facets on a cell grid!
                let fs = safe_pos(facet_size, 0.04, 4.0, 0.28);
                let step_rad = safe_pos(angular_quant_deg, 5.0, 90.0, 30.0).to_radians();
                let cell = ((p / fs).floor() + Vec3::splat(0.5)) * fs;
                let dc = shape.distance(cell) * scale_comp;
                // Only facet near the surface shell to stay fast & exact deep inside/outside.
                if dc.abs() < fs * 1.5 {
                    let e = (fs * 0.15).max(1e-3);
                    let gx = shape.distance(cell + Vec3::X * e) - shape.distance(cell - Vec3::X * e);
                    let gy = shape.distance(cell + Vec3::Y * e) - shape.distance(cell - Vec3::Y * e);
                    let gz = shape.distance(cell + Vec3::Z * e) - shape.distance(cell - Vec3::Z * e);
                    let n_raw = Vec3::new(gx, gy, gz).normalize_or_zero();
                    if n_raw.length_squared() > 1e-4 {
                        // Quantize spherical normal angles (azimuth + elevation) to discrete planar facets
                        let elev = n_raw.y.clamp(-1.0, 1.0).asin();
                        let azim = n_raw.z.atan2(n_raw.x);
                        let q_elev = (elev / step_rad).round() * step_rad;
                        let q_azim = (azim / step_rad).round() * step_rad;
                        let (se, ce) = q_elev.sin_cos();
                        let (sa, ca) = q_azim.sin_cos();
                        let n_q = Vec3::new(ce * ca, se, ce * sa).normalize();
                        let d_plane = dc + (p - cell).dot(n_q);
                        // Intersect smoothly with underlying solid so thin features stay bounded
                        d = d.max(d_plane - fs * 0.08);
                    }
                }
            }
            _ => {}
        }
    }

    d * lipschitz_factor(mods)
}

/// Conservative local-space half-extents of `shape` after applying `modifiers`.
pub fn bounds_with_modifiers(shape: &SdfShape, modifiers: &[SdfModifier]) -> Vec3 {
    let mut ext = shape.local_half_extents();
    for m in modifiers.iter().take(MAX_SDF_MODIFIERS) {
        match *m {
            SdfModifier::Mirror { axes, offset } => {
                for a in 0..3 {
                    if axes[a] {
                        let off = if offset[a].is_finite() {
                            offset[a].abs().min(50.0)
                        } else {
                            0.0
                        };
                        ext[a] += off;
                    }
                }
            }
            SdfModifier::Twist { axis, .. } => {
                // Twisting rotates cross-section up to diagonal radius
                match axis {
                    SdfAxis::X => {
                        let r = ext.y.hypot(ext.z);
                        ext.y = r;
                        ext.z = r;
                    }
                    SdfAxis::Y => {
                        let r = ext.x.hypot(ext.z);
                        ext.x = r;
                        ext.z = r;
                    }
                    SdfAxis::Z => {
                        let r = ext.x.hypot(ext.y);
                        ext.x = r;
                        ext.y = r;
                    }
                }
            }
            SdfModifier::Bend { .. } => {
                let r = ext.length();
                ext = ext.max(Vec3::splat(r));
            }
            SdfModifier::Taper { axis, factor } => {
                let f = if factor.is_finite() {
                    factor.abs().clamp(0.0, 2.5)
                } else {
                    0.0
                };
                let mult = (1.0 + f * ext.max_element()).clamp(1.0, 5.0);
                match axis {
                    SdfAxis::X => {
                        ext.y *= mult;
                        ext.z *= mult;
                    }
                    SdfAxis::Y => {
                        ext.x *= mult;
                        ext.z *= mult;
                    }
                    SdfAxis::Z => {
                        ext.x *= mult;
                        ext.y *= mult;
                    }
                }
            }
            SdfModifier::OnionShell { thickness } => {
                ext += Vec3::splat(safe_pos(thickness, 0.0, 5.0, 0.05));
            }
            SdfModifier::Round { radius } => {
                ext += Vec3::splat(safe_pos(radius, 0.0, 5.0, 0.0));
            }
            SdfModifier::RepeatFinite { spacing, count } => {
                for a in 0..3 {
                    let cnt = count[a].clamp(1, MAX_SDF_REPEAT_PER_AXIS);
                    if cnt > 1 {
                        let sp = safe_pos(spacing[a], 1e-3, 100.0, 1.0);
                        ext[a] += sp * ((cnt - 1) as f32 * 0.5);
                    }
                }
            }
            SdfModifier::RadialArray {
                axis,
                radius_offset,
                ..
            } => {
                let r_off = if radius_offset.is_finite() {
                    radius_offset.abs().min(50.0)
                } else {
                    0.0
                };
                match axis {
                    SdfAxis::X => {
                        let r = (ext.y + r_off).hypot(ext.z);
                        ext.y = r;
                        ext.z = r;
                    }
                    SdfAxis::Y => {
                        let r = (ext.x + r_off).hypot(ext.z);
                        ext.x = r;
                        ext.z = r;
                    }
                    SdfAxis::Z => {
                        let r = (ext.x + r_off).hypot(ext.y);
                        ext.x = r;
                        ext.y = r;
                    }
                }
            }
            SdfModifier::DisplaceNoise { amplitude, .. } => {
                ext += Vec3::splat(safe_pos(amplitude.abs(), 0.0, 2.0, 0.0));
            }
            SdfModifier::VoxelSurface { cell_size, .. } => {
                ext += Vec3::splat(safe_pos(cell_size, 0.02, 4.0, 0.16));
            }
            SdfModifier::FacetedSurface { facet_size, .. } => {
                ext += Vec3::splat(safe_pos(facet_size, 0.04, 4.0, 0.28) * 0.5);
            }
        }
    }
    ext.clamp(Vec3::splat(0.02), Vec3::splat(40.0))
}

#[inline]
pub fn smooth_min(a: f32, b: f32, k: f32) -> (f32, f32) {
    if !k.is_finite() || k <= 1e-5 {
        return if a < b { (a, 0.0) } else { (b, 1.0) };
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    let d = b * (1.0 - h) + a * h - k * h * (1.0 - h);
    (d, 1.0 - h)
}

#[inline]
pub fn smooth_sub(a: f32, b: f32, k: f32) -> f32 {
    if !k.is_finite() || k <= 1e-5 {
        return a.max(-b);
    }
    let h = (0.5 - 0.5 * (a + b) / k).clamp(0.0, 1.0);
    a * (1.0 - h) + (-b) * h + k * h * (1.0 - h)
}

#[inline]
pub fn smooth_intersect(a: f32, b: f32, k: f32) -> (f32, f32) {
    if !k.is_finite() || k <= 1e-5 {
        return if a > b { (a, 0.0) } else { (b, 1.0) };
    }
    let h = (0.5 - 0.5 * (b - a) / k).clamp(0.0, 1.0);
    let d = b * (1.0 - h) + a * h + k * h * (1.0 - h);
    (d, 1.0 - h)
}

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
    }

    #[test]
    fn box_sdf_boundaries() {
        let b = SdfShape::Box {
            half_extents: [1.0, 2.0, 3.0],
        };
        assert!((b.distance(Vec3::new(1.0, 0.0, 0.0))).abs() < 1e-5);
        assert!((b.distance(Vec3::ZERO) + 1.0).abs() < 1e-5);
    }

    #[test]
    fn all_seven_new_sdf_primitives_evaluate_accurately() {
        // 1. RoundedCone: bottom radius 0.5 at y=-0.5, top radius 0.2 at y=+0.5
        let rc = SdfShape::RoundedCone {
            r1: 0.5,
            r2: 0.2,
            height: 1.0,
        };
        assert!(rc.distance(Vec3::ZERO) < 0.0);
        assert!((rc.distance(Vec3::new(0.5, -0.5, 0.0))).abs() < 1e-4);
        assert!((rc.distance(Vec3::new(0.0, 0.7, 0.0))).abs() < 1e-4);

        // 2. HexPrism
        let hp = SdfShape::HexPrism {
            radius: 0.5,
            half_height: 0.8,
        };
        assert!(hp.distance(Vec3::ZERO) < -0.4);
        assert!((hp.distance(Vec3::new(0.0, 0.8, 0.0))).abs() < 1e-4);
        assert!(hp.distance(Vec3::new(2.0, 0.0, 0.0)) > 1.0);

        // 3. Pyramid
        let py = SdfShape::Pyramid {
            half_width: 0.5,
            height: 1.0,
        };
        assert!(py.distance(Vec3::new(0.0, -0.2, 0.0)) < 0.0);
        assert!((py.distance(Vec3::new(0.0, 0.5, 0.0))).abs() < 1e-4);
        assert!(py.distance(Vec3::new(0.0, 1.5, 0.0)) > 0.9);

        // 4. Link
        let lk = SdfShape::Link {
            length: 0.3,
            r1: 0.4,
            r2: 0.1,
        };
        assert!(lk.distance(Vec3::new(0.4, 0.0, 0.0)) < -0.05);
        assert!(lk.distance(Vec3::ZERO) > 0.2);

        // 5. SplineTube (tapered L-shaped vine)
        let st = SdfShape::SplineTube {
            points: vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            radii: vec![0.2, 0.15, 0.1],
            closed: false,
        };
        assert!((st.distance(Vec3::new(0.2, 0.0, 0.0))).abs() < 1e-4);
        assert!((st.distance(Vec3::new(1.1, 1.0, 0.0))).abs() < 1e-4);
        assert!(st.distance(Vec3::new(0.5, 1.0, 0.0)) < -0.1);

        // 6. LatheProfile (goblet)
        let lp = SdfShape::LatheProfile {
            points: vec![
                [0.4, -0.5],
                [0.12, -0.3],
                [0.12, 0.1],
                [0.45, 0.5],
            ],
        };
        assert!(lp.distance(Vec3::new(0.0, 0.0, 0.0)) < 0.0);
        assert!(lp.distance(Vec3::new(1.0, 0.0, 0.0)) > 0.5);

        // 7. ExtrudePolygon (unit square in XY extruded along Z)
        let ep = SdfShape::ExtrudePolygon {
            points: vec![[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
            half_depth: 0.2,
            bevel: 0.05,
        };
        assert!(ep.distance(Vec3::ZERO) < -0.2);
        assert!((ep.distance(Vec3::new(0.0, 0.0, 0.25))).abs() < 1e-4);
    }

    #[test]
    fn sdf_modifiers_symmetry_onion_array_noise_and_adversarial_empty_inputs() {
        let base = SdfShape::Box {
            half_extents: [0.3, 0.6, 0.3],
        };
        // Mirror symmetry across X
        let mods_mirror = vec![SdfModifier::Mirror {
            axes: [true, false, false],
            offset: [0.6, 0.0, 0.0],
        }];
        let d_pos = eval_shape_with_modifiers(&base, &mods_mirror, Vec3::new(0.6, 0.0, 0.0));
        let d_neg = eval_shape_with_modifiers(&base, &mods_mirror, Vec3::new(-0.6, 0.0, 0.0));
        assert!((d_pos - d_neg).abs() < 1e-5 && d_pos < -0.2);

        // OnionShell turns interior center positive (hollow!)
        let mods_onion = vec![SdfModifier::OnionShell { thickness: 0.05 }];
        let d_center = eval_shape_with_modifiers(&base, &mods_onion, Vec3::ZERO);
        let d_wall = eval_shape_with_modifiers(&base, &mods_onion, Vec3::new(0.3, 0.0, 0.0));
        assert!(d_center > 0.2, "onion center must be hollow, got {d_center}");
        assert!(d_wall < 0.0, "onion wall must be solid, got {d_wall}");

        // RadialArray + Twist + DisplaceNoise stay finite with Lipschitz compensation < 1
        let mods_combo = vec![
            SdfModifier::Twist {
                axis: SdfAxis::Y,
                strength: 2.0,
            },
            SdfModifier::RadialArray {
                axis: SdfAxis::Y,
                count: 6,
                radius_offset: 0.8,
            },
            SdfModifier::DisplaceNoise {
                amplitude: 0.05,
                frequency: 4.0,
                octaves: 3,
                seed: 42,
            },
        ];
        assert!(lipschitz_factor(&mods_combo) < 1.0);
        let d_combo = eval_shape_with_modifiers(&base, &mods_combo, Vec3::new(0.8, 0.0, 0.0));
        assert!(d_combo.is_finite());

        // SmoothIntersect
        let (si, _) = smooth_intersect(-0.2, -0.2, 0.1);
        assert!(si > -0.2 && si < 0.0);

        // Adversarial empty / NaN / extreme counts never panic
        let empty_tube = SdfShape::SplineTube {
            points: vec![],
            radii: vec![],
            closed: true,
        };
        assert!(empty_tube.distance(Vec3::ZERO).is_finite());
        assert!(empty_tube.distance(Vec3::NAN).is_finite());
        let huge_repeat = vec![SdfModifier::RepeatFinite {
            spacing: [0.5, 0.5, 0.5],
            count: [999_999, 999_999, 999_999],
        }];
        let b = bounds_with_modifiers(&base, &huge_repeat);
        assert!(b.is_finite() && b.max_element() <= 40.0);

        // Regression: RoundedCone with |r1 - r2| > height stays finite and positive far outside
        let deg_cone = SdfShape::RoundedCone {
            r1: 1.5,
            r2: 0.1,
            height: 0.5,
        };
        let d_far = deg_cone.distance(Vec3::new(0.0, 10.0, 0.0));
        assert!(d_far.is_finite() && d_far > 8.0, "degenerate cone far dist={d_far}");

        // Regression: Bend around Y rotates (x, z) while keeping y invariant; Bend around Z rotates (x, y)
        let bend_y = vec![SdfModifier::Bend {
            axis: SdfAxis::Y,
            curvature: 1.0,
        }];
        let bend_z = vec![SdfModifier::Bend {
            axis: SdfAxis::Z,
            curvature: 1.0,
        }];
        let p_test = Vec3::new(0.4, 0.25, 0.35);
        let dy = eval_shape_with_modifiers(&base, &bend_y, p_test);
        let dz = eval_shape_with_modifiers(&base, &bend_z, p_test);
        assert!(dy.is_finite() && dz.is_finite() && (dy - dz).abs() > 1e-3);

        // Regression: NaN smooth factor falls back cleanly
        let (sn_min, _) = smooth_min(-0.3, 0.2, f32::NAN);
        let sn_sub = smooth_sub(-0.3, 0.2, f32::NAN);
        let (sn_int, _) = smooth_intersect(-0.3, 0.2, f32::NAN);
        assert!(sn_min.is_finite() && sn_sub.is_finite() && sn_int.is_finite());
    }
}
