use crate::generator::smoothstep;
use crate::grid::{HeightfieldGrid, sanitize_f32};
use glam::Vec2;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Carving/stamping behavior of a 2D Catmull-Rom `TerrainSpline`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TerrainSplineKind {
    /// Smoothly flattens along path profile and paints road biome (`DirtPath`).
    #[default]
    Road,
    /// Carves a sunken river channel below `water_level`, paints `RiverBed`, and writes Flow Map velocity.
    River,
    /// Raises a scenic ridge or embankment along the spline.
    Ridge,
}

/// Declarative Catmull-Rom terrain spline (aligned with Ink Studio `TexturedSurface.sweep` & `K.road`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TerrainSpline {
    pub name: String,
    #[serde(default)]
    pub kind: TerrainSplineKind,
    /// Ordered local-space XZ control points `[[x, z], ...]`.
    pub points_xz: Vec<[f32; 2]>,
    /// Optional full 3D parametric spline (`engine_curve::Spline3D`) overriding `points_xz`
    /// with uniform arc-length resampling and per-point width/depth modulation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spline3d: Option<engine_curve::Spline3D>,
    /// Core half-width of the stamped road/river/ridge (world units).
    #[serde(default = "default_width")]
    pub width: f32,
    /// Bank/shoulder falloff width outside `width` (world units).
    #[serde(default = "default_falloff")]
    pub falloff: f32,
    /// Depth (positive lowers for `River`, raises for `Ridge`, smooth target offset for `Road`).
    #[serde(default = "default_depth")]
    pub depth: f32,
    /// Biome ID stamped on the core channel (`1 = DirtPath`, `5 = RiverBed`, `2 = RockCliff`).
    #[serde(default = "default_biome")]
    pub biome_id: u8,
    /// Flow speed written into `HeightfieldGrid.flow` along river tangent (world units/sec).
    #[serde(default = "default_flow_speed")]
    pub flow_speed: f32,
}

fn default_width() -> f32 {
    0.55
}
fn default_falloff() -> f32 {
    0.75
}
fn default_depth() -> f32 {
    0.55
}
fn default_biome() -> u8 {
    1
}
fn default_flow_speed() -> f32 {
    1.8
}

impl Default for TerrainSpline {
    fn default() -> Self {
        Self {
            name: "Spline".into(),
            kind: TerrainSplineKind::Road,
            points_xz: vec![[-2.0, 0.0], [0.0, 0.4], [2.0, -0.2]],
            spline3d: None,
            width: default_width(),
            falloff: default_falloff(),
            depth: default_depth(),
            biome_id: default_biome(),
            flow_speed: default_flow_speed(),
        }
    }
}

/// Resample a Catmull-Rom spline into evenly subdivided `(pos, unit_tangent)` samples.
pub fn sample_catmull_rom(points: &[[f32; 2]], subdivisions_per_seg: usize) -> Vec<(Vec2, Vec2)> {
    let valid: Vec<Vec2> = points
        .iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .map(|p| Vec2::new(p[0], p[1]))
        .collect();
    if valid.len() < 2 {
        return Vec::new();
    }
    let subs = subdivisions_per_seg.clamp(2, 32);
    let mut raw_pts = Vec::with_capacity((valid.len() - 1) * subs + 1);
    let n = valid.len();
    for i in 0..(n - 1) {
        let p0 = if i == 0 { valid[0] } else { valid[i - 1] };
        let p1 = valid[i];
        let p2 = valid[i + 1];
        let p3 = if i + 2 >= n { valid[n - 1] } else { valid[i + 2] };
        let count = if i + 2 == n { subs + 1 } else { subs };
        for s in 0..count {
            let t = s as f32 / subs as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let pos = 0.5
                * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            raw_pts.push(pos);
        }
    }
    let mut out = Vec::with_capacity(raw_pts.len());
    for i in 0..raw_pts.len() {
        let prev = if i == 0 { raw_pts[0] } else { raw_pts[i - 1] };
        let next = if i + 1 >= raw_pts.len() {
            raw_pts[raw_pts.len() - 1]
        } else {
            raw_pts[i + 1]
        };
        let tan = (next - prev).normalize_or_zero();
        out.push((raw_pts[i], if tan.length_squared() > 1e-4 { tan } else { Vec2::X }));
    }
    out
}

/// Stamp a `TerrainSpline` deterministically onto a `HeightfieldGrid` (heights, biomes, and river flow).
pub fn apply_spline(grid: &mut HeightfieldGrid, spline: &TerrainSpline, max_biome_id: u8) {
    let width_default = sanitize_f32(spline.width, 0.55).clamp(0.08, 12.0);
    // Support both full parametric `Spline3D` (arc-length LUT + per-point half-width) and legacy `points_xz`
    let samples: Vec<(Vec2, Vec2, f32)> = if let Some(ref s3) = spline.spline3d {
        let lut = s3.build_lut();
        let step = (grid.cell_size * 0.75).clamp(0.15, 2.0);
        lut.resample_uniform(step)
            .into_iter()
            .map(|sp| {
                let p = Vec2::new(sp.pos[0], sp.pos[2]);
                let t = Vec2::new(sp.tangent[0], sp.tangent[2]).normalize_or_zero();
                let t = if t.length_squared() > 1e-4 { t } else { Vec2::X };
                let hw = (sp.width * 0.5).clamp(0.08, 12.0);
                (p, t, hw)
            })
            .collect()
    } else {
        sample_catmull_rom(&spline.points_xz, 10)
            .into_iter()
            .map(|(p, t)| (p, t, width_default))
            .collect()
    };
    if samples.len() < 2 {
        return;
    }
    let max_width = samples
        .iter()
        .map(|s| s.2)
        .fold(width_default, f32::max);
    let falloff = sanitize_f32(spline.falloff, 0.75).clamp(0.05, 16.0);
    let total_r_max = max_width + falloff;
    let depth = sanitize_f32(spline.depth, 0.55).clamp(-10.0, 10.0);
    let flow_spd = sanitize_f32(spline.flow_speed, 1.8).clamp(0.0, 12.0);
    let biome_clamped = spline.biome_id.min(max_biome_id);

    // Pre-sample smoothed elevation profile along spline for `Road` leveling
    let sample_heights: Vec<f32> = samples
        .iter()
        .map(|(p, _, _)| grid.sample_height(p.x, p.y))
        .collect();
    let mut smooth_heights = sample_heights.clone();
    for _ in 0..3 {
        let prev = smooth_heights.clone();
        for i in 1..(prev.len().saturating_sub(1)) {
            smooth_heights[i] = 0.25 * prev[i - 1] + 0.5 * prev[i] + 0.25 * prev[i + 1];
        }
    }

    // Compute spline bounding box to skip distant cells fast
    let mut min_p = Vec2::splat(f32::INFINITY);
    let mut max_p = Vec2::splat(f32::NEG_INFINITY);
    for (p, _, _) in &samples {
        min_p = min_p.min(*p);
        max_p = max_p.max(*p);
    }
    min_p -= Vec2::splat(total_r_max);
    max_p += Vec2::splat(total_r_max);

    let wl = grid.water_level.unwrap_or(-0.12);
    for iz in 0..grid.grid_z {
        for ix in 0..grid.grid_x {
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            if lx < min_p.x || lx > max_p.x || lz < min_p.y || lz > max_p.y {
                continue;
            }
            let p = Vec2::new(lx, lz);
            // Find closest point on polyline segments
            let mut best_d2 = f32::INFINITY;
            let mut best_tan = Vec2::X;
            let mut best_h = 0.0f32;
            let mut best_w = width_default;
            for i in 0..(samples.len() - 1) {
                let a = samples[i].0;
                let b = samples[i + 1].0;
                let ab = b - a;
                let len2 = ab.length_squared();
                let t = if len2 > 1e-8 {
                    ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let proj = a + ab * t;
                let d2 = p.distance_squared(proj);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_tan = samples[i].1.lerp(samples[i + 1].1, t).normalize_or_zero();
                    best_h = smooth_heights[i] + (smooth_heights[i + 1] - smooth_heights[i]) * t;
                    best_w = samples[i].2 + (samples[i + 1].2 - samples[i].2) * t;
                }
            }
            let width = best_w;
            let total_r = width + falloff;
            let d = best_d2.sqrt();
            if d > total_r {
                continue;
            }
            let core_w = 1.0 - smoothstep(width * 0.7, total_r, d);
            let idx = grid.idx(ix, iz);
            let cur_h = grid.heights[idx];

            match spline.kind {
                TerrainSplineKind::Road => {
                    let target_h = best_h + depth * 0.1;
                    grid.heights[idx] = cur_h + (target_h - cur_h) * core_w;
                    if d <= width {
                        grid.biomes[idx] = biome_clamped;
                    }
                }
                TerrainSplineKind::River => {
                    let bed_h = (wl - depth.abs().max(0.18)).min(cur_h - depth.abs() * 0.35);
                    grid.heights[idx] = cur_h + (bed_h - cur_h) * core_w;
                    if d <= width * 1.15 {
                        grid.biomes[idx] = biome_clamped;
                        let f_scale = flow_spd * (1.0 - 0.35 * (d / (width * 1.15)).clamp(0.0, 1.0));
                        grid.flow[idx] = [best_tan.x * f_scale, best_tan.y * f_scale];
                        grid.moisture[idx] = 255;
                    }
                }
                TerrainSplineKind::Ridge => {
                    grid.heights[idx] = cur_h + depth * core_w;
                    if d <= width * 0.85 {
                        grid.biomes[idx] = biome_clamped;
                    }
                }
            }
        }
    }
}
