use crate::generator::smoothstep;
use crate::grid::{DirtyRect, HeightfieldGrid, sanitize_f32};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Terrain editing brush operation mode (Studio Viewport Brush, CLI `splax terrain sculpt/paint`, Luau `stamp_crater`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TerrainBrushKind {
    #[default]
    Raise,
    Lower,
    Smooth,
    Flatten,
    Terrace,
    PaintBiome,
    PaintFlow,
    /// Gameplay / VFX impact crater with raised outer rim and sunken inner bowl.
    StampCrater,
}

/// Complete serializable brush stroke payload used by `EngineCommand::TerrainBrushStroke`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TerrainBrushOp {
    pub kind: TerrainBrushKind,
    /// Brush center in terrain local XZ coordinates.
    pub center_xz: [f32; 2],
    #[serde(default = "default_radius")]
    pub radius: f32,
    #[serde(default = "default_strength")]
    pub strength: f32,
    /// Optional target height for `Flatten` (defaults to center height if `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_height: Option<f32>,
    /// Target biome ID for `PaintBiome` (or inner scorched biome for `StampCrater`).
    #[serde(default)]
    pub biome_id: u8,
    /// Flow vector `(fx, fz)` for `PaintFlow`.
    #[serde(default)]
    pub flow_vec: [f32; 2],
    /// Vertical terrace step spacing for `Terrace`.
    #[serde(default = "default_terrace_step")]
    pub terrace_step: f32,
}

fn default_radius() -> f32 {
    1.2
}
fn default_strength() -> f32 {
    0.35
}
fn default_terrace_step() -> f32 {
    0.35
}

impl Default for TerrainBrushOp {
    fn default() -> Self {
        Self {
            kind: TerrainBrushKind::Raise,
            center_xz: [0.0, 0.0],
            radius: default_radius(),
            strength: default_strength(),
            target_height: None,
            biome_id: 0,
            flow_vec: [1.0, 0.0],
            terrace_step: default_terrace_step(),
        }
    }
}

/// Result of applying a brush stroke directly onto a `HeightfieldGrid`.
#[derive(Clone, Debug, Default)]
pub struct BrushStrokeResult {
    pub modified_vertices: Vec<u32>,
    pub dirty_chunks: Vec<(u32, u32)>,
    /// Inclusive vertex-coordinate bounding box (with 1-cell normal halo) for incremental `GpuTerrainField` uploads.
    pub dirty_rect: Option<DirtyRect>,
}

/// Apply one `TerrainBrushOp` onto `grid` and return the exact modified vertex indices and
/// dirty chunk coordinates (including 1-cell border halos so chunk-seam normals & cliffs stay seamless!).
pub fn apply_brush_to_grid(
    grid: &mut HeightfieldGrid,
    op: &TerrainBrushOp,
    max_biome_id: u8,
) -> BrushStrokeResult {
    if !op.center_xz[0].is_finite()
        || !op.center_xz[1].is_finite()
        || !op.radius.is_finite()
        || op.radius <= 0.0
        || !op.strength.is_finite()
        || op.strength <= 1e-6
    {
        return BrushStrokeResult::default();
    }
    let radius = op.radius.clamp(0.05, 32.0);
    let strength = op.strength.clamp(0.0, 10.0);
    let cx = op.center_xz[0];
    let cz = op.center_xz[1];

    let min_ix = (((cx - radius - grid.origin_x()) / grid.cell_size).floor() as i32)
        .clamp(0, (grid.grid_x - 1) as i32) as u32;
    let max_ix = (((cx + radius - grid.origin_x()) / grid.cell_size).ceil() as i32)
        .clamp(0, (grid.grid_x - 1) as i32) as u32;
    let min_iz = (((cz - radius - grid.origin_z()) / grid.cell_size).floor() as i32)
        .clamp(0, (grid.grid_z - 1) as i32) as u32;
    let max_iz = (((cz + radius - grid.origin_z()) / grid.cell_size).ceil() as i32)
        .clamp(0, (grid.grid_z - 1) as i32) as u32;

    if min_ix > max_ix || min_iz > max_iz {
        return BrushStrokeResult::default();
    }

    let snapshot_h = if matches!(op.kind, TerrainBrushKind::Smooth) {
        Some(grid.heights.clone())
    } else {
        None
    };
    let flatten_h = op
        .target_height
        .filter(|h| h.is_finite())
        .unwrap_or_else(|| grid.sample_height(cx, cz));
    let terrace_step = sanitize_f32(op.terrace_step, 0.35).clamp(0.05, 4.0);
    let biome_clamped = op.biome_id.min(max_biome_id);
    let flow_target = [
        sanitize_f32(op.flow_vec[0], 0.0).clamp(-12.0, 12.0),
        sanitize_f32(op.flow_vec[1], 0.0).clamp(-12.0, 12.0),
    ];

    let mut modified_vertices = Vec::new();
    let mut dirty_chunk_set: BTreeSet<(u32, u32)> = BTreeSet::new();
    let (chunks_x, chunks_z) = grid.chunk_counts();
    let ck = grid.chunk_size.max(1);

    for iz in min_iz..=max_iz {
        for ix in min_ix..=max_ix {
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            let dx = lx - cx;
            let dz = lz - cz;
            let dist = (dx * dx + dz * dz).sqrt();
            if dist > radius {
                continue;
            }
            let u = (dist / radius).clamp(0.0, 1.0);
            let falloff = 1.0 - smoothstep(0.0, 1.0, u);
            let idx = grid.idx(ix, iz);
            let mut changed = false;

            match op.kind {
                TerrainBrushKind::Raise => {
                    grid.heights[idx] = (grid.heights[idx] + strength * falloff).clamp(-32.0, 32.0);
                    changed = true;
                }
                TerrainBrushKind::Lower => {
                    grid.heights[idx] = (grid.heights[idx] - strength * falloff).clamp(-32.0, 32.0);
                    changed = true;
                }
                TerrainBrushKind::Smooth => {
                    if let Some(ref src) = snapshot_h {
                        let gx = grid.grid_x as i32;
                        let gz = grid.grid_z as i32;
                        let mut sum = 0.0f32;
                        let mut count = 0.0f32;
                        for oz in -1..=1 {
                            for ox in -1..=1 {
                                let nx = (ix as i32 + ox).clamp(0, gx - 1) as u32;
                                let nz = (iz as i32 + oz).clamp(0, gz - 1) as u32;
                                sum += src[grid.idx(nx, nz)];
                                count += 1.0;
                            }
                        }
                        let avg = sum / count.max(1.0);
                        let w = (strength * falloff).clamp(0.0, 1.0);
                        grid.heights[idx] = grid.heights[idx] + (avg - grid.heights[idx]) * w;
                        changed = true;
                    }
                }
                TerrainBrushKind::Flatten => {
                    let w = (strength * falloff).clamp(0.0, 1.0);
                    grid.heights[idx] = grid.heights[idx] + (flatten_h - grid.heights[idx]) * w;
                    changed = true;
                }
                TerrainBrushKind::Terrace => {
                    let snapped = (grid.heights[idx] / terrace_step).round() * terrace_step;
                    let w = (strength * falloff).clamp(0.0, 1.0);
                    grid.heights[idx] = grid.heights[idx] + (snapped - grid.heights[idx]) * w;
                    changed = true;
                }
                TerrainBrushKind::PaintBiome => {
                    if u <= 0.92 {
                        grid.biomes[idx] = biome_clamped;
                        changed = true;
                    }
                }
                TerrainBrushKind::PaintFlow => {
                    let w = (strength * falloff).clamp(0.0, 1.0);
                    grid.flow[idx][0] += (flow_target[0] - grid.flow[idx][0]) * w;
                    grid.flow[idx][1] += (flow_target[1] - grid.flow[idx][1]) * w;
                    changed = true;
                }
                TerrainBrushKind::StampCrater => {
                    // Bowl depression inside u < 0.72 + subtle raised ejecta rim in [0.72, 1.0]
                    let bowl = if u < 0.72 {
                        let k = 1.0 - (u / 0.72) * (u / 0.72);
                        -strength * k
                    } else {
                        let r_u = (u - 0.72) / 0.28;
                        let rim = (r_u * std::f32::consts::PI).sin();
                        strength * 0.22 * rim
                    };
                    grid.heights[idx] = (grid.heights[idx] + bowl).clamp(-32.0, 32.0);
                    if u < 0.65 && biome_clamped <= max_biome_id {
                        grid.biomes[idx] = biome_clamped;
                    }
                    changed = true;
                }
            }

            if changed {
                modified_vertices.push(idx as u32);
                // Exact bijection with `chunk_content_hash`'s `[x0-1 ..= x1+1]` halo (covers +X/+Z cliff fill neighbors!)
                let c_min_x = (ix.saturating_sub(2) / ck).min(chunks_x - 1);
                let c_max_x = ((ix + 1) / ck).min(chunks_x - 1);
                let c_min_z = (iz.saturating_sub(2) / ck).min(chunks_z - 1);
                let c_max_z = ((iz + 1) / ck).min(chunks_z - 1);
                for cz_i in c_min_z..=c_max_z {
                    for cx_i in c_min_x..=c_max_x {
                        dirty_chunk_set.insert((cx_i, cz_i));
                    }
                }
            }
        }
    }

    let dirty_rect = if modified_vertices.is_empty() {
        None
    } else {
        Some(DirtyRect::new(min_ix, min_iz, max_ix, max_iz).expand_halo(1, grid.grid_x, grid.grid_z))
    };

    BrushStrokeResult {
        modified_vertices,
        dirty_chunks: dirty_chunk_set.into_iter().collect(),
        dirty_rect,
    }
}
