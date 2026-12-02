use crate::biome::TrailReaction;
use crate::grid::HeightfieldGrid;
use engine_core::render_settings::{AnimMode, FootprintShape};
use engine_splat::types::{SplatGpu, covariance_from_basis, tangent_basis};
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Procedural pixel-art foliage / prop scatter archetypes emitted natively as chunk splats
/// (aligned with Ink Studio `K.foliage` / `K.scatter`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScatterKind {
    #[default]
    GrassTuft,
    Pebble,
    Reed,
    Bush,
    PineTree,
}

/// Deterministic habitat scatter rule filtering by biome ID, slope, elevation, and water clearance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScatterRule {
    pub name: String,
    #[serde(default)]
    pub kind: ScatterKind,
    /// Biome ID this rule spawns on (`0 = Grass`, `3 = SandShore`, `2 = RockCliff`, etc.).
    pub biome_id: u8,
    /// Probability `[0, 1]` per eligible cell (scaled by `TerrainGenConfig.scatter_density`).
    #[serde(default = "default_density")]
    pub density: f32,
    #[serde(default = "default_max_slope")]
    pub max_slope_deg: f32,
    #[serde(default = "default_scale")]
    pub scale: f32,
    #[serde(default = "default_color")]
    pub color: [u8; 3],
    #[serde(default = "default_ramp")]
    pub ramp_id: u8,
    /// Minimum height above `water_level` (negative allows shallow shoreline reeds!).
    #[serde(default = "default_water_clearance")]
    pub min_above_water: f32,
    /// Maximum height above `water_level` (optional cap for shoreline reeds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_above_water: Option<f32>,
}

fn default_density() -> f32 {
    0.22
}
fn default_max_slope() -> f32 {
    28.0
}
fn default_scale() -> f32 {
    1.0
}
fn default_color() -> [u8; 3] {
    [94, 206, 98]
}
fn default_ramp() -> u8 {
    1
}
fn default_water_clearance() -> f32 {
    0.04
}

pub fn default_scatter_rules() -> Vec<ScatterRule> {
    vec![
        ScatterRule {
            name: "MeadowGrass".into(),
            kind: ScatterKind::GrassTuft,
            biome_id: 0,
            density: 0.28,
            max_slope_deg: 28.0,
            scale: 1.0,
            color: [98, 210, 96],
            ramp_id: 1,
            min_above_water: 0.06,
            max_above_water: None,
        },
        ScatterRule {
            name: "ShoreReeds".into(),
            kind: ScatterKind::Reed,
            biome_id: 3,
            density: 0.20,
            max_slope_deg: 22.0,
            scale: 1.0,
            color: [118, 186, 84],
            ramp_id: 1,
            min_above_water: -0.05,
            max_above_water: Some(0.22),
        },
        ScatterRule {
            name: "ValleyPebbles".into(),
            kind: ScatterKind::Pebble,
            biome_id: 1,
            density: 0.14,
            max_slope_deg: 32.0,
            scale: 0.9,
            color: [132, 140, 156],
            ramp_id: 2,
            min_above_water: 0.02,
            max_above_water: None,
        },
        ScatterRule {
            name: "HighlandPines".into(),
            kind: ScatterKind::PineTree,
            biome_id: 0,
            density: 0.028,
            max_slope_deg: 24.0,
            scale: 1.0,
            color: [38, 124, 74],
            ramp_id: 1,
            min_above_water: 0.25,
            max_above_water: None,
        },
    ]
}

#[inline]
fn cell_hash(ix: u32, iz: u32, rule_idx: usize, seed: u32) -> u32 {
    let mut x = ix
        .wrapping_mul(374_761_393)
        .wrapping_add(iz.wrapping_mul(668_265_263))
        .wrapping_add((rule_idx as u32).wrapping_mul(1_442_695_041))
        .wrapping_add(seed.wrapping_mul(2_246_822_519));
    x = (x ^ (x >> 13)).wrapping_mul(1_274_126_177);
    x ^ (x >> 16)
}

#[inline]
fn hash_f32(h: u32) -> f32 {
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

/// Emit deterministic scatter splats for a single terrain cell `(ix, iz)` inside a chunk bake.
#[allow(clippy::too_many_arguments)]
pub fn emit_cell_scatter(
    grid: &HeightfieldGrid,
    ix: u32,
    iz: u32,
    base_pos: Vec3,
    normal: Vec3,
    slope_deg: f32,
    biome_id: u8,
    rules: &[ScatterRule],
    density_mult: f32,
    seed: u32,
    outline_group_id: u16,
    max_splats: usize,
    splats_out: &mut Vec<SplatGpu>,
    reactions_out: &mut Vec<u8>,
) {
    if !density_mult.is_finite() || density_mult <= 1e-4 || rules.is_empty() {
        return;
    }
    let wl = grid.water_level;
    let cs = grid.cell_size;

    for (ri, rule) in rules.iter().enumerate() {
        let needed = match rule.kind {
            ScatterKind::PineTree => 4,
            _ => 1,
        };
        if splats_out.len().saturating_add(needed) > max_splats {
            break;
        }
        if rule.biome_id != biome_id {
            continue;
        }
        let max_slope = if rule.max_slope_deg.is_finite() {
            rule.max_slope_deg.clamp(0.0, 90.0)
        } else {
            continue;
        };
        if slope_deg > max_slope {
            continue;
        }
        if let Some(water_y) = wl {
            let above = base_pos.y - water_y;
            let min_aw = if rule.min_above_water.is_finite() {
                rule.min_above_water
            } else {
                continue;
            };
            if above < min_aw {
                continue;
            }
            if let Some(max_a) = rule.max_above_water {
                if !max_a.is_finite() || above > max_a {
                    continue;
                }
            }
        }
        if !rule.density.is_finite() || rule.density <= 0.0 || !rule.scale.is_finite() || rule.scale <= 0.0 {
            continue;
        }
        let h0 = cell_hash(ix, iz, ri, seed);
        let prob = (rule.density * density_mult).clamp(0.0, 0.95);
        if hash_f32(h0) > prob {
            continue;
        }
        let h1 = h0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let h2 = h1.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let jx = (hash_f32(h1) - 0.5) * cs * 0.65;
        let jz = (hash_f32(h2) - 0.5) * cs * 0.65;
        let lx = base_pos.x + jx;
        let lz = base_pos.z + jz;
        let ly = grid.sample_height(lx, lz);
        let pos = Vec3::new(lx, ly, lz);
        let s = rule.scale.clamp(0.3, 3.0) * (0.85 + 0.3 * hash_f32(h2 ^ 0x5A5A_1234));
        let phase = hash_f32(h1 ^ 0xA5A5_5678) * std::f32::consts::TAU;

        match rule.kind {
            ScatterKind::GrassTuft => {
                let blade_h = cs * 0.72 * s;
                let blade_r = cs * 0.28 * s;
                let cov = covariance_from_basis(Vec3::X, Vec3::Y, Vec3::Z, blade_r, blade_h, blade_r);
                splats_out.push(SplatGpu::new(
                    pos + Vec3::Y * (blade_h * 0.55),
                    0.96,
                    cov,
                    rule.color,
                    rule.ramp_id,
                    outline_group_id,
                    FootprintShape::Diamond,
                    0,
                    normal,
                    AnimMode::WindSway,
                    phase,
                    2.2,
                    0.045,
                ));
                reactions_out.push(TrailReaction::PressGrass as u8);
            }
            ScatterKind::Reed => {
                let reed_h = cs * 1.15 * s;
                let reed_r = cs * 0.20 * s;
                let cov = covariance_from_basis(Vec3::X, Vec3::Y, Vec3::Z, reed_r, reed_h, reed_r);
                splats_out.push(SplatGpu::new(
                    pos + Vec3::Y * (reed_h * 0.65),
                    0.96,
                    cov,
                    rule.color,
                    rule.ramp_id,
                    outline_group_id,
                    FootprintShape::Diamond,
                    0,
                    Vec3::Y,
                    AnimMode::WindSway,
                    phase,
                    2.6,
                    0.06,
                ));
                reactions_out.push(TrailReaction::PressGrass as u8);
            }
            ScatterKind::Pebble => {
                let (t1, t2) = tangent_basis(normal);
                let r = cs * 0.28 * s;
                let cov = covariance_from_basis(t1, t2, normal, r, r * 0.82, r * 0.52);
                splats_out.push(SplatGpu::new(
                    pos + normal * (r * 0.35),
                    0.98,
                    cov,
                    rule.color,
                    rule.ramp_id,
                    outline_group_id,
                    FootprintShape::Square,
                    0,
                    normal,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                reactions_out.push(TrailReaction::None as u8);
            }
            ScatterKind::Bush => {
                let r = cs * 0.62 * s;
                let cov = covariance_from_basis(Vec3::X, Vec3::Y, Vec3::Z, r, r * 0.78, r);
                splats_out.push(SplatGpu::new(
                    pos + Vec3::Y * (r * 0.55),
                    0.98,
                    cov,
                    rule.color,
                    rule.ramp_id,
                    outline_group_id.saturating_add(1),
                    FootprintShape::HardDisc,
                    0,
                    Vec3::Y,
                    AnimMode::WindSway,
                    phase,
                    1.6,
                    0.03,
                ));
                reactions_out.push(TrailReaction::PressGrass as u8);
            }
            ScatterKind::PineTree => {
                // Trunk splat + 3 stacked pixel-art foliage tiers!
                let trunk_h = cs * 1.15 * s;
                let trunk_r = cs * 0.26 * s;
                let trunk_cov = covariance_from_basis(
                    Vec3::X,
                    Vec3::Y,
                    Vec3::Z,
                    trunk_r,
                    trunk_h,
                    trunk_r,
                );
                let tree_outline = outline_group_id.saturating_add(2);
                splats_out.push(SplatGpu::new(
                    pos + Vec3::Y * (trunk_h * 0.55),
                    0.98,
                    trunk_cov,
                    [116, 72, 48],
                    4,
                    tree_outline,
                    FootprintShape::Square,
                    0,
                    Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                reactions_out.push(TrailReaction::None as u8);

                for tier in 0..3u32 {
                    let frac = tier as f32 / 2.0;
                    let tier_r = cs * (1.20 - frac * 0.55) * s;
                    let tier_h = cs * 0.58 * s;
                    let tier_y = trunk_h * 0.85 + (tier as f32) * (cs * 0.85 * s);
                    let shade = 1.0 + frac * 0.14;
                    let c = [
                        (rule.color[0] as f32 * shade).clamp(0.0, 255.0) as u8,
                        (rule.color[1] as f32 * shade).clamp(0.0, 255.0) as u8,
                        (rule.color[2] as f32 * shade).clamp(0.0, 255.0) as u8,
                    ];
                    let fcov = covariance_from_basis(
                        Vec3::X,
                        Vec3::Y,
                        Vec3::Z,
                        tier_r,
                        tier_h,
                        tier_r,
                    );
                    splats_out.push(SplatGpu::new(
                        pos + Vec3::Y * tier_y,
                        0.98,
                        fcov,
                        c,
                        rule.ramp_id,
                        tree_outline,
                        FootprintShape::HardDisc,
                        0,
                        Vec3::Y,
                        AnimMode::WindSway,
                        phase + tier as f32 * 0.5,
                        1.5,
                        0.025 + frac * 0.02,
                    ));
                    reactions_out.push(TrailReaction::None as u8);
                }
            }
        }
    }
}
