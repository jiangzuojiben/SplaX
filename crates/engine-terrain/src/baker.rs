use crate::biome::{BiomeLayer, TrailReaction};
use crate::generator::{TerrainGenConfig, TerrainWaterMode};
use crate::grid::HeightfieldGrid;
use crate::scatter::{ScatterRule, emit_cell_scatter};
use engine_core::render_settings::{AnimMode, FootprintShape};
use engine_splat::types::{SplatGpu, covariance_from_basis, tangent_basis};
use glam::Vec3;

/// Hard per-chunk splat ceiling to guarantee bounded memory & frame time on extreme slopes.
pub const MAX_SPLATS_PER_CHUNK: usize = 32_768;

/// Baked 3DGS splats + per-splat trail reaction codes for a single `(cx, cz)` terrain chunk.
#[derive(Clone, Debug, Default)]
pub struct TerrainChunkBake {
    pub cx: u32,
    pub cz: u32,
    pub splats: Vec<SplatGpu>,
    /// Parallel byte array (`splats.len()`) encoding `TrailReaction as u8` (`0=None, 1=Footprint, 2=PressGrass, 3=WaterRipple`).
    pub trail_reactions: Vec<u8>,
}

#[inline]
fn noise_jitter(ix: u32, iz: u32, seed: u32) -> f32 {
    let mut n = ix
        .wrapping_mul(374_761_393)
        .wrapping_add(iz.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    ((n & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0
}

#[inline]
fn tint_rgb(rgb: [u8; 3], delta: f32) -> [u8; 3] {
    let scale = (1.0 + delta).clamp(0.45, 1.45);
    [
        (rgb[0] as f32 * scale).clamp(0.0, 255.0).round() as u8,
        (rgb[1] as f32 * scale).clamp(0.0, 255.0).round() as u8,
        (rgb[2] as f32 * scale).clamp(0.0, 255.0).round() as u8,
    ]
}

/// Bake a single `(cx, cz)` spatial chunk of a `HeightfieldGrid` into surface-aligned 3D Gaussian Splats:
/// 1) Slope-adapted ground splats with per-biome `FootprintShape` & palette ramp;
/// 2) Automatic vertical cliff-face fill splats where adjacent cells jump steeply (zero cracks!);
/// 3) Ink Studio `K.contour`-style pixel elevation contour ribbons & shoreline foam;
/// 4) Animated water surface splats with Flow Map speed;
/// 5) Deterministic biome/slope foliage & rock scatter splats.
pub fn bake_terrain_chunk(
    grid: &HeightfieldGrid,
    cx: u32,
    cz: u32,
    cfg: &TerrainGenConfig,
    biomes: &[BiomeLayer],
    scatter_rules: &[ScatterRule],
) -> TerrainChunkBake {
    let c = cfg.sanitized();
    let (x0, x1, z0, z1) = grid.chunk_cell_range(cx, cz);
    if x0 >= x1 || z0 >= z1 {
        return TerrainChunkBake {
            cx,
            cz,
            splats: Vec::new(),
            trail_reactions: Vec::new(),
        };
    }

    let est = ((x1 - x0) as usize) * ((z1 - z0) as usize) * 2;
    let mut splats = Vec::with_capacity(est.min(MAX_SPLATS_PER_CHUNK));
    let mut reactions = Vec::with_capacity(est.min(MAX_SPLATS_PER_CHUNK));

    let fallback_biome = BiomeLayer::default();
    let rock_biome_idx = biomes
        .iter()
        .position(|b| b.name.eq_ignore_ascii_case("rockcliff") || b.name.eq_ignore_ascii_case("rock"))
        .unwrap_or(2.min(biomes.len().saturating_sub(1)));
    let rock_biome = biomes.get(rock_biome_idx).unwrap_or(&fallback_biome);

    let cs = grid.cell_size;
    let wl = grid.water_level;
    let base_r = cs * 0.72 * c.splat_scale;

    for iz in z0..z1 {
        for ix in x0..x1 {
            if splats.len() >= MAX_SPLATS_PER_CHUNK {
                break;
            }
            // Cell center in local space
            let (vx0, vz0) = grid.vertex_local_xz(ix, iz);
            let lx = vx0 + 0.5 * cs;
            let lz = vz0 + 0.5 * cs;
            let h = grid.sample_height(lx, lz);
            let normal = grid.sample_normal(lx, lz);
            let slope_deg = normal.y.clamp(-1.0, 1.0).acos().to_degrees();
            // Sample cell's anchor vertex biome directly so border vertices (ix=0 / iz=0) are faithfully baked
            let biome_id = grid.biomes[grid.idx(ix, iz)];
            let biome = biomes.get(biome_id as usize).unwrap_or(&fallback_biome);

            // 1. Primary tangent-aligned ground splat (radius expands gently on slopes to close gaps)
            let slope_stretch = (1.0 / normal.y.max(0.45)).min(1.85);
            let r_tan = base_r * (0.95 + 0.25 * (slope_stretch - 1.0));
            let r_norm = (cs * 0.30).max(0.025);
            let (t1, t2) = tangent_basis(normal);
            let cov = covariance_from_basis(t1, t2, normal, r_tan, r_tan, r_norm);
            let jitter = noise_jitter(ix, iz, c.seed) * biome.color_noise;
            let mut col = tint_rgb(biome.color, jitter);

            // 2. Ink Studio `K.contour` elevation ribbon accent right along terrace/contour lips
            if c.contour_enabled {
                let band = (h / c.contour_step).fract().abs();
                let near_contour = band < 0.08 || band > 0.92;
                let near_shore = wl
                    .map(|wy| (h - wy).abs() < cs * 0.45)
                    .unwrap_or(false);
                if near_shore {
                    // Crisp shoreline foam tint
                    col = [
                        ((col[0] as f32 * 0.45) + 220.0 * 0.55) as u8,
                        ((col[1] as f32 * 0.45) + 242.0 * 0.55) as u8,
                        ((col[2] as f32 * 0.45) + 252.0 * 0.55) as u8,
                    ];
                } else if near_contour && slope_deg > 10.0 {
                    col = tint_rgb(col, -0.14);
                }
            }

            let center = Vec3::new(lx, h, lz);
            splats.push(SplatGpu::new(
                center,
                0.98,
                cov,
                col,
                biome.ramp_id,
                c.outline_group_id,
                biome.footprint,
                0,
                normal,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
            reactions.push(biome.trail_reaction as u8);

            // 3. Automatic vertical cliff-face fill splats when height jumps sharply to +X or +Z neighbor cell
            if c.cliff_fill_enabled {
                let cliff_thresh = cs * 0.55;
                let cells_x = grid.grid_x.saturating_sub(1);
                let cells_z = grid.grid_z.saturating_sub(1);
                let neighbors: [Option<(u32, u32, Vec3)>; 2] = [
                    if ix + 1 < cells_x {
                        Some((ix + 1, iz, Vec3::X))
                    } else {
                        None
                    },
                    if iz + 1 < cells_z {
                        Some((ix, iz + 1, Vec3::Z))
                    } else {
                        None
                    },
                ];
                for (nx, nz, dir) in neighbors.into_iter().flatten() {
                    let (nlx, nlz) = grid.vertex_local_xz(nx, nz);
                    let nh = grid.sample_height(nlx + 0.5 * cs, nlz + 0.5 * cs);
                    let dh = nh - h;
                    if dh.abs() > cliff_thresh {
                        let steps = ((dh.abs() / (cs * 0.65)).ceil() as u32).clamp(1, 14);
                        let face_n = if dh > 0.0 { -dir } else { dir };
                        let (ct1, ct2) = tangent_basis(face_n);
                        let cliff_cov = covariance_from_basis(
                            ct1,
                            ct2,
                            face_n,
                            base_r * 0.85,
                            base_r * 0.85,
                            (cs * 0.28).max(0.025),
                        );
                        let mid_x = lx + dir.x * (0.5 * cs);
                        let mid_z = lz + dir.z * (0.5 * cs);
                        let low_y = h.min(nh);
                        let span_y = dh.abs();
                        for s_i in 1..=steps {
                            if splats.len() >= MAX_SPLATS_PER_CHUNK {
                                break;
                            }
                            let frac = (s_i as f32) / ((steps + 1) as f32);
                            let cy = low_y + span_y * frac;
                            let cj = noise_jitter(ix ^ s_i, iz.wrapping_add(s_i * 7), c.seed)
                                * rock_biome.color_noise;
                            splats.push(SplatGpu::new(
                                Vec3::new(mid_x, cy, mid_z),
                                0.99,
                                cliff_cov,
                                tint_rgb(rock_biome.color, cj - 0.06),
                                rock_biome.ramp_id,
                                c.outline_group_id,
                                rock_biome.footprint,
                                0,
                                face_n,
                                AnimMode::Static,
                                0.0,
                                0.0,
                                0.0,
                            ));
                            reactions.push(TrailReaction::None as u8);
                        }
                    }
                }
            }

            // 4. Legacy water surface layer where terrain dips below `water_level`
            //    (skipped when `water_mode == ExternalWaterSystem` so `engine-water` renders cleanly!)
            if c.water_mode == TerrainWaterMode::LegacyBakedWater {
                if let Some(water_y) = wl {
                    if h < water_y - 0.01 && splats.len() < MAX_SPLATS_PER_CHUNK {
                        let depth = (water_y - h).clamp(0.0, 2.5);
                        let flow = grid.sample_flow(lx, lz);
                        let flow_spd = (flow[0] * flow[0] + flow[1] * flow[1]).sqrt();
                        // Shallow foam/turquoise -> deep cobalt pixel palette gradient
                        let shallow_t = (depth / 0.85).clamp(0.0, 1.0);
                        let foam = if depth < 0.14 { 0.45 } else { 0.0 };
                        let r = ((74.0 * (1.0 - shallow_t) + 28.0 * shallow_t) * (1.0 - foam)
                            + 210.0 * foam) as u8;
                        let g = ((204.0 * (1.0 - shallow_t) + 114.0 * shallow_t) * (1.0 - foam)
                            + 244.0 * foam) as u8;
                        let b = ((238.0 * (1.0 - shallow_t) + 196.0 * shallow_t) * (1.0 - foam)
                            + 255.0 * foam) as u8;
                        let water_cov = covariance_from_basis(
                            Vec3::X,
                            Vec3::Z,
                            Vec3::Y,
                            base_r * 1.16,
                            base_r * 1.16,
                            (cs * 0.18).max(0.02),
                        );
                        let phase = (lx * 1.9 + lz * 1.3) + noise_jitter(ix, iz, c.seed ^ 0x5555) * 0.4;
                        splats.push(SplatGpu::new(
                            Vec3::new(lx, water_y, lz),
                            0.92,
                            water_cov,
                            [r, g, b],
                            3,
                            c.outline_group_id.saturating_add(3),
                            FootprintShape::Square,
                            0,
                            Vec3::Y,
                            AnimMode::BobFloat,
                            phase,
                            1.8 + flow_spd * 0.8,
                            0.022 + (flow_spd * 0.008).min(0.025),
                        ));
                        reactions.push(TrailReaction::WaterRipple as u8);
                    }
                }
            }

            // 5. Procedural biome/slope scatter (grass tufts, reeds, pebbles, pixel pines)
            if c.scatter_enabled && splats.len() < MAX_SPLATS_PER_CHUNK {
                emit_cell_scatter(
                    grid,
                    ix,
                    iz,
                    center,
                    normal,
                    slope_deg,
                    biome_id,
                    scatter_rules,
                    c.scatter_density,
                    c.seed,
                    c.outline_group_id,
                    MAX_SPLATS_PER_CHUNK,
                    &mut splats,
                    &mut reactions,
                );
            }
        }
    }

    TerrainChunkBake {
        cx,
        cz,
        splats,
        trail_reactions: reactions,
    }
}
