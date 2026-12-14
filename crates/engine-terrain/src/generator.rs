use crate::biome::BiomeLayer;
use crate::grid::{HeightfieldGrid, MAX_CELL_SIZE, MAX_CHUNK_SIZE, MAX_GRID_DIM, MIN_CELL_SIZE, MIN_CHUNK_SIZE, MIN_GRID_DIM, sanitize_f32};
use crate::tiled::TiledTerrainConfig;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Terrain rendering backend mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TerrainRenderMode {
    /// Legacy static CPU chunk baking into `rest_splats_buf` (default for 100% compatibility with small scenes).
    #[default]
    StaticBakedSplats,
    /// Large-scale camera-following GPU Clipmap concentric ring splat emitter reading shared `GpuTerrainField`.
    GpuClipmapSplats,
}

/// Coupling mode between `TerrainComp` and the Water System.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TerrainWaterMode {
    /// Legacy static water splats baked at `water_level` inside `baker.rs` (default for existing scenes).
    #[default]
    LegacyBakedWater,
    /// Defer all water rendering to first-class `WaterBodyComp` entities (`engine-water`), keeping seabed clean.
    ExternalWaterSystem,
}

/// GPU Clipmap concentric-ring terrain emitter tuning parameters (used when `render_mode == GpuClipmapSplats`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TerrainClipmapConfig {
    /// Number of nested concentric clipmap rings around the camera (`2..=8`, default `5`).
    #[serde(default = "default_clipmap_rings")]
    pub rings: u32,
    /// Sample grid width per ring along X and Z (`32..=128`, must be even; default `64`).
    #[serde(default = "default_clipmap_ring_grid")]
    pub ring_grid: u32,
    /// Base world-space sample spacing of ring 0 (`0.08..=4.0`, default `0.35`).
    #[serde(default = "default_clipmap_inner_step")]
    pub inner_step: f32,
    /// Emit vertical cliff-fill splats when neighboring heights jump steeply.
    #[serde(default = "default_true")]
    pub cliff_fill: bool,
    /// World-space procedural macro detail contrast (`0.0..=1.0`) preventing far splat blobs.
    #[serde(default = "default_clipmap_macro_detail")]
    pub macro_detail_strength: f32,
    /// Reserved live splat pool budget for clipmap rings (`16_384..=524_288`, default `131_072`).
    #[serde(default = "default_clipmap_max_splats")]
    pub max_splats: u32,
}

fn default_clipmap_rings() -> u32 {
    5
}
fn default_clipmap_ring_grid() -> u32 {
    64
}
fn default_clipmap_inner_step() -> f32 {
    0.35
}
fn default_clipmap_macro_detail() -> f32 {
    0.22
}
fn default_clipmap_max_splats() -> u32 {
    131_072
}

impl Default for TerrainClipmapConfig {
    fn default() -> Self {
        Self {
            rings: default_clipmap_rings(),
            ring_grid: default_clipmap_ring_grid(),
            inner_step: default_clipmap_inner_step(),
            cliff_fill: true,
            macro_detail_strength: default_clipmap_macro_detail(),
            max_splats: default_clipmap_max_splats(),
        }
    }
}

impl TerrainClipmapConfig {
    pub fn sanitized(&self) -> Self {
        let rg = (self.ring_grid.clamp(16, 128) / 2) * 2;
        Self {
            rings: self.rings.clamp(1, 8),
            ring_grid: rg.max(16),
            inner_step: sanitize_f32(self.inner_step, 0.35).clamp(0.06, 8.0),
            cliff_fill: self.cliff_fill,
            macro_detail_strength: sanitize_f32(self.macro_detail_strength, 0.22).clamp(0.0, 1.0),
            max_splats: self.max_splats.clamp(8_192, 524_288),
        }
    }

    /// Exact number of primary grid slots emitted across all concentric rings (excluding cliff fill).
    pub fn primary_slot_count(&self) -> u32 {
        let c = self.sanitized();
        let rg = c.ring_grid;
        let inner_hole = (rg / 2) * (rg / 2);
        let ring0 = rg * rg;
        let outer_per_ring = rg * rg - inner_hole;
        ring0 + c.rings.saturating_sub(1) * outer_per_ring
    }
}

/// Deterministic procedural terrain generation & baking parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TerrainGenConfig {
    #[serde(default = "default_seed")]
    pub seed: u32,
    #[serde(default = "default_grid_dim")]
    pub grid_x: u32,
    #[serde(default = "default_grid_dim")]
    pub grid_z: u32,
    #[serde(default = "default_cell_size")]
    pub cell_size: f32,
    #[serde(default = "default_chunk_size")]
    pub chunk_size: u32,
    #[serde(default = "default_amplitude")]
    pub amplitude: f32,
    #[serde(default = "default_frequency")]
    pub frequency: f32,
    #[serde(default = "default_octaves")]
    pub octaves: u32,
    /// Blend weight `[0, 1]` between smooth fBm rolling hills and sharp Ridged Multifractal peaks.
    #[serde(default = "default_ridge_weight")]
    pub ridge_weight: f32,
    /// Optional pixel-art stepped elevation terrace quantization (e.g. `Some(8)`).
    #[serde(default)]
    pub terrace_steps: Option<u32>,
    /// Radial falloff `[0, 1]` shaping the perimeter into an island/plateau (`0` = full plateau).
    #[serde(default = "default_island_falloff")]
    pub island_falloff: f32,
    /// Thermal erosion smoothing passes (`0..=20`) softening unstable steep talus slopes.
    #[serde(default = "default_erosion_iters")]
    pub erosion_iterations: u32,
    /// Optional horizontal water plane height in local space (`Some(-0.15)` enables water & shore foam).
    #[serde(default)]
    pub water_level: Option<f32>,
    /// Enable Ink Studio `K.contour`-style elevation & shoreline contour ribbon splats.
    #[serde(default = "default_true")]
    pub contour_enabled: bool,
    /// Vertical elevation spacing (world units) between contour ribbon bands.
    #[serde(default = "default_contour_step")]
    pub contour_step: f32,
    /// Enable automatic vertical cliff splat fill when adjacent cells jump steeply.
    #[serde(default = "default_true")]
    pub cliff_fill_enabled: bool,
    /// Enable deterministic biome/slope foliage & rock scatter splats.
    #[serde(default = "default_true")]
    pub scatter_enabled: bool,
    /// Global multiplier `[0, 2]` on scatter density.
    #[serde(default = "default_one")]
    pub scatter_density: f32,
    /// Splat footprint radius scale multiplier.
    #[serde(default = "default_splat_scale")]
    pub splat_scale: f32,
    /// Base outline group ID for terrain splats (`0` = shared default).
    #[serde(default = "default_outline_id")]
    pub outline_group_id: u16,
    /// Rendering backend (`static_baked_splats` default for compat; `gpu_clipmap_splats` for large worlds).
    #[serde(default)]
    pub render_mode: TerrainRenderMode,
    /// Water coupling mode (`legacy_baked_water` default for compat; `external_water_system` for `engine-water`).
    #[serde(default)]
    pub water_mode: TerrainWaterMode,
    /// GPU Clipmap concentric-ring emitter parameters (used when `render_mode == GpuClipmapSplats`).
    #[serde(default)]
    pub clipmap: TerrainClipmapConfig,
    /// Optional multi-tile World Partition streaming configuration (`Some` enables infinite tiled worlds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiled: Option<TiledTerrainConfig>,
}

fn default_seed() -> u32 {
    42
}
fn default_grid_dim() -> u32 {
    64
}
fn default_cell_size() -> f32 {
    0.16
}
fn default_chunk_size() -> u32 {
    16
}
fn default_amplitude() -> f32 {
    1.8
}
fn default_frequency() -> f32 {
    0.18
}
fn default_octaves() -> u32 {
    4
}
fn default_ridge_weight() -> f32 {
    0.35
}
fn default_island_falloff() -> f32 {
    0.25
}
fn default_erosion_iters() -> u32 {
    3
}
fn default_true() -> bool {
    true
}
fn default_contour_step() -> f32 {
    0.45
}
fn default_one() -> f32 {
    1.0
}
fn default_splat_scale() -> f32 {
    0.96
}
fn default_outline_id() -> u16 {
    1
}

impl Default for TerrainGenConfig {
    fn default() -> Self {
        Self {
            seed: default_seed(),
            grid_x: default_grid_dim(),
            grid_z: default_grid_dim(),
            cell_size: default_cell_size(),
            chunk_size: default_chunk_size(),
            amplitude: default_amplitude(),
            frequency: default_frequency(),
            octaves: default_octaves(),
            ridge_weight: default_ridge_weight(),
            terrace_steps: Some(8),
            island_falloff: default_island_falloff(),
            erosion_iterations: default_erosion_iters(),
            water_level: Some(-0.12),
            contour_enabled: true,
            contour_step: default_contour_step(),
            cliff_fill_enabled: true,
            scatter_enabled: true,
            scatter_density: 1.0,
            splat_scale: default_splat_scale(),
            outline_group_id: default_outline_id(),
            render_mode: TerrainRenderMode::StaticBakedSplats,
            water_mode: TerrainWaterMode::LegacyBakedWater,
            clipmap: TerrainClipmapConfig::default(),
            tiled: None,
        }
    }
}

impl TerrainGenConfig {
    pub fn sanitized(&self) -> Self {
        Self {
            seed: self.seed,
            grid_x: self.grid_x.clamp(MIN_GRID_DIM, MAX_GRID_DIM),
            grid_z: self.grid_z.clamp(MIN_GRID_DIM, MAX_GRID_DIM),
            cell_size: sanitize_f32(self.cell_size, 0.16).clamp(MIN_CELL_SIZE, MAX_CELL_SIZE),
            chunk_size: self.chunk_size.clamp(MIN_CHUNK_SIZE, MAX_CHUNK_SIZE),
            amplitude: sanitize_f32(self.amplitude, 1.8).clamp(0.0, 256.0),
            frequency: sanitize_f32(self.frequency, 0.18).clamp(0.0005, 8.0),
            octaves: self.octaves.clamp(1, 8),
            ridge_weight: sanitize_f32(self.ridge_weight, 0.35).clamp(0.0, 1.0),
            terrace_steps: self.terrace_steps.map(|s| s.clamp(2, 64)),
            island_falloff: sanitize_f32(self.island_falloff, 0.25).clamp(0.0, 1.0),
            erosion_iterations: self.erosion_iterations.min(24),
            water_level: self.water_level.filter(|w| w.is_finite()),
            contour_enabled: self.contour_enabled,
            contour_step: sanitize_f32(self.contour_step, 0.45).clamp(0.08, 25.0),
            cliff_fill_enabled: self.cliff_fill_enabled,
            scatter_enabled: self.scatter_enabled,
            scatter_density: sanitize_f32(self.scatter_density, 1.0).clamp(0.0, 2.5),
            splat_scale: sanitize_f32(self.splat_scale, 0.96).clamp(0.35, 2.5),
            outline_group_id: self.outline_group_id,
            render_mode: self.render_mode,
            water_mode: self.water_mode,
            clipmap: self.clipmap.sanitized(),
            tiled: self.tiled.as_ref().map(|t| t.sanitized()),
        }
    }
}

/// Generate a complete deterministic `HeightfieldGrid` from `TerrainGenConfig` and auto-classify biomes.
pub fn generate_heightfield(cfg: &TerrainGenConfig, biomes: &[BiomeLayer]) -> HeightfieldGrid {
    let c = cfg.sanitized();
    let mut grid = HeightfieldGrid::new(c.grid_x, c.grid_z, c.cell_size, c.chunk_size);
    grid.water_level = c.water_level;

    let half_x = (grid.world_size_x() * 0.5).max(1e-3);
    let half_z = (grid.world_size_z() * 0.5).max(1e-3);

    for iz in 0..grid.grid_z {
        for ix in 0..grid.grid_x {
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            let fbm = fbm_2d(lx * c.frequency, lz * c.frequency, c.octaves, c.seed);
            let ridge = ridged_fbm_2d(
                lx * c.frequency * 0.85,
                lz * c.frequency * 0.85,
                c.octaves,
                c.seed.wrapping_add(1013),
            );
            let combined = fbm * (1.0 - c.ridge_weight) + (ridge * 2.0 - 1.0) * c.ridge_weight;
            let mut h = combined * c.amplitude;

            if c.island_falloff > 1e-4 {
                let nx = lx / half_x;
                let nz = lz / half_z;
                let r = (nx * nx + nz * nz).sqrt().clamp(0.0, 1.414);
                let mask = smoothstep(1.05, 0.32, r);
                let edge_drop = (1.0 - mask) * c.amplitude * 1.15 * c.island_falloff;
                h -= edge_drop;
            }

            if let Some(steps) = c.terrace_steps {
                if c.amplitude > 1e-4 {
                    let step_h = (c.amplitude * 2.0) / (steps as f32);
                    let raw_band = h / step_h;
                    let base = raw_band.floor();
                    let frac = raw_band - base;
                    // Smooth pixel-art ledge: flat top, crisp transition lip
                    let shaped = base + smoothstep(0.72, 0.96, frac);
                    h = shaped * step_h;
                }
            }

            let idx = grid.idx(ix, iz);
            grid.heights[idx] = h;

            // Moisture field from lower-frequency noise + elevation bias
            let moist_n = fbm_2d(
                lx * c.frequency * 0.6 + 17.3,
                lz * c.frequency * 0.6 - 9.1,
                3,
                c.seed.wrapping_add(7919),
            );
            let moist = ((moist_n * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            grid.moisture[idx] = moist;
        }
    }

    // Optional thermal erosion smoothing passes (talus angle relaxation)
    if c.erosion_iterations > 0 {
        let talus = c.cell_size * 0.85;
        let gx = grid.grid_x as usize;
        let gz = grid.grid_z as usize;
        let mut scratch = grid.heights.clone();
        for _ in 0..c.erosion_iterations {
            scratch.copy_from_slice(&grid.heights);
            for iz in 1..(gz.saturating_sub(1)) {
                for ix in 1..(gx.saturating_sub(1)) {
                    let i = iz * gx + ix;
                    let hc = grid.heights[i];
                    let neighbors = [i - 1, i + 1, i - gx, i + gx];
                    let mut delta = 0.0f32;
                    for &ni in &neighbors {
                        let d = hc - grid.heights[ni];
                        if d > talus {
                            delta -= (d - talus) * 0.14;
                        } else if d < -talus {
                            delta += (-d - talus) * 0.14;
                        }
                    }
                    scratch[i] = hc + delta;
                }
            }
            std::mem::swap(&mut grid.heights, &mut scratch);
        }
    }

    classify_biomes(&mut grid, biomes);
    grid
}

/// Auto-classify every cell's byte biome ID based on elevation, slope, and water level.
pub fn classify_biomes(grid: &mut HeightfieldGrid, biomes: &[BiomeLayer]) {
    if biomes.is_empty() {
        grid.biomes.fill(0);
        return;
    }
    let rock_idx = biomes
        .iter()
        .position(|b| b.name.eq_ignore_ascii_case("rockcliff") || b.name.eq_ignore_ascii_case("rock"))
        .unwrap_or(2.min(biomes.len() - 1)) as u8;
    let riverbed_idx = biomes
        .iter()
        .position(|b| b.name.eq_ignore_ascii_case("riverbed") || b.name.eq_ignore_ascii_case("waterbed"))
        .unwrap_or(rock_idx as usize) as u8;
    let sand_idx = biomes
        .iter()
        .position(|b| b.name.eq_ignore_ascii_case("sandshore") || b.name.eq_ignore_ascii_case("sand"))
        .unwrap_or(0) as u8;
    let snow_idx = biomes
        .iter()
        .position(|b| b.name.eq_ignore_ascii_case("snowpeak") || b.name.eq_ignore_ascii_case("snow"))
        .unwrap_or(0) as u8;

    let grass_max_slope = sanitize_f32(biomes[0].max_slope_deg, 34.0).clamp(5.0, 90.0);
    let sand_max_slope = sanitize_f32(biomes[sand_idx as usize].max_slope_deg, 28.0).clamp(5.0, 90.0);
    let snow_min_h = sanitize_f32(biomes[snow_idx as usize].min_height, 1.75);
    let snow_max_slope = sanitize_f32(biomes[snow_idx as usize].max_slope_deg, 44.0).clamp(5.0, 90.0);

    let wl = grid.water_level;
    for iz in 0..grid.grid_z {
        for ix in 0..grid.grid_x {
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            let h = grid.height_at_vertex(ix, iz);
            let slope = grid.sample_slope_deg(lx, lz);
            let idx = grid.idx(ix, iz);

            let chosen = if let Some(water_y) = wl {
                if h < water_y - 0.04 {
                    riverbed_idx
                } else if h < water_y + 0.18 && slope <= sand_max_slope {
                    sand_idx
                } else if slope > grass_max_slope {
                    if snow_idx != 0 && h >= snow_min_h && slope <= snow_max_slope {
                        snow_idx
                    } else {
                        rock_idx
                    }
                } else if h >= snow_min_h && snow_idx != 0 {
                    snow_idx
                } else {
                    0
                }
            } else if slope > grass_max_slope {
                if snow_idx != 0 && h >= snow_min_h && slope <= snow_max_slope {
                    snow_idx
                } else {
                    rock_idx
                }
            } else if h >= snow_min_h && snow_idx != 0 {
                snow_idx
            } else {
                0
            };
            grid.biomes[idx] = chosen.min((biomes.len() - 1) as u8);
        }
    }
}

#[inline]
fn hash2(x: i32, z: i32, seed: u32) -> f32 {
    let mut n = (x.wrapping_mul(374_761_393) as u32)
        .wrapping_add(z.wrapping_mul(668_265_263) as u32)
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    (n & 0x00FF_FFFF) as f32 / 16_777_216.0
}

#[inline]
fn value_noise_2d(x: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let a = hash2(ix, iz, seed);
    let b = hash2(ix + 1, iz, seed);
    let c = hash2(ix, iz + 1, seed);
    let d = hash2(ix + 1, iz + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    (ab + (cd - ab) * uz) * 2.0 - 1.0
}

pub fn fbm_2d(x: f32, z: f32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves.clamp(1, 8) {
        sum += value_noise_2d(x * freq, z * freq, seed.wrapping_add(o * 977)) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    if norm > 1e-6 { sum / norm } else { 0.0 }
}

pub fn ridged_fbm_2d(x: f32, z: f32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves.clamp(1, 8) {
        let v = 1.0 - value_noise_2d(x * freq, z * freq, seed.wrapping_add(o * 1301)).abs();
        sum += (v * v) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.05;
    }
    if norm > 1e-6 { sum / norm } else { 0.0 }
}

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
