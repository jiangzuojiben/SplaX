use crate::events::ChemStatusHint;
use engine_terrain::TerrainComp;
use glam::{Mat4, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MIN_FIELD_DIM: u32 = 2;
pub const MAX_FIELD_DIM: u32 = 256;
pub const MIN_CELL_SIZE: f32 = 0.05;
pub const MAX_CELL_SIZE: f32 = 8.0;
pub const MIN_TEMP_C: f32 = -60.0;
pub const MAX_TEMP_C: f32 = 900.0;

#[inline]
pub fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// Elemental impulses that can be injected into the persistent environment field
/// (aligned with BotW Chemistry Engine & Noita cellular reactions).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum ElementKind {
    Fire,
    Water,
    Oil,
    Frost,
    Electricity,
    Wind,
    Fuel,
    Extinguish,
}

impl ElementKind {
    /// Case-insensitive parser for CLI / Luau script interop.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "fire" | "flame" | "heat" => Some(Self::Fire),
            "water" | "wet" | "rain" => Some(Self::Water),
            "oil" | "tar" | "slick" => Some(Self::Oil),
            "frost" | "ice" | "cold" | "freeze" => Some(Self::Frost),
            "electricity" | "electric" | "lightning" | "shock" | "charge" => {
                Some(Self::Electricity)
            }
            "wind" | "gust" => Some(Self::Wind),
            "fuel" | "grass" | "biomass" => Some(Self::Fuel),
            "extinguish" | "quench" | "douse" => Some(Self::Extinguish),
            _ => None,
        }
    }
}

/// Single 8-channel persistent chemistry cell in world XZ space.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChemCell {
    /// Temperature in degrees Celsius (ambient default `20.0`, clamped `-60.0..=900.0`).
    pub temperature: f32,
    /// Surface moisture / standing water (`0.0..=1.0`).
    pub moisture: f32,
    /// Combustible biomass / vegetation fuel (`0.0..=1.0`).
    pub fuel: f32,
    /// Active flame intensity (`0.0..=1.0`).
    pub burn: f32,
    /// Persistent scorch / ash residue (`0.0..=1.0`).
    pub char_ash: f32,
    /// Electrical charge / voltage potential (`0.0..=1.0`).
    pub charge: f32,
    /// Flammable oil slick concentration (`0.0..=1.0`).
    pub oil: f32,
    /// Frozen ice crust / frost coverage (`0.0..=1.0`).
    pub frost: f32,
}

impl Default for ChemCell {
    fn default() -> Self {
        Self::ambient(20.0)
    }
}

impl ChemCell {
    /// Create a clean ambient cell with the given temperature (clamped safely).
    pub fn ambient(temp_c: f32) -> Self {
        Self {
            temperature: sanitize_f32(temp_c, 20.0).clamp(MIN_TEMP_C, MAX_TEMP_C),
            moisture: 0.0,
            fuel: 0.0,
            burn: 0.0,
            char_ash: 0.0,
            charge: 0.0,
            oil: 0.0,
            frost: 0.0,
        }
    }

    /// Clamp every channel to its safe, finite physical range.
    #[inline]
    pub fn sanitized(self) -> Self {
        Self {
            temperature: sanitize_f32(self.temperature, 20.0).clamp(MIN_TEMP_C, MAX_TEMP_C),
            moisture: sanitize_f32(self.moisture, 0.0).clamp(0.0, 1.0),
            fuel: sanitize_f32(self.fuel, 0.0).clamp(0.0, 1.0),
            burn: sanitize_f32(self.burn, 0.0).clamp(0.0, 1.0),
            char_ash: sanitize_f32(self.char_ash, 0.0).clamp(0.0, 1.0),
            charge: sanitize_f32(self.charge, 0.0).clamp(0.0, 1.0),
            oil: sanitize_f32(self.oil, 0.0).clamp(0.0, 1.0),
            frost: sanitize_f32(self.frost, 0.0).clamp(0.0, 1.0),
        }
    }

    /// True if all 8 channels are finite numbers.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.temperature.is_finite()
            && self.moisture.is_finite()
            && self.fuel.is_finite()
            && self.burn.is_finite()
            && self.char_ash.is_finite()
            && self.charge.is_finite()
            && self.oil.is_finite()
            && self.frost.is_finite()
    }

    /// Approximate equality check used for sparse RON override diffing.
    pub fn approx_eq(&self, other: &Self, eps_temp: f32, eps_unit: f32) -> bool {
        (self.temperature - other.temperature).abs() <= eps_temp
            && (self.moisture - other.moisture).abs() <= eps_unit
            && (self.fuel - other.fuel).abs() <= eps_unit
            && (self.burn - other.burn).abs() <= eps_unit
            && (self.char_ash - other.char_ash).abs() <= eps_unit
            && (self.charge - other.charge).abs() <= eps_unit
            && (self.oil - other.oil).abs() <= eps_unit
            && (self.frost - other.frost).abs() <= eps_unit
    }
}

/// Configuration for the world-space XZ persistent environment chemistry grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnvironmentFieldConfig {
    #[serde(default = "default_grid_dim")]
    pub grid_x: u32,
    #[serde(default = "default_grid_dim")]
    pub grid_z: u32,
    #[serde(default = "default_cell_size")]
    pub cell_size: f32,
    #[serde(default = "default_true")]
    pub auto_center: bool,
    #[serde(default)]
    pub origin_xz: [f32; 2],
    #[serde(default = "default_ambient_temp")]
    pub ambient_temp_c: f32,
    #[serde(default = "default_base_wind")]
    pub base_wind_xz: [f32; 2],
    #[serde(default = "default_ignition_temp")]
    pub ignition_temp_c: f32,
    #[serde(default = "default_freeze_temp")]
    pub freeze_temp_c: f32,
    #[serde(default = "default_fire_spread_rate")]
    pub fire_spread_rate: f32,
    #[serde(default = "default_wind_advection")]
    pub wind_advection: f32,
    #[serde(default = "default_cooling_rate")]
    pub cooling_rate: f32,
    #[serde(default = "default_charge_cond_threshold")]
    pub charge_conductivity_threshold: f32,
    #[serde(default = "default_charge_decay_rate")]
    pub charge_decay_rate: f32,
    #[serde(default = "default_updraft_strength")]
    pub updraft_strength: f32,
    #[serde(default = "default_ecology_regrowth_rate")]
    pub ecology_regrowth_rate: f32,
    #[serde(default = "default_max_substep_dt")]
    pub max_substep_dt: f32,
}

fn default_grid_dim() -> u32 {
    64
}
fn default_cell_size() -> f32 {
    0.25
}
fn default_true() -> bool {
    true
}
fn default_ambient_temp() -> f32 {
    20.0
}
fn default_base_wind() -> [f32; 2] {
    [1.8, 0.4]
}
fn default_ignition_temp() -> f32 {
    160.0
}
fn default_freeze_temp() -> f32 {
    0.0
}
fn default_fire_spread_rate() -> f32 {
    1.35
}
fn default_wind_advection() -> f32 {
    0.85
}
fn default_cooling_rate() -> f32 {
    0.35
}
fn default_charge_cond_threshold() -> f32 {
    0.30
}
fn default_charge_decay_rate() -> f32 {
    2.8
}
fn default_updraft_strength() -> f32 {
    6.5
}
fn default_ecology_regrowth_rate() -> f32 {
    0.03
}
fn default_max_substep_dt() -> f32 {
    1.0 / 30.0
}

impl Default for EnvironmentFieldConfig {
    fn default() -> Self {
        Self {
            grid_x: default_grid_dim(),
            grid_z: default_grid_dim(),
            cell_size: default_cell_size(),
            auto_center: true,
            origin_xz: [0.0, 0.0],
            ambient_temp_c: default_ambient_temp(),
            base_wind_xz: default_base_wind(),
            ignition_temp_c: default_ignition_temp(),
            freeze_temp_c: default_freeze_temp(),
            fire_spread_rate: default_fire_spread_rate(),
            wind_advection: default_wind_advection(),
            cooling_rate: default_cooling_rate(),
            charge_conductivity_threshold: default_charge_cond_threshold(),
            charge_decay_rate: default_charge_decay_rate(),
            updraft_strength: default_updraft_strength(),
            ecology_regrowth_rate: default_ecology_regrowth_rate(),
            max_substep_dt: default_max_substep_dt(),
        }
    }
}

impl EnvironmentFieldConfig {
    /// Return a copy with all fields clamped to safe, finite, energy-stable simulation bounds.
    pub fn sanitized(&self) -> Self {
        let grid_x = self.grid_x.clamp(MIN_FIELD_DIM, MAX_FIELD_DIM);
        let grid_z = self.grid_z.clamp(MIN_FIELD_DIM, MAX_FIELD_DIM);
        let cell_size = sanitize_f32(self.cell_size, default_cell_size())
            .clamp(MIN_CELL_SIZE, MAX_CELL_SIZE);
        let origin_xz = [
            sanitize_f32(self.origin_xz[0], 0.0).clamp(-10_000.0, 10_000.0),
            sanitize_f32(self.origin_xz[1], 0.0).clamp(-10_000.0, 10_000.0),
        ];
        let ambient_temp_c =
            sanitize_f32(self.ambient_temp_c, default_ambient_temp()).clamp(-40.0, 80.0);
        let base_wind_xz = [
            sanitize_f32(self.base_wind_xz[0], 0.0).clamp(-30.0, 30.0),
            sanitize_f32(self.base_wind_xz[1], 0.0).clamp(-30.0, 30.0),
        ];
        let freeze_temp_c =
            sanitize_f32(self.freeze_temp_c, default_freeze_temp()).clamp(-40.0, 10.0);
        let ignition_temp_c = sanitize_f32(self.ignition_temp_c, default_ignition_temp())
            .clamp((freeze_temp_c + 40.0).max(60.0), 500.0);

        Self {
            grid_x,
            grid_z,
            cell_size,
            auto_center: self.auto_center,
            origin_xz,
            ambient_temp_c,
            base_wind_xz,
            ignition_temp_c,
            freeze_temp_c,
            fire_spread_rate: sanitize_f32(self.fire_spread_rate, default_fire_spread_rate())
                .clamp(0.0, 10.0),
            wind_advection: sanitize_f32(self.wind_advection, default_wind_advection())
                .clamp(0.0, 3.0),
            cooling_rate: sanitize_f32(self.cooling_rate, default_cooling_rate()).clamp(0.0, 10.0),
            charge_conductivity_threshold: sanitize_f32(
                self.charge_conductivity_threshold,
                default_charge_cond_threshold(),
            )
            .clamp(0.05, 0.99),
            charge_decay_rate: sanitize_f32(self.charge_decay_rate, default_charge_decay_rate())
                .clamp(0.1, 20.0),
            updraft_strength: sanitize_f32(self.updraft_strength, default_updraft_strength())
                .clamp(0.0, 40.0),
            ecology_regrowth_rate: sanitize_f32(
                self.ecology_regrowth_rate,
                default_ecology_regrowth_rate(),
            )
            .clamp(0.0, 5.0),
            max_substep_dt: sanitize_f32(self.max_substep_dt, default_max_substep_dt())
                .clamp(1.0 / 240.0, 0.1),
        }
    }

    /// World-space XZ origin of cell `(0, 0)`.
    #[inline]
    pub fn effective_origin(&self) -> [f32; 2] {
        if self.auto_center {
            let wx = (self.grid_x.saturating_sub(1) as f32) * self.cell_size;
            let wz = (self.grid_z.saturating_sub(1) as f32) * self.cell_size;
            [-0.5 * wx, -0.5 * wz]
        } else {
            self.origin_xz
        }
    }
}

/// Bilinearly interpolated world-space chemistry query result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChemSample {
    pub pos_xz: [f32; 2],
    pub in_bounds: bool,
    pub cell: ChemCell,
    pub updraft_y: f32,
    pub wind_xz: [f32; 2],
    pub conductive: bool,
    pub active_status_tags: Vec<String>,
    pub status_hint: ChemStatusHint,
}

/// Reusable double-buffering scratch memory owned by `EnvironmentFieldGrid` so
/// `step_environment_field` performs zero heap allocations per tick after warm-up.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChemStepScratch {
    pub prev_cells: Vec<ChemCell>,
    pub next_cells: Vec<ChemCell>,
    pub charge_a: Vec<f32>,
    pub charge_b: Vec<f32>,
}

impl PartialEq for ChemStepScratch {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Dense runtime 2.5D persistent environment field storing 8 elemental channels,
/// static metal conductivity mask, thermal updraft velocity, and local wind perturbations.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvironmentFieldGrid {
    pub config: EnvironmentFieldConfig,
    pub cells: Vec<ChemCell>,
    /// `1` marks metal structures/bridges/props that conduct electricity even when dry.
    pub conductive_mask: Vec<u8>,
    /// Per-cell vertical thermal updraft velocity (m/s, BotW paraglider / ember lift).
    pub updraft_y: Vec<f32>,
    /// Transient local wind gust impulse added on top of `config.base_wind_xz`.
    pub local_wind_xz: Vec<[f32; 2]>,
    pub sim_time: f32,
    pub step_count: u64,
    pub(crate) scratch: ChemStepScratch,
}

impl EnvironmentFieldGrid {
    /// Allocate a sanitized ambient chemistry grid.
    pub fn new(config: EnvironmentFieldConfig) -> Self {
        let cfg = config.sanitized();
        let len = (cfg.grid_x as usize) * (cfg.grid_z as usize);
        let ambient = ChemCell::ambient(cfg.ambient_temp_c);
        Self {
            config: cfg,
            cells: vec![ambient; len],
            conductive_mask: vec![0u8; len],
            updraft_y: vec![0.0; len],
            local_wind_xz: vec![[0.0, 0.0]; len],
            sim_time: 0.0,
            step_count: 0,
            scratch: ChemStepScratch::default(),
        }
    }

    /// True if any cell has visible GPU surface channels above `chemistry_surface.wgsl` thresholds
    /// (`burn`, `char_ash`, `frost`, or `charge`).
    pub fn has_active_visual_channels(&self) -> bool {
        self.cells
            .iter()
            .any(|c| c.burn > 0.02 || c.char_ash > 0.02 || c.frost > 0.02 || c.charge > 0.03)
    }

    /// True if any cell has active elemental dynamics (`burn`, `charge`, `frost`, `oil`, local wind,
    /// updraft, or non-ambient temperature) warranting GPU texture updates.
    pub fn grid_is_active(&self) -> bool {
        let amb = self.config.ambient_temp_c;
        self.cells.iter().enumerate().any(|(i, c)| {
            c.burn > 0.01
                || c.char_ash > 0.02
                || c.frost > 0.02
                || c.charge > 0.01
                || (c.temperature - amb).abs() > 1.0
                || self.updraft_y.get(i).copied().unwrap_or(0.0) > 0.01
        })
    }

    #[inline]
    pub fn grid_x(&self) -> u32 {
        self.config.grid_x
    }

    #[inline]
    pub fn grid_z(&self) -> u32 {
        self.config.grid_z
    }

    #[inline]
    pub fn cell_size(&self) -> f32 {
        self.config.cell_size
    }

    #[inline]
    pub fn cell_count(&self) -> usize {
        (self.config.grid_x as usize) * (self.config.grid_z as usize)
    }

    #[inline]
    pub fn world_size_x(&self) -> f32 {
        (self.config.grid_x.saturating_sub(1) as f32) * self.config.cell_size
    }

    #[inline]
    pub fn world_size_z(&self) -> f32 {
        (self.config.grid_z.saturating_sub(1) as f32) * self.config.cell_size
    }

    #[inline]
    pub fn origin_x(&self) -> f32 {
        self.config.effective_origin()[0]
    }

    #[inline]
    pub fn origin_z(&self) -> f32 {
        self.config.effective_origin()[1]
    }

    #[inline]
    pub fn idx(&self, ix: u32, iz: u32) -> usize {
        let x = ix.min(self.config.grid_x.saturating_sub(1)) as usize;
        let z = iz.min(self.config.grid_z.saturating_sub(1)) as usize;
        z * (self.config.grid_x as usize) + x
    }

    /// Bounds-checked cell read.
    #[inline]
    pub fn cell_at(&self, ix: u32, iz: u32) -> Option<ChemCell> {
        if ix < self.config.grid_x && iz < self.config.grid_z {
            let i = (iz as usize) * (self.config.grid_x as usize) + (ix as usize);
            self.cells.get(i).copied()
        } else {
            None
        }
    }

    /// Bounds-checked mutable cell access.
    #[inline]
    pub fn cell_mut(&mut self, ix: u32, iz: u32) -> Option<&mut ChemCell> {
        if ix < self.config.grid_x && iz < self.config.grid_z {
            let i = (iz as usize) * (self.config.grid_x as usize) + (ix as usize);
            self.cells.get_mut(i)
        } else {
            None
        }
    }

    /// Map world `(wx, wz)` to the nearest grid cell `(ix, iz)` if inside the grid footprint.
    pub fn world_to_cell(&self, wx: f32, wz: f32) -> Option<(u32, u32)> {
        if !wx.is_finite()
            || !wz.is_finite()
            || self.config.grid_x < MIN_FIELD_DIM
            || self.config.grid_z < MIN_FIELD_DIM
            || !self.config.cell_size.is_finite()
            || self.config.cell_size <= 0.0
        {
            return None;
        }
        let fx = (wx - self.origin_x()) / self.config.cell_size;
        let fz = (wz - self.origin_z()) / self.config.cell_size;
        let max_x = (self.config.grid_x - 1) as f32;
        let max_z = (self.config.grid_z - 1) as f32;
        if fx < -0.5 || fz < -0.5 || fx > max_x + 0.5 || fz > max_z + 0.5 {
            return None;
        }
        let ix = (fx.round().clamp(0.0, max_x)) as u32;
        let iz = (fz.round().clamp(0.0, max_z)) as u32;
        Some((ix, iz))
    }

    /// Map grid cell `(ix, iz)` to its world-space XZ center.
    #[inline]
    pub fn cell_to_world(&self, ix: u32, iz: u32) -> [f32; 2] {
        [
            self.origin_x() + (ix as f32) * self.config.cell_size,
            self.origin_z() + (iz as f32) * self.config.cell_size,
        ]
    }

    /// Reset all cells, updrafts, local wind, conductivity mask, and clock back to ambient state.
    pub fn clear(&mut self) {
        let ambient = ChemCell::ambient(self.config.ambient_temp_c);
        self.cells.fill(ambient);
        self.conductive_mask.fill(0);
        self.updraft_y.fill(0.0);
        self.local_wind_xz.fill([0.0, 0.0]);
        self.sim_time = 0.0;
        self.step_count = 0;
    }

    /// Initialize moisture, fuel, frost, and baseline temperature from a `TerrainComp` heightfield
    /// and biome table. Materializes the terrain grid once for fast O(N) seeding.
    pub fn seed_from_terrain(&mut self, terrain: &TerrainComp, terrain_global: Mat4) {
        let tgrid = terrain.grid_cow();
        let biomes = terrain.effective_biomes_slice();
        let biome_names_lower: Vec<String> = biomes
            .iter()
            .map(|b| b.name.to_ascii_lowercase())
            .collect();
        let (m, inv) = if terrain_global.is_finite() && terrain_global.determinant().abs() > 1e-8 {
            (terrain_global, terrain_global.inverse())
        } else {
            (Mat4::IDENTITY, Mat4::IDENTITY)
        };

        let min_tx = tgrid.origin_x();
        let max_tx = min_tx + tgrid.world_size_x();
        let min_tz = tgrid.origin_z();
        let max_tz = min_tz + tgrid.world_size_z();
        let ambient = self.config.ambient_temp_c;
        let gx = self.config.grid_x;
        let gz = self.config.grid_z;

        for iz in 0..gz {
            for ix in 0..gx {
                let [wx, wz] = self.cell_to_world(ix, iz);
                let loc = inv.transform_point3(Vec3::new(wx, 0.0, wz));
                let cx = loc.x.clamp(min_tx, max_tx);
                let cz = loc.z.clamp(min_tz, max_tz);
                let lh = tgrid.sample_height(cx, cz);
                let biome_id = tgrid.sample_biome(cx, cz);
                let wp = m.transform_point3(Vec3::new(cx, lh, cz));

                let (water_depth, above_water) = match tgrid.water_level {
                    Some(wl) => {
                        let wy = m.transform_point3(Vec3::new(cx, wl, cz)).y;
                        ((wy - wp.y).max(0.0), Some(wp.y - wy))
                    }
                    None => (0.0, None),
                };

                let biome_name = biome_names_lower
                    .get(biome_id as usize)
                    .map(|s| s.as_str())
                    .unwrap_or("");

                let mut cell = ChemCell::ambient(ambient);

                if water_depth > 1e-3 {
                    // Underwater riverbed / lake
                    cell.moisture = 1.0;
                    cell.fuel = 0.0;
                    cell.temperature = (ambient - 4.0).clamp(MIN_TEMP_C, MAX_TEMP_C);
                } else if biome_name.contains("river") || biome_name.contains("water") {
                    cell.moisture = 0.85;
                    cell.fuel = 0.0;
                    cell.temperature = ambient - 3.0;
                } else if biome_name.contains("marsh") || biome_name.contains("wetland") {
                    cell.moisture = 0.72;
                    cell.fuel = 0.45;
                    cell.temperature = ambient - 2.0;
                } else if biome_name.contains("snow")
                    || biome_name.contains("alpine")
                    || biome_name.contains("ice")
                    || biome_name.contains("glacier")
                {
                    cell.temperature = (ambient - 26.0).min(-4.0);
                    cell.moisture = 0.35;
                    cell.frost = 0.55;
                    cell.fuel = 0.05;
                } else if biome_name.contains("forest")
                    || biome_name.contains("lush")
                    || biome_name.contains("taiga")
                {
                    cell.fuel = 0.90;
                    cell.moisture = 0.14;
                    if biome_name.contains("taiga") {
                        cell.temperature = ambient - 8.0;
                    }
                } else if biome_name.contains("grass")
                    || biome_name.contains("meadow")
                    || biome_name.contains("steppe")
                {
                    cell.fuel = if biome_name.contains("steppe") {
                        0.72
                    } else {
                        0.85
                    };
                    cell.moisture = 0.10;
                } else if biome_name.contains("sand") || biome_name.contains("shore") {
                    cell.moisture = 0.45;
                    cell.fuel = 0.08;
                } else if biome_name.contains("dirt") || biome_name.contains("path") {
                    cell.fuel = 0.22;
                    cell.moisture = 0.14;
                } else if biome_name.contains("desert") || biome_name.contains("dune") {
                    cell.fuel = 0.0;
                    cell.moisture = 0.02;
                    cell.temperature = ambient + 12.0;
                } else if biome_name.contains("rock") || biome_name.contains("cliff") {
                    cell.fuel = 0.0;
                    cell.moisture = 0.06;
                } else {
                    cell.fuel = 0.60;
                    cell.moisture = 0.12;
                }

                // Shoreline dampness halo matching engine-terrain's 0.18m shoreline band
                if water_depth <= 1e-3 {
                    if let Some(aw) = above_water {
                        if aw >= 0.0 && aw <= 0.18 {
                            let shore_w = 1.0 - (aw / 0.18);
                            cell.moisture = cell.moisture.max(0.45 * shore_w.max(0.6));
                            cell.fuel *= 1.0 - 0.35 * shore_w;
                        }
                    }
                }

                // Mild elevation lapse cooling on high peaks
                if wp.y > 1.5 {
                    cell.temperature -= (wp.y - 1.5) * 4.5;
                }

                let i = self.idx(ix, iz);
                self.cells[i] = cell.sanitized();
                self.updraft_y[i] = 0.0;
                self.local_wind_xz[i] = [0.0, 0.0];
            }
        }
    }

    /// Inject an elemental impulse over a circular world-space XZ footprint.
    /// Returns the number of cells affected. Strictly guards `NaN`/`Inf` and non-positive inputs.
    pub fn inject(
        &mut self,
        wx: f32,
        wz: f32,
        radius: f32,
        element: ElementKind,
        strength: f32,
    ) -> u32 {
        let gx = self.config.grid_x;
        let gz = self.config.grid_z;
        let cs = self.config.cell_size;
        let needed = (gx as usize).saturating_mul(gz as usize);
        if !wx.is_finite()
            || !wz.is_finite()
            || !radius.is_finite()
            || !strength.is_finite()
            || radius <= 0.0
            || strength <= 0.0
            || gx < MIN_FIELD_DIM
            || gz < MIN_FIELD_DIM
            || !cs.is_finite()
            || cs <= 0.0
            || self.cells.len() < needed
            || self.updraft_y.len() < needed
            || self.local_wind_xz.len() < needed
        {
            return 0;
        }

        let r = radius.min(cs * (MAX_FIELD_DIM as f32));
        let s = strength.min(20.0);
        let ox = self.origin_x();
        let oz = self.origin_z();

        let min_fx = ((wx - r - ox) / cs).floor();
        let max_fx = ((wx + r - ox) / cs).ceil();
        let min_fz = ((wz - r - oz) / cs).floor();
        let max_fz = ((wz + r - oz) / cs).ceil();

        if max_fx < 0.0
            || max_fz < 0.0
            || min_fx > (gx - 1) as f32
            || min_fz > (gz - 1) as f32
        {
            return 0;
        }

        let x0 = (min_fx.max(0.0) as u32).min(gx - 1);
        let x1 = (max_fx.min((gx - 1) as f32) as u32).min(gx - 1);
        let z0 = (min_fz.max(0.0) as u32).min(gz - 1);
        let z1 = (max_fz.min((gz - 1) as f32) as u32).min(gz - 1);

        let r_sq = r * r;
        let mut affected = 0u32;

        for iz in z0..=z1 {
            for ix in x0..=x1 {
                let [cx, cz] = self.cell_to_world(ix, iz);
                let dx = cx - wx;
                let dz = cz - wz;
                let d_sq = dx * dx + dz * dz;
                if d_sq > r_sq {
                    continue;
                }
                let t = (d_sq.sqrt() / r).clamp(0.0, 1.0);
                let falloff = (1.0 - t * t).max(0.12);
                self.apply_element_to_cell(ix, iz, element, s * falloff, [dx, dz]);
                affected += 1;
            }
        }

        // If the requested radius is smaller than half a cell yet lies inside the grid,
        // apply to the nearest containing cell so pinpoint impulses are never silently dropped.
        if affected == 0 {
            if let Some((cx, cz)) = self.world_to_cell(wx, wz) {
                self.apply_element_to_cell(cx, cz, element, s, [0.0, 0.0]);
                affected = 1;
            }
        }

        affected
    }

    fn apply_element_to_cell(
        &mut self,
        ix: u32,
        iz: u32,
        element: ElementKind,
        eff: f32,
        offset_xz: [f32; 2],
    ) {
        let i = self.idx(ix, iz);
        let ambient = self.config.ambient_temp_c;
        let base_wind = self.config.base_wind_xz;
        let updraft_gain = self.config.updraft_strength;
        let mut c = self.cells[i];

        match element {
            ElementKind::Fire => {
                c.temperature = (c.temperature + 280.0 * eff).min(MAX_TEMP_C);
                // Immediate thermal melt on frost crust
                let melt = c.frost.min(0.45 * eff);
                c.frost -= melt;
                c.moisture = (c.moisture + melt * 0.65).min(1.0);
                // Evaporate light surface dampness
                c.moisture = (c.moisture - 0.25 * eff).max(0.0);
                if c.moisture < 0.45 && (c.fuel + c.oil) > 0.02 {
                    c.burn = (c.burn + 0.65 * eff).min(1.0);
                }
            }
            ElementKind::Water => {
                // Wet surface thoroughly while preserving active `burn` for the reaction solver
                // so the next step produces `SteamBurst` and cleanly quenches the flames.
                c.moisture = (c.moisture + 0.85 * eff).min(1.0);
                let target_temp = ambient.min(18.0);
                c.temperature += (target_temp - c.temperature) * (0.25 * eff).clamp(0.0, 0.45);
            }
            ElementKind::Oil => {
                c.oil = (c.oil + 0.85 * eff).min(1.0);
                c.moisture = (c.moisture - 0.15 * eff).max(0.0);
            }
            ElementKind::Frost => {
                c.temperature = (c.temperature - 55.0 * eff).max(MIN_TEMP_C);
                c.burn = (c.burn - 0.50 * eff).max(0.0);
                // Light rime deposition; wet cells convert moisture into deep ice in step_environment_field
                c.frost = (c.frost + 0.18 * eff).min(1.0);
            }
            ElementKind::Electricity => {
                c.charge = (c.charge + 0.95 * eff).min(1.0);
                c.temperature = (c.temperature + 12.0 * eff).min(MAX_TEMP_C);
            }
            ElementKind::Wind => {
                let bw_len = base_wind[0].hypot(base_wind[1]);
                let dir = if bw_len > 1e-3 {
                    [base_wind[0] / bw_len, base_wind[1] / bw_len]
                } else {
                    let o_len = offset_xz[0].hypot(offset_xz[1]);
                    if o_len > 1e-4 {
                        [offset_xz[0] / o_len, offset_xz[1] / o_len]
                    } else {
                        [1.0, 0.0]
                    }
                };
                self.local_wind_xz[i][0] =
                    (self.local_wind_xz[i][0] + dir[0] * 4.0 * eff).clamp(-25.0, 25.0);
                self.local_wind_xz[i][1] =
                    (self.local_wind_xz[i][1] + dir[1] * 4.0 * eff).clamp(-25.0, 25.0);
                if c.burn > 0.05 {
                    c.burn = (c.burn + 0.15 * eff).min(1.0);
                }
                self.updraft_y[i] =
                    (self.updraft_y[i] + 0.35 * updraft_gain * eff).min(updraft_gain * 2.0);
            }
            ElementKind::Fuel => {
                c.fuel = (c.fuel + 0.80 * eff).min(1.0);
                c.char_ash = (c.char_ash - 0.30 * eff).max(0.0);
            }
            ElementKind::Extinguish => {
                c.burn = (c.burn - 0.95 * eff).max(0.0);
                c.temperature += (ambient - c.temperature) * (0.80 * eff).clamp(0.0, 0.95);
                c.moisture = (c.moisture + 0.20 * eff).min(1.0);
                c.charge = (c.charge - 0.50 * eff).max(0.0);
            }
        }

        self.cells[i] = c.sanitized();
    }

    /// Mark or unmark a circular world-space footprint as electrically conductive (metal bridges/props).
    /// Returns the number of cells updated.
    pub fn set_conductive_circle(
        &mut self,
        wx: f32,
        wz: f32,
        radius: f32,
        conductive: bool,
    ) -> u32 {
        let gx = self.config.grid_x;
        let gz = self.config.grid_z;
        let cs = self.config.cell_size;
        let needed = (gx as usize).saturating_mul(gz as usize);
        if !wx.is_finite()
            || !wz.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || gx < MIN_FIELD_DIM
            || gz < MIN_FIELD_DIM
            || !cs.is_finite()
            || cs <= 0.0
            || self.conductive_mask.len() < needed
        {
            return 0;
        }
        let r = radius.min(cs * (MAX_FIELD_DIM as f32));
        let ox = self.origin_x();
        let oz = self.origin_z();

        let min_fx = ((wx - r - ox) / cs).floor();
        let max_fx = ((wx + r - ox) / cs).ceil();
        let min_fz = ((wz - r - oz) / cs).floor();
        let max_fz = ((wz + r - oz) / cs).ceil();

        if max_fx < 0.0
            || max_fz < 0.0
            || min_fx > (gx - 1) as f32
            || min_fz > (gz - 1) as f32
        {
            return 0;
        }

        let x0 = (min_fx.max(0.0) as u32).min(gx - 1);
        let x1 = (max_fx.min((gx - 1) as f32) as u32).min(gx - 1);
        let z0 = (min_fz.max(0.0) as u32).min(gz - 1);
        let z1 = (max_fz.min((gz - 1) as f32) as u32).min(gz - 1);

        let r_sq = r * r;
        let mask_val = u8::from(conductive);
        let mut count = 0u32;

        for iz in z0..=z1 {
            for ix in x0..=x1 {
                let [cx, cz] = self.cell_to_world(ix, iz);
                let dx = cx - wx;
                let dz = cz - wz;
                if dx * dx + dz * dz <= r_sq {
                    let i = self.idx(ix, iz);
                    self.conductive_mask[i] = mask_val;
                    count += 1;
                }
            }
        }

        if count == 0 {
            if let Some((cx, cz)) = self.world_to_cell(wx, wz) {
                let i = self.idx(cx, cz);
                self.conductive_mask[i] = mask_val;
                count = 1;
            }
        }

        count
    }

    /// Fast bilinear query of elemental exposure for an entity standing at world `(wx, wz)`.
    pub fn status_hint_at(&self, wx: f32, wz: f32) -> ChemStatusHint {
        let (cell, updraft_y, _, _, _) = self.sample_bilinear_raw(wx, wz);
        ChemStatusHint {
            burning: cell.burn,
            wet: cell.moisture,
            frozen: cell.frost,
            electrified: cell.charge,
            updraft_y,
            temperature_c: cell.temperature,
        }
    }

    /// Bilinearly sample all 8 chemistry channels, thermal updraft, wind, conductivity,
    /// and derived GAS status tags at world `(wx, wz)`.
    pub fn sample_world(&self, wx: f32, wz: f32) -> ChemSample {
        let sx = sanitize_f32(wx, 0.0);
        let sz = sanitize_f32(wz, 0.0);
        let (cell, updraft_y, wind_xz, conductive, in_bounds) = self.sample_bilinear_raw(wx, wz);
        let status_hint = ChemStatusHint {
            burning: cell.burn,
            wet: cell.moisture,
            frozen: cell.frost,
            electrified: cell.charge,
            updraft_y,
            temperature_c: cell.temperature,
        };
        let active_status_tags = status_hint.active_status_tags();
        ChemSample {
            pos_xz: [sx, sz],
            in_bounds,
            cell,
            updraft_y,
            wind_xz,
            conductive,
            active_status_tags,
            status_hint,
        }
    }

    fn sample_bilinear_raw(&self, wx: f32, wz: f32) -> (ChemCell, f32, [f32; 2], bool, bool) {
        let gx = self.config.grid_x;
        let gz = self.config.grid_z;
        let needed = (gx as usize).saturating_mul(gz as usize);
        if !wx.is_finite()
            || !wz.is_finite()
            || gx < MIN_FIELD_DIM
            || gz < MIN_FIELD_DIM
            || !self.config.cell_size.is_finite()
            || self.config.cell_size <= 0.0
            || self.cells.len() < needed
            || self.updraft_y.len() < needed
            || self.local_wind_xz.len() < needed
            || self.conductive_mask.len() < needed
        {
            return (
                ChemCell::ambient(self.config.ambient_temp_c),
                0.0,
                self.config.base_wind_xz,
                false,
                false,
            );
        }
        let fx = (wx - self.origin_x()) / self.config.cell_size;
        let fz = (wz - self.origin_z()) / self.config.cell_size;
        let max_x = (gx - 1) as f32;
        let max_z = (gz - 1) as f32;
        let in_bounds = fx >= 0.0 && fz >= 0.0 && fx <= max_x && fz <= max_z;

        let fx_c = fx.clamp(0.0, max_x);
        let fz_c = fz.clamp(0.0, max_z);

        let ix0 = (fx_c.floor() as u32).min(gx - 2);
        let iz0 = (fz_c.floor() as u32).min(gz - 2);
        let u = (fx_c - ix0 as f32).clamp(0.0, 1.0);
        let v = (fz_c - iz0 as f32).clamp(0.0, 1.0);

        let i00 = self.idx(ix0, iz0);
        let i10 = self.idx(ix0 + 1, iz0);
        let i01 = self.idx(ix0, iz0 + 1);
        let i11 = self.idx(ix0 + 1, iz0 + 1);

        let w00 = (1.0 - u) * (1.0 - v);
        let w10 = u * (1.0 - v);
        let w01 = (1.0 - u) * v;
        let w11 = u * v;

        let c00 = self.cells[i00];
        let c10 = self.cells[i10];
        let c01 = self.cells[i01];
        let c11 = self.cells[i11];

        let bilerp = |a: f32, b: f32, c: f32, d: f32| a * w00 + b * w10 + c * w01 + d * w11;

        let cell = ChemCell {
            temperature: bilerp(c00.temperature, c10.temperature, c01.temperature, c11.temperature),
            moisture: bilerp(c00.moisture, c10.moisture, c01.moisture, c11.moisture),
            fuel: bilerp(c00.fuel, c10.fuel, c01.fuel, c11.fuel),
            burn: bilerp(c00.burn, c10.burn, c01.burn, c11.burn),
            char_ash: bilerp(c00.char_ash, c10.char_ash, c01.char_ash, c11.char_ash),
            charge: bilerp(c00.charge, c10.charge, c01.charge, c11.charge),
            oil: bilerp(c00.oil, c10.oil, c01.oil, c11.oil),
            frost: bilerp(c00.frost, c10.frost, c01.frost, c11.frost),
        }
        .sanitized();

        let updraft_y = sanitize_f32(
            bilerp(
                self.updraft_y[i00],
                self.updraft_y[i10],
                self.updraft_y[i01],
                self.updraft_y[i11],
            ),
            0.0,
        )
        .max(0.0);

        let lw00 = self.local_wind_xz[i00];
        let lw10 = self.local_wind_xz[i10];
        let lw01 = self.local_wind_xz[i01];
        let lw11 = self.local_wind_xz[i11];
        let wind_xz = [
            sanitize_f32(
                self.config.base_wind_xz[0] + bilerp(lw00[0], lw10[0], lw01[0], lw11[0]),
                0.0,
            ),
            sanitize_f32(
                self.config.base_wind_xz[1] + bilerp(lw00[1], lw10[1], lw01[1], lw11[1]),
                0.0,
            ),
        ];

        let nx = (fx_c.round() as u32).min(gx - 1);
        let nz = (fz_c.round() as u32).min(gz - 1);
        let ni = self.idx(nx, nz);
        let conductive = self.conductive_mask[ni] != 0
            || cell.moisture >= self.config.charge_conductivity_threshold;

        (cell, updraft_y, wind_xz, conductive, in_bounds)
    }
}

/// Compact inspect snapshot returned by CLI `splax chem inspect` and Studio UI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChemistryInspectSnapshot {
    pub enabled: bool,
    pub grid_x: u32,
    pub grid_z: u32,
    pub cell_size: f32,
    pub world_size: [f32; 2],
    pub origin_xz: [f32; 2],
    pub base_wind_xz: [f32; 2],
    pub sim_time: f32,
    pub step_count: u64,
    pub min_temp_c: f32,
    pub max_temp_c: f32,
    pub avg_temp_c: f32,
    pub active_burn_cells: u32,
    pub charred_cells: u32,
    pub wet_cells: u32,
    pub frozen_cells: u32,
    pub charged_cells: u32,
    pub oil_cells: u32,
    pub conductive_cells: u32,
    pub max_updraft_y: f32,
    pub sparse_override_count: usize,
}

/// First-class ECS Environment Field component supporting sparse RON persistence
/// and clean Edit ↔ Play snapshot rollback via `#[serde(skip)]` runtime grid state.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EnvironmentFieldComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub config: EnvironmentFieldConfig,
    #[serde(default = "default_true")]
    pub seed_from_scene_terrain: bool,
    /// Sparse per-cell overrides keyed by linear cell index (`iz * grid_x + ix`),
    /// keeping RON/JSON scene files ultra-compact while persisting sculpted elemental states.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sparse_overrides: BTreeMap<u32, ChemCell>,

    #[serde(skip)]
    #[schemars(skip)]
    pub runtime_grid: Option<EnvironmentFieldGrid>,
    #[serde(skip, default = "default_true")]
    #[schemars(skip)]
    pub dirty_texture: bool,
}

impl Default for EnvironmentFieldComp {
    fn default() -> Self {
        Self {
            enabled: true,
            config: EnvironmentFieldConfig::default(),
            seed_from_scene_terrain: true,
            sparse_overrides: BTreeMap::new(),
            runtime_grid: None,
            dirty_texture: true,
        }
    }
}

impl EnvironmentFieldComp {
    pub fn new(config: EnvironmentFieldConfig) -> Self {
        Self {
            config: config.sanitized(),
            ..Self::default()
        }
    }

    /// Ensure `runtime_grid` is materialized and matches `self.config` dimensions/spacing,
    /// re-applying `sparse_overrides` on creation or dimension change.
    pub fn ensure_grid(&mut self) -> &mut EnvironmentFieldGrid {
        let desired = self.config.sanitized();
        let needs_rebuild = match self.runtime_grid.as_ref() {
            None => true,
            Some(g) => {
                g.config.grid_x != desired.grid_x
                    || g.config.grid_z != desired.grid_z
                    || (g.config.cell_size - desired.cell_size).abs() > 1e-6
                    || g.config.auto_center != desired.auto_center
                    || (!desired.auto_center
                        && ((g.config.origin_xz[0] - desired.origin_xz[0]).abs() > 1e-5
                            || (g.config.origin_xz[1] - desired.origin_xz[1]).abs() > 1e-5))
            }
        };

        if needs_rebuild {
            let mut grid = EnvironmentFieldGrid::new(desired);
            let len = grid.cells.len();
            for (&idx, &cell) in &self.sparse_overrides {
                if (idx as usize) < len {
                    grid.cells[idx as usize] = cell.sanitized();
                }
            }
            self.runtime_grid = Some(grid);
            self.dirty_texture = true;
        } else if let Some(ref mut g) = self.runtime_grid {
            // Sync live simulation parameters (wind, spread rate, cooling, etc.) without wiping state
            g.config = desired;
        }

        self.runtime_grid
            .as_mut()
            .expect("environment field runtime grid materialized")
    }

    /// Seed `runtime_grid` from a scene `TerrainComp` while preserving any persisted `sparse_overrides`.
    pub fn seed_from_terrain_with_overrides(
        &mut self,
        terrain: &TerrainComp,
        terrain_global: Mat4,
    ) {
        let overrides = self.sparse_overrides.clone();
        let grid = self.ensure_grid();
        grid.seed_from_terrain(terrain, terrain_global);
        let len = grid.cells.len();
        for (idx, cell) in overrides {
            if (idx as usize) < len {
                grid.cells[idx as usize] = cell.sanitized();
            }
        }
        self.dirty_texture = true;
    }

    /// Drop transient runtime grid & mark GPU texture dirty (called on Edit/Play rollback).
    pub fn reset_runtime_state(&mut self) {
        self.runtime_grid = None;
        self.dirty_texture = true;
    }

    /// Capture cells that differ from the ambient baseline into `sparse_overrides` for RON saving.
    pub fn commit_overrides_from_grid(&mut self) {
        let Some(ref grid) = self.runtime_grid else {
            return;
        };
        let baseline = ChemCell::ambient(grid.config.ambient_temp_c);
        self.sparse_overrides.clear();
        for (idx, cell) in grid.cells.iter().enumerate() {
            let clean = cell.sanitized();
            if !clean.approx_eq(&baseline, 0.25, 1e-3) {
                self.sparse_overrides.insert(idx as u32, clean);
            }
        }
    }

    /// Build a structured inspect summary without mutating `self`.
    pub fn inspect_snapshot(&self) -> ChemistryInspectSnapshot {
        let cfg = self.config.sanitized();
        let grid_ref = self.runtime_grid.as_ref();
        let (
            sim_time,
            step_count,
            min_temp_c,
            max_temp_c,
            avg_temp_c,
            active_burn_cells,
            charred_cells,
            wet_cells,
            frozen_cells,
            charged_cells,
            oil_cells,
            conductive_cells,
            max_updraft_y,
        ) = if let Some(g) = grid_ref {
            let mut min_t = f32::INFINITY;
            let mut max_t = f32::NEG_INFINITY;
            let mut sum_t = 0.0f64;
            let mut burn_c = 0u32;
            let mut char_c = 0u32;
            let mut wet_c = 0u32;
            let mut frost_c = 0u32;
            let mut charge_c = 0u32;
            let mut oil_c = 0u32;
            let mut cond_c = 0u32;
            let mut max_up = 0.0f32;

            for (i, c) in g.cells.iter().enumerate() {
                let t = sanitize_f32(c.temperature, cfg.ambient_temp_c);
                min_t = min_t.min(t);
                max_t = max_t.max(t);
                sum_t += t as f64;
                if c.burn > 0.05 {
                    burn_c += 1;
                }
                if c.char_ash > 0.10 {
                    char_c += 1;
                }
                if c.moisture > 0.35 {
                    wet_c += 1;
                }
                if c.frost > 0.25 {
                    frost_c += 1;
                }
                if c.charge > 0.12 {
                    charge_c += 1;
                }
                if c.oil > 0.10 {
                    oil_c += 1;
                }
                if g.conductive_mask.get(i).copied().unwrap_or(0) != 0 {
                    cond_c += 1;
                }
                let u = sanitize_f32(g.updraft_y.get(i).copied().unwrap_or(0.0), 0.0);
                max_up = max_up.max(u);
            }
            let denom = g.cells.len().max(1) as f64;
            if !min_t.is_finite() {
                min_t = cfg.ambient_temp_c;
                max_t = cfg.ambient_temp_c;
            }
            (
                g.sim_time,
                g.step_count,
                min_t,
                max_t,
                (sum_t / denom) as f32,
                burn_c,
                char_c,
                wet_c,
                frost_c,
                charge_c,
                oil_c,
                cond_c,
                max_up,
            )
        } else {
            let total_cells = (cfg.grid_x as usize) * (cfg.grid_z as usize);
            let mut min_t = cfg.ambient_temp_c;
            let mut max_t = cfg.ambient_temp_c;
            let mut sum_t = (total_cells as f64) * (cfg.ambient_temp_c as f64);
            let mut burn_c = 0u32;
            let mut char_c = 0u32;
            let mut wet_c = 0u32;
            let mut frost_c = 0u32;
            let mut charge_c = 0u32;
            let mut oil_c = 0u32;

            for (&idx, c) in &self.sparse_overrides {
                if (idx as usize) >= total_cells {
                    continue;
                }
                let clean = c.sanitized();
                min_t = min_t.min(clean.temperature);
                max_t = max_t.max(clean.temperature);
                sum_t += (clean.temperature - cfg.ambient_temp_c) as f64;
                if clean.burn > 0.05 {
                    burn_c += 1;
                }
                if clean.char_ash > 0.10 {
                    char_c += 1;
                }
                if clean.moisture > 0.35 {
                    wet_c += 1;
                }
                if clean.frost > 0.25 {
                    frost_c += 1;
                }
                if clean.charge > 0.12 {
                    charge_c += 1;
                }
                if clean.oil > 0.10 {
                    oil_c += 1;
                }
            }
            (
                0.0,
                0,
                min_t,
                max_t,
                (sum_t / (total_cells.max(1) as f64)) as f32,
                burn_c,
                char_c,
                wet_c,
                frost_c,
                charge_c,
                oil_c,
                0,
                0.0,
            )
        };

        ChemistryInspectSnapshot {
            enabled: self.enabled,
            grid_x: cfg.grid_x,
            grid_z: cfg.grid_z,
            cell_size: cfg.cell_size,
            world_size: [
                (cfg.grid_x.saturating_sub(1) as f32) * cfg.cell_size,
                (cfg.grid_z.saturating_sub(1) as f32) * cfg.cell_size,
            ],
            origin_xz: cfg.effective_origin(),
            base_wind_xz: cfg.base_wind_xz,
            sim_time,
            step_count,
            min_temp_c,
            max_temp_c,
            avg_temp_c,
            active_burn_cells,
            charred_cells,
            wet_cells,
            frozen_cells,
            charged_cells,
            oil_cells,
            conductive_cells,
            max_updraft_y,
            sparse_override_count: self.sparse_overrides.len(),
        }
    }
}
