use crate::climate::{ClimateConfig, ClimateField, generate_climate_field};
use crate::graph::{GrammarRule, PcgLandmarkKind, PcgNode, PcgWorldRecipe, ZoneCoord};
use crate::whittaker::{
    WhittakerBiomeKind, apply_whittaker_biomes, default_whittaker_palette, whittaker_scatter_rules,
};
use engine_terrain::TerrainComp;
use engine_terrain::generator::{TerrainGenConfig, fbm_2d, ridged_fbm_2d, smoothstep};
use engine_terrain::grid::{HeightfieldGrid, sanitize_f32};
use engine_terrain::spline::{TerrainSpline, TerrainSplineKind, apply_spline, sample_catmull_rom};
use glam::Vec2;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Deterministic prop / destructible landmark blueprint produced by the PCG compiler.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CompiledPropSpec {
    pub name: String,
    pub kind: PcgLandmarkKind,
    pub pos: [f32; 3],
    pub yaw_deg: f32,
    pub scale: f32,
    pub biome_id: u8,
}

/// Initial per-cell ecological chemistry seed fed to `engine-chemistry` (`EnvironmentFieldGrid`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChemCellSeed {
    pub temperature: f32,
    pub moisture: f32,
    pub fuel: f32,
    pub oil: f32,
}

/// Complete deterministic output of `compile_world_recipe`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CompiledWorldPlan {
    pub terrain: TerrainComp,
    pub climate: ClimateField,
    pub chem_grid_x: u32,
    pub chem_grid_z: u32,
    pub chem_cell_size: f32,
    pub chem_seeds: Vec<ChemCellSeed>,
    pub props: Vec<CompiledPropSpec>,
    pub biome_histogram: BTreeMap<String, u32>,
    pub recipe_hash: u64,
    #[serde(default)]
    pub recipe_name: String,
    #[serde(default)]
    pub seed: u32,
    #[serde(default)]
    pub zone: ZoneCoord,
    #[serde(default)]
    pub node_count: usize,
}

/// Compact structured summary snapshot for CLI `splax pcg inspect` and Studio UI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PcgInspectSnapshot {
    pub recipe_name: String,
    pub seed: u32,
    pub zone: [i32; 2],
    pub node_count: usize,
    pub grid_dims: [u32; 2],
    pub prop_count: usize,
    pub river_count: usize,
    pub biome_histogram: BTreeMap<String, u32>,
    pub recipe_hash: u64,
}

/// Inspect a `CompiledWorldPlan` into a compact, serializable snapshot.
pub fn inspect_compiled_plan(plan: &CompiledWorldPlan) -> PcgInspectSnapshot {
    let river_count = plan
        .terrain
        .splines
        .iter()
        .filter(|s| s.kind == TerrainSplineKind::River)
        .count();
    PcgInspectSnapshot {
        recipe_name: plan.recipe_name.clone(),
        seed: plan.seed,
        zone: [plan.zone.qx, plan.zone.qz],
        node_count: plan.node_count,
        grid_dims: [plan.climate.grid_x, plan.climate.grid_z],
        prop_count: plan.props.len(),
        river_count,
        biome_histogram: plan.biome_histogram.clone(),
        recipe_hash: plan.recipe_hash,
    }
}

/// Cross-platform deterministic 64-bit FNV-1a hasher (never relies on SipHash or `HashMap`).
struct DetHasher(u64);

impl DetHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_f32(&mut self, v: f32) {
        // Normalize -0.0 to +0.0 and NaN to canonical 0.0
        let clean = if !v.is_finite() || v == 0.0 { 0.0 } else { v };
        self.write_bytes(&clean.to_bits().to_le_bytes());
    }

    #[inline]
    fn write_str(&mut self, s: &str) {
        self.write_u32(s.len() as u32);
        self.write_bytes(s.as_bytes());
    }

    #[inline]
    fn finish(self) -> u64 {
        self.0.max(1)
    }
}

/// Deterministic SplitMix64 PRNG (identical output across all platforms).
struct SplitMix64(u64);

impl SplitMix64 {
    fn from_seed(seed: u32, qx: i32, qz: i32) -> Self {
        let mut s = (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        s ^= (qx as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        s ^= (qz as u32 as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        Self(s.wrapping_add(0x2545_f491_4f6c_dd1d))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as u32) as f32 / 16_777_216.0
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        if len < 2 {
            return;
        }
        for i in (1..len).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Compute a deterministic 64-bit structural hash of a sanitized `PcgWorldRecipe`.
pub fn hash_world_recipe(recipe: &PcgWorldRecipe) -> u64 {
    let r = recipe.sanitized();
    let mut h = DetHasher::new();
    h.write_str("engine_pcg_recipe_v1");
    h.write_str(&r.name);
    h.write_u32(r.seed);
    h.write_i32(r.zone.qx);
    h.write_i32(r.zone.qz);
    h.write_u32(r.grid_x);
    h.write_u32(r.grid_z);
    h.write_f32(r.cell_size);
    h.write_u32(r.chunk_size);
    h.write_u32(r.nodes.len() as u32);
    for node in &r.nodes {
        match node {
            PcgNode::BaseRelief {
                amplitude,
                frequency,
                octaves,
                ridge_weight,
                terrace_steps,
                island_falloff,
            } => {
                h.write_u32(1);
                h.write_f32(*amplitude);
                h.write_f32(*frequency);
                h.write_u32(*octaves);
                h.write_f32(*ridge_weight);
                h.write_u32(terrace_steps.unwrap_or(0));
                h.write_f32(*island_falloff);
            }
            PcgNode::Erosion {
                iterations,
                thermal_talus,
                hydraulic_strength,
            } => {
                h.write_u32(2);
                h.write_u32(*iterations);
                h.write_f32(*thermal_talus);
                h.write_f32(*hydraulic_strength);
            }
            PcgNode::WatershedRiver {
                source_count,
                min_length,
                width,
                falloff,
                depth,
                flow_speed,
            } => {
                h.write_u32(3);
                h.write_u32(*source_count);
                h.write_u32(*min_length);
                h.write_f32(*width);
                h.write_f32(*falloff);
                h.write_f32(*depth);
                h.write_f32(*flow_speed);
            }
            PcgNode::RoadSpline {
                name,
                waypoints_xz,
                width,
                depth,
            } => {
                h.write_u32(4);
                h.write_str(name);
                h.write_u32(waypoints_xz.len() as u32);
                for p in waypoints_xz {
                    h.write_f32(p[0]);
                    h.write_f32(p[1]);
                }
                h.write_f32(*width);
                h.write_f32(*depth);
            }
            PcgNode::ClimateAndBiomes {
                climate,
                water_level,
            } => {
                h.write_u32(5);
                h.write_f32(climate.prevailing_wind_xz[0]);
                h.write_f32(climate.prevailing_wind_xz[1]);
                h.write_f32(climate.base_temperature);
                h.write_f32(climate.altitude_lapse_rate);
                h.write_f32(climate.latitude_gradient);
                h.write_f32(climate.moisture_bias);
                h.write_f32(climate.rain_shadow_strength);
                h.write_f32(climate.water_moisture_radius);
                h.write_u32(climate.seed);
                if let Some(wl) = water_level {
                    h.write_u32(1);
                    h.write_f32(*wl);
                } else {
                    h.write_u32(0);
                }
            }
            PcgNode::LandmarkGrammar { rules } => {
                h.write_u32(6);
                h.write_u32(rules.len() as u32);
                for rule in rules {
                    h.write_str(&rule.name);
                    h.write_u32(rule.kind as u32);
                    h.write_u32(rule.count);
                    h.write_f32(rule.min_spacing);
                    h.write_u32(rule.allowed_biomes.len() as u32);
                    for b in &rule.allowed_biomes {
                        h.write_u32(b.index() as u32);
                    }
                    h.write_f32(rule.max_slope_deg);
                    h.write_u32(u32::from(rule.near_river));
                    h.write_f32(rule.min_water_clearance);
                    h.write_f32(rule.scale_range[0]);
                    h.write_f32(rule.scale_range[1]);
                }
            }
        }
    }
    h.finish()
}

struct TracedRiver {
    spline: TerrainSpline,
    samples: Vec<(Vec2, Vec2)>,
}

/// Compile a declarative `PcgWorldRecipe` into a deterministic `CompiledWorldPlan`.
pub fn compile_world_recipe(recipe: &PcgWorldRecipe) -> CompiledWorldPlan {
    let r = recipe.sanitized();
    let recipe_hash = hash_world_recipe(&r);
    let mut rng = SplitMix64::from_seed(r.seed, r.zone.qx, r.zone.qz);

    let palette = default_whittaker_palette();
    let max_biome_id = palette.len().saturating_sub(1) as u8;

    let mut grid = HeightfieldGrid::new(r.grid_x, r.grid_z, r.cell_size, r.chunk_size);
    // Pre-scan water level so watershed rivers know target basin elevation even if declared earlier
    let pre_water_level = r.nodes.iter().rev().find_map(|n| match n {
        PcgNode::ClimateAndBiomes { water_level, .. } => *water_level,
        _ => None,
    });
    grid.water_level = pre_water_level;

    let zone_off_x = (r.zone.qx as f32) * grid.world_size_x();
    let zone_off_z = (r.zone.qz as f32) * grid.world_size_z();

    let mut terrain_cfg = TerrainGenConfig {
        seed: r.seed,
        grid_x: r.grid_x,
        grid_z: r.grid_z,
        cell_size: r.cell_size,
        chunk_size: r.chunk_size,
        amplitude: 0.0,
        frequency: 0.16,
        octaves: 4,
        ridge_weight: 0.35,
        terrace_steps: None,
        island_falloff: 0.0,
        erosion_iterations: 0,
        water_level: pre_water_level,
        contour_enabled: true,
        contour_step: 0.42,
        cliff_fill_enabled: true,
        scatter_enabled: true,
        scatter_density: 1.0,
        splat_scale: 0.96,
        outline_group_id: 1,
        ..TerrainGenConfig::default()
    };

    let mut compiled_splines: Vec<TerrainSpline> = Vec::new();
    let mut traced_rivers: Vec<TracedRiver> = Vec::new();
    let mut climate_opt: Option<ClimateField> = None;
    let mut climate_applied = false;
    let mut props: Vec<CompiledPropSpec> = Vec::new();
    let mut placed_footprints: Vec<(Vec2, f32)> = Vec::new();

    for node in &r.nodes {
        match node {
            PcgNode::BaseRelief {
                amplitude,
                frequency,
                octaves,
                ridge_weight,
                terrace_steps,
                island_falloff,
            } => {
                terrain_cfg.amplitude = *amplitude;
                terrain_cfg.frequency = *frequency;
                terrain_cfg.octaves = *octaves;
                terrain_cfg.ridge_weight = *ridge_weight;
                terrain_cfg.terrace_steps = *terrace_steps;
                terrain_cfg.island_falloff = *island_falloff;

                apply_base_relief(
                    &mut grid,
                    r.seed,
                    zone_off_x,
                    zone_off_z,
                    *amplitude,
                    *frequency,
                    *octaves,
                    *ridge_weight,
                    *terrace_steps,
                    *island_falloff,
                );
            }
            PcgNode::Erosion {
                iterations,
                thermal_talus,
                hydraulic_strength,
            } => {
                apply_erosion(&mut grid, *iterations, *thermal_talus, *hydraulic_strength);
            }
            PcgNode::WatershedRiver {
                source_count,
                min_length,
                width,
                falloff,
                depth,
                flow_speed,
            } => {
                let rivers = trace_watershed_rivers(
                    &grid,
                    *source_count,
                    *min_length,
                    *width,
                    *falloff,
                    *depth,
                    *flow_speed,
                    traced_rivers.len(),
                );
                for tr in rivers {
                    carve_sloped_watershed_river(&mut grid, &tr, max_biome_id);
                    compiled_splines.push(tr.spline.clone());
                    traced_rivers.push(tr);
                }
            }
            PcgNode::RoadSpline {
                name,
                waypoints_xz,
                width,
                depth,
            } => {
                if waypoints_xz.len() >= 2 {
                    let sp = TerrainSpline {
                        name: name.clone(),
                        kind: TerrainSplineKind::Road,
                        points_xz: waypoints_xz.clone(),
                        spline3d: None,
                        width: *width,
                        falloff: (*width * 0.9).max(0.2),
                        depth: *depth,
                        biome_id: WhittakerBiomeKind::AridSteppe.index(),
                        flow_speed: 0.0,
                    };
                    apply_spline(&mut grid, &sp, max_biome_id);
                    compiled_splines.push(sp);
                }
            }
            PcgNode::ClimateAndBiomes {
                climate: clim_cfg,
                water_level,
            } => {
                grid.water_level = *water_level;
                terrain_cfg.water_level = *water_level;
                let cf = generate_climate_field(&grid, clim_cfg);
                apply_whittaker_biomes(&mut grid, &cf);
                climate_opt = Some(cf);
                climate_applied = true;
            }
            PcgNode::LandmarkGrammar { rules } => {
                if !climate_applied {
                    let cf = generate_climate_field(&grid, &ClimateConfig::default());
                    apply_whittaker_biomes(&mut grid, &cf);
                    climate_opt = Some(cf);
                    climate_applied = true;
                }
                for rule in rules {
                    place_grammar_rule(
                        &grid,
                        rule,
                        &traced_rivers,
                        &mut rng,
                        &mut props,
                        &mut placed_footprints,
                    );
                }
            }
        }
    }

    let climate = match climate_opt {
        Some(cf) => cf,
        None => {
            let cf = generate_climate_field(&grid, &ClimateConfig::default());
            apply_whittaker_biomes(&mut grid, &cf);
            cf
        }
    };

    // Build deterministic biome histogram (BTreeMap = strictly sorted keys)
    let mut biome_histogram: BTreeMap<String, u32> = BTreeMap::new();
    for &b in &grid.biomes {
        let name = WhittakerBiomeKind::from_index(b).as_str().to_string();
        *biome_histogram.entry(name).or_insert(0) += 1;
    }

    // Generate 1:1 Chemistry cell seeds from Whittaker biomes + climate + placed props
    let chem_seeds = build_chem_seeds(&grid, &climate, &palette, &props);

    // Construct TerrainComp with exact sparse delta synchronization so RON/JSON roundtrip
    // reproduces the compiled PCG heights, Whittaker biomes, and river flow bit-for-bit!
    let biome_layers = palette.iter().map(|s| s.biome_layer.clone()).collect();
    let scatter_rules = whittaker_scatter_rules(&palette);

    let mut terrain = TerrainComp::new(terrain_cfg.sanitized());
    terrain.biomes = biome_layers;
    terrain.splines = compiled_splines;
    terrain.scatter_rules = scatter_rules;

    let base_grid = terrain.materialize_grid();
    let cell_count = grid.cell_count();
    for i in 0..cell_count {
        let target_h = sanitize_f32(grid.heights[i], 0.0).clamp(-32.0, 32.0);
        let base_h = sanitize_f32(base_grid.heights[i], 0.0);
        let dh = target_h - base_h;
        if dh.abs() > 1e-6 {
            terrain.height_deltas.insert(i as u32, dh);
        }
        let target_b = grid.biomes[i].min(max_biome_id);
        if target_b != base_grid.biomes[i] {
            terrain.biome_overrides.insert(i as u32, target_b);
        }
        let tf = [
            sanitize_f32(grid.flow[i][0], 0.0).clamp(-12.0, 12.0),
            sanitize_f32(grid.flow[i][1], 0.0).clamp(-12.0, 12.0),
        ];
        let bf = base_grid.flow[i];
        if (tf[0] - bf[0]).abs() > 1e-5 || (tf[1] - bf[1]).abs() > 1e-5 {
            terrain.flow_overrides.insert(i as u32, tf);
        }
    }
    terrain.ensure_grid();

    CompiledWorldPlan {
        chem_grid_x: grid.grid_x,
        chem_grid_z: grid.grid_z,
        chem_cell_size: grid.cell_size,
        chem_seeds,
        terrain,
        climate,
        props,
        biome_histogram,
        recipe_hash,
        recipe_name: r.name,
        seed: r.seed,
        zone: r.zone,
        node_count: r.nodes.len(),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_base_relief(
    grid: &mut HeightfieldGrid,
    seed: u32,
    zone_off_x: f32,
    zone_off_z: f32,
    amplitude: f32,
    frequency: f32,
    octaves: u32,
    ridge_weight: f32,
    terrace_steps: Option<u32>,
    island_falloff: f32,
) {
    let half_x = (grid.world_size_x() * 0.5).max(1e-3);
    let half_z = (grid.world_size_z() * 0.5).max(1e-3);

    for iz in 0..grid.grid_z {
        for ix in 0..grid.grid_x {
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            let wx = lx + zone_off_x;
            let wz = lz + zone_off_z;

            let fbm = fbm_2d(wx * frequency, wz * frequency, octaves, seed);
            let ridge = ridged_fbm_2d(
                wx * frequency * 0.85,
                wz * frequency * 0.85,
                octaves,
                seed.wrapping_add(1013),
            );
            let combined = fbm * (1.0 - ridge_weight) + (ridge * 2.0 - 1.0) * ridge_weight;
            let mut h = combined * amplitude;

            if island_falloff > 1e-4 {
                let nx = lx / half_x;
                let nz = lz / half_z;
                let rad = (nx * nx + nz * nz).sqrt().clamp(0.0, 1.414);
                let mask = smoothstep(1.05, 0.30, rad);
                let edge_drop = (1.0 - mask) * amplitude * 1.15 * island_falloff;
                h -= edge_drop;
            }

            if let Some(steps) = terrace_steps {
                if amplitude > 1e-4 && steps >= 2 {
                    let step_h = (amplitude * 2.0) / (steps as f32);
                    let raw_band = h / step_h;
                    let base = raw_band.floor();
                    let frac = raw_band - base;
                    let shaped = base + smoothstep(0.72, 0.96, frac);
                    h = shaped * step_h;
                }
            }

            let idx = grid.idx(ix, iz);
            grid.heights[idx] = sanitize_f32(grid.heights[idx] + h, 0.0).clamp(-32.0, 32.0);
        }
    }
}

fn apply_erosion(
    grid: &mut HeightfieldGrid,
    iterations: u32,
    thermal_talus: f32,
    hydraulic_strength: f32,
) {
    let gx = grid.grid_x as usize;
    let gz = grid.grid_z as usize;
    if iterations == 0 || gx < 3 || gz < 3 {
        return;
    }

    let len = gx * gz;
    let talus = thermal_talus.max(grid.cell_size * 0.2);
    let mut scratch = vec![0.0f32; len];
    let mut receivers: Vec<Option<usize>> = vec![None; len];
    let mut accum: Vec<f32> = vec![1.0; len];
    let mut order: Vec<usize> = (0..len).collect();

    const D8: [(i32, i32, f32); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, std::f32::consts::SQRT_2),
        (1, -1, std::f32::consts::SQRT_2),
        (-1, 1, std::f32::consts::SQRT_2),
        (1, 1, std::f32::consts::SQRT_2),
    ];

    for _ in 0..iterations {
        // 1. Thermal talus relaxation pass
        scratch.copy_from_slice(&grid.heights);
        for iz in 1..(gz - 1) {
            for ix in 1..(gx - 1) {
                let i = iz * gx + ix;
                let hc = grid.heights[i];
                let mut delta = 0.0f32;
                for &(dx, dz, dist) in &D8 {
                    let ni = ((iz as i32 + dz) as usize) * gx + ((ix as i32 + dx) as usize);
                    let d = hc - grid.heights[ni];
                    let t_dist = talus * dist;
                    if d > t_dist {
                        delta -= (d - t_dist) * 0.09;
                    } else if d < -t_dist {
                        delta += (-d - t_dist) * 0.09;
                    }
                }
                scratch[i] = sanitize_f32(hc + delta, hc).clamp(-32.0, 32.0);
            }
        }
        std::mem::swap(&mut grid.heights, &mut scratch);

        // 2. Deterministic D8 flow-accumulation hydraulic carving pass
        if hydraulic_strength > 1e-4 {
            receivers.fill(None);
            accum.fill(1.0);
            for iz in 1..(gz - 1) {
                for ix in 1..(gx - 1) {
                    let i = iz * gx + ix;
                    let hc = grid.heights[i];
                    let mut best_slope = 0.0f32;
                    let mut best_n = None;
                    for &(dx, dz, dist) in &D8 {
                        let ni = ((iz as i32 + dz) as usize) * gx + ((ix as i32 + dx) as usize);
                        let drop = hc - grid.heights[ni];
                        let s = drop / (dist * grid.cell_size);
                        if s > best_slope {
                            best_slope = s;
                            best_n = Some(ni);
                        }
                    }
                    receivers[i] = best_n;
                }
            }

            // Sort cells from highest to lowest (deterministic tie-break by linear index)
            order.sort_by(|&a, &b| {
                grid.heights[b]
                    .total_cmp(&grid.heights[a])
                    .then_with(|| a.cmp(&b))
            });
            for &i in &order {
                if let Some(ni) = receivers[i] {
                    accum[ni] = (accum[ni] + accum[i]).min(4096.0);
                }
            }

            scratch.copy_from_slice(&grid.heights);
            for iz in 1..(gz - 1) {
                for ix in 1..(gx - 1) {
                    let i = iz * gx + ix;
                    if let Some(ni) = receivers[i] {
                        let drop = (grid.heights[i] - grid.heights[ni]).max(0.0);
                        let carve = (hydraulic_strength
                            * 0.018
                            * accum[i].sqrt().min(12.0)
                            * drop.min(1.0))
                        .min(drop * 0.35);
                        scratch[i] = (scratch[i] - carve).clamp(-32.0, 32.0);
                        // Deposit a fraction downstream for realistic alluvial fans
                        scratch[ni] = (scratch[ni] + carve * 0.25).clamp(-32.0, 32.0);
                    }
                }
            }
            std::mem::swap(&mut grid.heights, &mut scratch);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_watershed_rivers(
    grid: &HeightfieldGrid,
    source_count: u32,
    min_length: u32,
    width: f32,
    falloff: f32,
    depth: f32,
    flow_speed: f32,
    existing_count: usize,
) -> Vec<TracedRiver> {
    let gx = grid.grid_x as usize;
    let gz = grid.grid_z as usize;
    if source_count == 0 || gx < 4 || gz < 4 {
        return Vec::new();
    }

    let mut min_h = f32::INFINITY;
    let mut max_h = f32::NEG_INFINITY;
    for &h in &grid.heights {
        if h.is_finite() {
            min_h = min_h.min(h);
            max_h = max_h.max(h);
        }
    }
    if !min_h.is_finite() || !max_h.is_finite() || (max_h - min_h) < 0.05 {
        return Vec::new();
    }

    let wl = grid.water_level.filter(|w| w.is_finite());
    let elev_thresh = min_h + (max_h - min_h) * 0.52;
    let source_min_h = wl.map_or(elev_thresh, |w| elev_thresh.max(w + 0.22));

    let margin_x = if gx >= 8 { 2 } else { 1 };
    let margin_z = if gz >= 8 { 2 } else { 1 };
    let mut candidates: Vec<(usize, usize, f32)> = Vec::new();
    for iz in margin_z..(gz - margin_z) {
        for ix in margin_x..(gx - margin_x) {
            let h = grid.height_at_vertex(ix as u32, iz as u32);
            if h >= source_min_h {
                candidates.push((ix, iz, h));
            }
        }
    }
    // Highest ridge/saddle candidates first, deterministic tie-break by (iz, ix)
    candidates.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    const D8: [(i32, i32); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];

    let min_source_sep = (grid.world_size_x().min(grid.world_size_z()) * 0.22).max(width * 3.5);
    let effective_min_len = (min_length as usize).clamp(3, (gx + gz).max(3));
    let max_steps = (gx + gz) * 2;

    let mut chosen_sources: Vec<Vec2> = Vec::new();
    let mut emitted: Vec<TracedRiver> = Vec::new();
    let mut visited = vec![false; gx * gz];

    for (sx, sz, _sh) in candidates {
        if emitted.len() >= source_count as usize {
            break;
        }
        let (slx, slz) = grid.vertex_local_xz(sx as u32, sz as u32);
        let sp = Vec2::new(slx, slz);
        if chosen_sources
            .iter()
            .any(|p| p.distance(sp) < min_source_sep)
        {
            continue;
        }

        visited.fill(false);
        let mut cx = sx;
        let mut cz = sz;
        let mut path: Vec<(usize, usize)> = Vec::with_capacity(64);
        path.push((cx, cz));
        visited[cz * gx + cx] = true;

        for _ in 0..max_steps {
            let cur_h = grid.height_at_vertex(cx as u32, cz as u32);
            if wl.is_some_and(|w| cur_h <= w - 0.02) && path.len() >= effective_min_len {
                break;
            }
            if cx == 0 || cz == 0 || cx + 1 >= gx || cz + 1 >= gz {
                break;
            }

            // Pick steepest strictly-downhill unvisited neighbor
            let mut best: Option<(usize, usize, f32)> = None;
            for &(dx, dz) in &D8 {
                let nx = (cx as i32 + dx) as usize;
                let nz = (cz as i32 + dz) as usize;
                let nidx = nz * gx + nx;
                if visited[nidx] {
                    continue;
                }
                let nh = grid.height_at_vertex(nx as u32, nz as u32);
                if nh < cur_h - 1e-5 {
                    let is_better = match best {
                        None => true,
                        Some((bx, bz, bh)) => {
                            nh < bh - 1e-6
                                || ((nh - bh).abs() <= 1e-6 && (nz, nx) < (bz, bx))
                        }
                    };
                    if is_better {
                        best = Some((nx, nz, nh));
                    }
                }
            }

            if let Some((nx, nz, _)) = best {
                cx = nx;
                cz = nz;
                visited[cz * gx + cx] = true;
                path.push((cx, cz));
            } else {
                break;
            }
        }

        if path.len() < effective_min_len {
            continue;
        }

        let start_h = grid.height_at_vertex(path[0].0 as u32, path[0].1 as u32);
        let end_pt = path[path.len() - 1];
        let end_h = grid.height_at_vertex(end_pt.0 as u32, end_pt.1 as u32);
        if start_h <= end_h + 1e-3 {
            continue;
        }

        // Subsample grid path into smooth Catmull-Rom control points (keeping start & end)
        let stride = (path.len() / 8).clamp(2, 5);
        let mut pts: Vec<[f32; 2]> = Vec::new();
        for (idx, &(px, pz)) in path.iter().enumerate() {
            if idx == 0 || idx + 1 == path.len() || idx % stride == 0 {
                let (lx, lz) = grid.vertex_local_xz(px as u32, pz as u32);
                pts.push([lx, lz]);
            }
        }
        if pts.len() < 3 && path.len() >= 3 {
            let mid = path[path.len() / 2];
            let (mx, mz) = grid.vertex_local_xz(mid.0 as u32, mid.1 as u32);
            pts.insert(1, [mx, mz]);
        }

        let river_num = existing_count + emitted.len() + 1;
        let spline = TerrainSpline {
            name: format!("WatershedRiver_{river_num}"),
            kind: TerrainSplineKind::River,
            points_xz: pts,
            spline3d: None,
            width,
            falloff,
            depth,
            biome_id: WhittakerBiomeKind::RiverCanyon.index(),
            flow_speed,
        };
        let samples = sample_catmull_rom(&spline.points_xz, 8);
        chosen_sources.push(sp);
        emitted.push(TracedRiver { spline, samples });
    }

    emitted
}

/// Carve a watershed river with a natural monotonic downhill bed profile (from highland headwaters
/// down to basin mouth) while populating `grid.flow`, `grid.biomes`, and `grid.moisture`.
fn carve_sloped_watershed_river(
    grid: &mut HeightfieldGrid,
    river: &TracedRiver,
    max_biome_id: u8,
) {
    let samples = &river.samples;
    if samples.len() < 2 {
        apply_spline(grid, &river.spline, max_biome_id);
        return;
    }

    let width = sanitize_f32(river.spline.width, 0.48).clamp(0.08, 12.0);
    let falloff = sanitize_f32(river.spline.falloff, 0.65).clamp(0.05, 16.0);
    let total_r = width + falloff;
    let depth = sanitize_f32(river.spline.depth, 0.55).abs().clamp(0.08, 8.0);
    let wl = grid.water_level.filter(|w| w.is_finite()).unwrap_or(-0.18);

    // 1. Sample pre-carve elevation along river and construct a strictly monotonic downhill bed profile
    let m = samples.len();
    let mut bed_h = Vec::with_capacity(m);
    for (i, (p, _)) in samples.iter().enumerate() {
        let raw_h = grid.sample_height(p.x, p.y);
        let t = i as f32 / (m - 1) as f32;
        // Upper stream carves a gully relative to terrain; lower mouth merges smoothly below water_level
        let gully_h = raw_h - depth * (0.40 + 0.25 * t);
        let mouth_target = (wl - depth * 0.55).min(gully_h);
        let target = gully_h + (mouth_target - gully_h) * (t * t);
        let mono = if i == 0 {
            target
        } else {
            target.min(bed_h[i - 1] - 0.002)
        };
        bed_h.push(mono.clamp(-32.0, 32.0));
    }

    // 2. Save heights, run `apply_spline` to populate Flow Map, RiverCanyon biome, and moisture, then restore heights
    let pre_heights = grid.heights.clone();
    apply_spline(grid, &river.spline, max_biome_id);
    grid.heights = pre_heights;

    // 3. Apply smooth sloped bed carving within the spline bounding box
    let mut min_p = Vec2::splat(f32::INFINITY);
    let mut max_p = Vec2::splat(f32::NEG_INFINITY);
    for (p, _) in samples {
        min_p = min_p.min(*p);
        max_p = max_p.max(*p);
    }
    min_p -= Vec2::splat(total_r);
    max_p += Vec2::splat(total_r);

    for iz in 0..grid.grid_z {
        for ix in 0..grid.grid_x {
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            if lx < min_p.x || lx > max_p.x || lz < min_p.y || lz > max_p.y {
                continue;
            }
            let p = Vec2::new(lx, lz);
            let mut best_d2 = f32::INFINITY;
            let mut best_bed = 0.0f32;
            for i in 0..(m - 1) {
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
                    best_bed = bed_h[i] + (bed_h[i + 1] - bed_h[i]) * t;
                }
            }
            let d = best_d2.sqrt();
            if d > total_r {
                continue;
            }
            let core_w = 1.0 - smoothstep(width * 0.7, total_r, d);
            let idx = grid.idx(ix, iz);
            let cur_h = grid.heights[idx];
            let target_h = best_bed.min(cur_h);
            grid.heights[idx] = (cur_h + (target_h - cur_h) * core_w).clamp(-32.0, 32.0);
        }
    }
}

fn spacing_ok(pos: Vec2, rule_spacing: f32, placed: &[(Vec2, f32)]) -> bool {
    for &(prev_pos, prev_spacing) in placed {
        let req = rule_spacing.max(prev_spacing);
        if pos.distance(prev_pos) < req {
            return false;
        }
    }
    true
}

fn place_grammar_rule(
    grid: &HeightfieldGrid,
    rule: &GrammarRule,
    traced_rivers: &[TracedRiver],
    rng: &mut SplitMix64,
    props_out: &mut Vec<CompiledPropSpec>,
    placed_footprints: &mut Vec<(Vec2, f32)>,
) {
    if rule.count == 0 {
        return;
    }
    let wl = grid.water_level.filter(|w| w.is_finite());

    // Special river-crossing placement for wooden bridges and `near_river` props
    if rule.kind == PcgLandmarkKind::DestructibleWoodenBridge || rule.near_river {
        let mut placed_here = 0u32;
        if !traced_rivers.is_empty() {
            let mut river_candidates: Vec<(Vec2, Vec2, f32, f32)> = Vec::new();
            for tr in traced_rivers {
                if tr.samples.len() < 4 {
                    continue;
                }
                let lo = (tr.samples.len() / 6).max(1);
                let hi = tr.samples.len().saturating_sub(lo).max(lo + 1);
                for &(pos, tan) in &tr.samples[lo..hi.min(tr.samples.len())] {
                    let tnorm = tan.normalize_or_zero();
                    if tnorm.length_squared() < 0.5 || !grid.contains_local_xz(pos.x, pos.y) {
                        continue;
                    }
                    let perp = Vec2::new(-tnorm.y, tnorm.x);
                    let bank_off = tr.spline.width + 0.35;
                    let left = pos + perp * bank_off;
                    let right = pos - perp * bank_off;
                    if !grid.contains_local_xz(left.x, left.y)
                        || !grid.contains_local_xz(right.x, right.y)
                    {
                        continue;
                    }
                    let hl = grid.sample_height(left.x, left.y);
                    let hr = grid.sample_height(right.x, right.y);
                    // Prefer level opposite banks for clean bridge spans
                    let bank_diff = (hl - hr).abs();
                    let bank_y = 0.5 * (hl + hr);
                    river_candidates.push((pos, tnorm, bank_diff, bank_y));
                }
            }
            // Sort by most level banks first (deterministic tie-break by coords)
            river_candidates.sort_by(|a, b| {
                a.2.total_cmp(&b.2)
                    .then_with(|| a.0.x.total_cmp(&b.0.x))
                    .then_with(|| a.0.y.total_cmp(&b.0.y))
            });

            for (pos, tan, _diff, bank_y) in river_candidates {
                if placed_here >= rule.count {
                    break;
                }
                let perp = Vec2::new(-tan.y, tan.x).normalize_or_zero();
                let (place_xz, place_y, yaw_deg) =
                    if rule.kind == PcgLandmarkKind::DestructibleWoodenBridge {
                        // Align local +X span strictly perpendicular to river tangent:
                        // Quat::from_rotation_y(yaw) * Vec3::X = (cos(yaw), 0, -sin(yaw)) == (perp.x, 0, perp.y)
                        let yaw = (-perp.y).atan2(perp.x).to_degrees();
                        let deck_y = wl.map_or(bank_y, |w| bank_y.max(w + 0.14));
                        (pos, deck_y, yaw)
                    } else {
                        let side = if rng.next_f32() < 0.5 { 1.0 } else { -1.0 };
                        let bank_pos = pos + perp * (side * 0.95);
                        if !grid.contains_local_xz(bank_pos.x, bank_pos.y) {
                            continue;
                        }
                        let slope = grid.sample_slope_deg(bank_pos.x, bank_pos.y);
                        if slope > rule.max_slope_deg {
                            continue;
                        }
                        let h = grid.sample_height(bank_pos.x, bank_pos.y);
                        if let Some(w) = wl {
                            if h - w < rule.min_water_clearance {
                                continue;
                            }
                        }
                        let yaw = (-perp.y).atan2(perp.x).to_degrees();
                        (bank_pos, h, yaw)
                    };

                if !spacing_ok(place_xz, rule.min_spacing, placed_footprints) {
                    continue;
                }
                let scale = rule.scale_range[0]
                    + (rule.scale_range[1] - rule.scale_range[0]) * rng.next_f32();
                let biome_id = grid.sample_biome(place_xz.x, place_xz.y);
                placed_here += 1;
                placed_footprints.push((place_xz, rule.min_spacing));
                props_out.push(CompiledPropSpec {
                    name: format!("{}_{}", rule.name, placed_here),
                    kind: rule.kind,
                    pos: [place_xz.x, place_y, place_xz.y],
                    yaw_deg,
                    scale,
                    biome_id,
                });
            }
        }
        return;
    }

    // General dry-land deterministic placement
    let gx = grid.grid_x;
    let gz = grid.grid_z;
    if gx < 3 || gz < 3 {
        return;
    }
    let mut candidates: Vec<(u32, u32)> = Vec::new();
    for iz in 1..(gz - 1) {
        for ix in 1..(gx - 1) {
            let idx = grid.idx(ix, iz);
            let biome_id = grid.biomes[idx];
            let kind = WhittakerBiomeKind::from_index(biome_id);
            if kind == WhittakerBiomeKind::RiverCanyon {
                continue;
            }
            if !rule.allowed_biomes.is_empty() && !rule.allowed_biomes.contains(&kind) {
                continue;
            }
            let f = grid.flow[idx];
            if f[0] * f[0] + f[1] * f[1] > 0.04 {
                continue;
            }
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            let h = grid.height_at_vertex(ix, iz);
            if let Some(w) = wl {
                if h - w < rule.min_water_clearance {
                    continue;
                }
            }
            let slope = grid.sample_slope_deg(lx, lz);
            if slope > rule.max_slope_deg {
                continue;
            }
            candidates.push((ix, iz));
        }
    }

    rng.shuffle(&mut candidates);
    let mut placed_here = 0u32;
    let jitter_max = grid.cell_size * 0.25;
    for (ix, iz) in candidates {
        if placed_here >= rule.count {
            break;
        }
        let (bx, bz) = grid.vertex_local_xz(ix, iz);
        let jx = (rng.next_f32() * 2.0 - 1.0) * jitter_max;
        let jz = (rng.next_f32() * 2.0 - 1.0) * jitter_max;
        let px = (bx + jx).clamp(grid.origin_x(), grid.origin_x() + grid.world_size_x());
        let pz = (bz + jz).clamp(grid.origin_z(), grid.origin_z() + grid.world_size_z());
        let pos_xz = Vec2::new(px, pz);
        if !spacing_ok(pos_xz, rule.min_spacing, placed_footprints) {
            continue;
        }
        let py = grid.sample_height(px, pz);
        let yaw_deg = rng.next_f32() * 360.0;
        let scale =
            rule.scale_range[0] + (rule.scale_range[1] - rule.scale_range[0]) * rng.next_f32();
        let biome_id = grid.sample_biome(px, pz);
        placed_here += 1;
        placed_footprints.push((pos_xz, rule.min_spacing));
        props_out.push(CompiledPropSpec {
            name: format!("{}_{}", rule.name, placed_here),
            kind: rule.kind,
            pos: [px, py, pz],
            yaw_deg,
            scale,
            biome_id,
        });
    }
}

fn build_chem_seeds(
    grid: &HeightfieldGrid,
    climate: &ClimateField,
    palette: &[crate::whittaker::WhittakerBiomeSpec],
    props: &[CompiledPropSpec],
) -> Vec<ChemCellSeed> {
    let gx = grid.grid_x as usize;
    let gz = grid.grid_z as usize;
    let len = gx * gz;
    let wl = grid.water_level.filter(|w| w.is_finite());
    let mut seeds = vec![ChemCellSeed::default(); len];

    for iz in 0..grid.grid_z {
        for ix in 0..grid.grid_x {
            let idx = grid.idx(ix, iz);
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            let h = grid.height_at_vertex(ix, iz);
            let slope = grid.sample_slope_deg(lx, lz);
            let biome_id = grid.biomes[idx] as usize;
            let spec = &palette[biome_id.min(palette.len().saturating_sub(1))];

            let clim_c = climate.temp_celsius(ix, iz);
            let (_, clim_m) = climate.sample(lx, lz);

            let f = grid.flow[idx];
            let is_wet_channel = (f[0] * f[0] + f[1] * f[1]) > 1e-4
                || wl.is_some_and(|w| h < w - 0.02);

            let temperature = (0.65 * clim_c + 0.35 * spec.ambient_temp_c).clamp(-30.0, 60.0);
            let moisture = if is_wet_channel {
                1.0
            } else {
                (0.55 * clim_m + 0.45 * spec.initial_moisture).clamp(0.0, 1.0)
            };
            let slope_factor = (slope / 60.0).clamp(0.0, 1.0);
            let fuel = if is_wet_channel {
                0.0
            } else {
                (spec.initial_fuel * (1.0 - 0.35 * slope_factor)).clamp(0.0, 1.0)
            };

            seeds[idx] = ChemCellSeed {
                temperature,
                moisture,
                fuel,
                oil: 0.0,
            };
        }
    }

    // Seed local oil puddles around explosive oil barrels & warmth around campfires
    for prop in props {
        let fx = ((prop.pos[0] - grid.origin_x()) / grid.cell_size)
            .clamp(0.0, (grid.grid_x.saturating_sub(1)) as f32);
        let fz = ((prop.pos[2] - grid.origin_z()) / grid.cell_size)
            .clamp(0.0, (grid.grid_z.saturating_sub(1)) as f32);
        let cx = fx.round() as u32;
        let cz = fz.round() as u32;
        let cidx = grid.idx(cx, cz);

        match prop.kind {
            PcgLandmarkKind::ExplosiveOilBarrel => {
                seeds[cidx].oil = seeds[cidx].oil.max(0.85);
                for (dx, dz) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let nz = cz as i32 + dz;
                    if nx >= 0 && nz >= 0 && (nx as u32) < grid.grid_x && (nz as u32) < grid.grid_z {
                        let ni = grid.idx(nx as u32, nz as u32);
                        seeds[ni].oil = seeds[ni].oil.max(0.40);
                    }
                }
            }
            PcgLandmarkKind::CampfireBrazier => {
                seeds[cidx].temperature = seeds[cidx].temperature.max(45.0);
                seeds[cidx].fuel = seeds[cidx].fuel.max(0.50);
            }
            _ => {}
        }
    }

    seeds
}
