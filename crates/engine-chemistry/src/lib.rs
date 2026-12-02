//! Strictly headless Persistent Environment Field & Elemental Chemistry Engine
//! for CodeClaw, combining Ink Studio `K.ecology` biomass/char/regrowth persistence,
//! *Breath of the Wild* 3-rule Chemistry Engine + thermal updrafts, and *Noita*
//! cellular Fire / Water / Oil / Steam / Frost / Electricity reactions.

pub mod events;
pub mod field;
pub mod reactions;
pub mod texture;

pub use events::{
    ChemStatusHint, ChemistryEvent, ChemistryEventKind, TAG_STATE_BURNING, TAG_STATE_ELECTRIFIED,
    TAG_STATE_FROZEN, TAG_STATE_WET,
};
pub use field::{
    ChemCell, ChemSample, ChemistryInspectSnapshot, ElementKind, EnvironmentFieldComp,
    EnvironmentFieldConfig, EnvironmentFieldGrid, MAX_CELL_SIZE, MAX_FIELD_DIM, MAX_TEMP_C,
    MIN_CELL_SIZE, MIN_FIELD_DIM, MIN_TEMP_C,
};
pub use reactions::{MAX_EVENTS_PER_STEP, StepChemistryOutput, step_environment_field};
pub use texture::{pack_chemistry_rgba32f, render_heatmap_rgba8};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_terrain::{TerrainComp, TerrainGenConfig};
    use glam::Mat4;

    #[test]
    fn downwind_fire_propagates_farther_and_hotter_than_upwind() {
        let mut grid = EnvironmentFieldGrid::new(EnvironmentFieldConfig {
            grid_x: 33,
            grid_z: 17,
            cell_size: 0.25,
            auto_center: true,
            base_wind_xz: [3.2, 0.0], // Strong wind blowing strictly +X
            fire_spread_rate: 1.8,
            wind_advection: 0.95,
            ecology_regrowth_rate: 0.0,
            ..Default::default()
        });

        // Uniform dry grassland fuel across the entire field
        for c in &mut grid.cells {
            c.fuel = 0.90;
            c.moisture = 0.05;
        }

        // Ignite center (0, 0)
        let affected = grid.inject(0.0, 0.0, 0.40, ElementKind::Fire, 1.5);
        assert!(affected > 0);

        let mut total_ignited = 0usize;
        for _ in 0..90 {
            let out = step_environment_field(&mut grid, 1.0 / 20.0);
            total_ignited += out
                .events
                .iter()
                .filter(|e| e.kind == ChemistryEventKind::Ignited)
                .count();
        }
        assert!(total_ignited > 0, "Fire should emit Ignited events while spreading");

        // Compare downwind (+X) vs upwind (-X) at equal distances along Z = 0
        let downwind_near = grid.sample_world(1.25, 0.0);
        let upwind_near = grid.sample_world(-1.25, 0.0);
        let downwind_far = grid.sample_world(2.0, 0.0);
        let upwind_far = grid.sample_world(-2.0, 0.0);

        // Compute farthest burning/charred reach in +X vs -X
        let cz = grid.grid_z() / 2;
        let cx = grid.grid_x() / 2;
        let mut max_downwind_cells = 0i32;
        let mut max_upwind_cells = 0i32;
        for ix in 0..grid.grid_x() {
            let c = grid.cell_at(ix, cz).unwrap();
            if c.burn > 0.08 || c.char_ash > 0.08 || c.temperature > 140.0 {
                let dx = (ix as i32) - (cx as i32);
                if dx > 0 {
                    max_downwind_cells = max_downwind_cells.max(dx);
                } else if dx < 0 {
                    max_upwind_cells = max_upwind_cells.max(-dx);
                }
            }
        }

        assert!(
            max_downwind_cells >= max_upwind_cells + 3,
            "Downwind +X reach ({max_downwind_cells} cells) must significantly exceed upwind -X ({max_upwind_cells} cells); downwind_near={:?}, upwind_near={:?}",
            downwind_near.cell,
            upwind_near.cell
        );
        assert!(
            downwind_near.cell.temperature > upwind_near.cell.temperature + 80.0
                || downwind_far.cell.temperature > upwind_far.cell.temperature + 80.0,
            "Downwind side must be substantially hotter than upwind side (near: {:.1} vs {:.1}, far: {:.1} vs {:.1})",
            downwind_near.cell.temperature,
            upwind_near.cell.temperature,
            downwind_far.cell.temperature,
            upwind_far.cell.temperature
        );
    }

    #[test]
    fn oil_flash_and_water_extinguish_emits_steam_burst() {
        let mut grid = EnvironmentFieldGrid::new(EnvironmentFieldConfig {
            grid_x: 24,
            grid_z: 24,
            cell_size: 0.25,
            auto_center: true,
            base_wind_xz: [0.0, 0.0],
            ..Default::default()
        });

        // Pour oil slick at center and ignite with Fire
        grid.inject(0.0, 0.0, 0.65, ElementKind::Oil, 1.2);
        grid.inject(0.0, 0.0, 0.55, ElementKind::Fire, 1.2);

        let mut saw_oil_flash = false;
        let mut peak_temp = 0.0f32;
        for _ in 0..10 {
            let out = step_environment_field(&mut grid, 1.0 / 30.0);
            peak_temp = peak_temp.max(out.max_temp_c);
            if out
                .events
                .iter()
                .any(|e| e.kind == ChemistryEventKind::OilFlash)
            {
                saw_oil_flash = true;
            }
        }
        assert!(saw_oil_flash, "Igniting oil must emit ChemistryEventKind::OilFlash");
        assert!(
            peak_temp >= 500.0,
            "Oil flash must spike temperature >= 500C, got {peak_temp:.1}C"
        );
        let burning_sample = grid.sample_world(0.0, 0.0);
        assert!(
            burning_sample.cell.burn > 0.4,
            "Oil slick should be actively burning before dousing"
        );
        assert!(
            burning_sample
                .active_status_tags
                .iter()
                .any(|t| t == TAG_STATE_BURNING),
            "Active burning sample must expose State.Burning tag"
        );

        // Douse with Water -> must emit SteamBurst and extinguish the fire cleanly
        grid.inject(0.0, 0.0, 0.90, ElementKind::Water, 1.5);
        let mut saw_steam = false;
        let mut saw_extinguished = false;
        for _ in 0..25 {
            let out = step_environment_field(&mut grid, 1.0 / 30.0);
            if out
                .events
                .iter()
                .any(|e| e.kind == ChemistryEventKind::SteamBurst)
            {
                saw_steam = true;
            }
            if out
                .events
                .iter()
                .any(|e| e.kind == ChemistryEventKind::Extinguished)
            {
                saw_extinguished = true;
            }
        }

        let after = grid.sample_world(0.0, 0.0);
        assert!(saw_steam, "Water hitting fire must emit ChemistryEventKind::SteamBurst");
        assert!(
            saw_extinguished,
            "Water extinguishing fire must emit ChemistryEventKind::Extinguished"
        );
        assert!(
            after.cell.burn < 0.05,
            "Fire must be extinguished after water dousing, got burn={:.3}",
            after.cell.burn
        );
        assert!(
            after.cell.temperature < grid.config.ignition_temp_c,
            "Temperature must drop below ignition threshold, got {:.1}C",
            after.cell.temperature
        );
    }

    #[test]
    fn frost_freezes_wet_cells_and_fire_melts_ice_back_to_moisture() {
        let mut grid = EnvironmentFieldGrid::new(EnvironmentFieldConfig {
            grid_x: 20,
            grid_z: 20,
            cell_size: 0.25,
            auto_center: true,
            base_wind_xz: [0.0, 0.0],
            ..Default::default()
        });

        // Wet puddle at origin
        grid.inject(0.0, 0.0, 0.70, ElementKind::Water, 1.2);
        let wet_sample = grid.sample_world(0.0, 0.0);
        assert!(wet_sample.cell.moisture > 0.7);
        assert!(wet_sample.active_status_tags.iter().any(|t| t == TAG_STATE_WET));

        // Blast with Frost -> moisture converts into ice crust (frost > 0.5) + Frozen event
        grid.inject(0.0, 0.0, 0.70, ElementKind::Frost, 1.3);
        let mut saw_frozen = false;
        for _ in 0..24 {
            let out = step_environment_field(&mut grid, 1.0 / 30.0);
            if out
                .events
                .iter()
                .any(|e| e.kind == ChemistryEventKind::Frozen)
            {
                saw_frozen = true;
            }
        }
        let frozen_sample = grid.sample_world(0.0, 0.0);
        assert!(saw_frozen, "Freezing wet puddle must emit ChemistryEventKind::Frozen");
        assert!(
            frozen_sample.cell.frost > 0.50,
            "Ice crust should exceed 0.50 frost, got {:.3}",
            frozen_sample.cell.frost
        );
        assert!(
            frozen_sample
                .active_status_tags
                .iter()
                .any(|t| t == TAG_STATE_FROZEN),
            "Frozen cell must expose State.Frozen tag"
        );

        // Apply Fire/Heat -> melts frost back into liquid moisture + emits IceMelted
        grid.inject(0.0, 0.0, 0.75, ElementKind::Fire, 1.1);
        let mut saw_melted = false;
        for _ in 0..30 {
            let out = step_environment_field(&mut grid, 1.0 / 30.0);
            if out
                .events
                .iter()
                .any(|e| e.kind == ChemistryEventKind::IceMelted)
            {
                saw_melted = true;
            }
        }
        let melted_sample = grid.sample_world(0.0, 0.0);
        assert!(saw_melted, "Melting frost must emit ChemistryEventKind::IceMelted");
        assert!(
            melted_sample.cell.frost < 0.15,
            "Frost should melt away under fire heat, got {:.3}",
            melted_sample.cell.frost
        );
        assert!(
            melted_sample.cell.moisture > 0.25,
            "Melted frost must restore moisture, got {:.3}",
            melted_sample.cell.moisture
        );
    }

    #[test]
    fn chain_lightning_conducts_across_wet_and_metal_bridge_but_stops_at_dry_gap() {
        let mut grid = EnvironmentFieldGrid::new(EnvironmentFieldConfig {
            grid_x: 32,
            grid_z: 12,
            cell_size: 0.25,
            auto_center: true,
            base_wind_xz: [0.0, 0.0],
            charge_conductivity_threshold: 0.30,
            charge_decay_rate: 1.5,
            ..Default::default()
        });

        let cz = grid.grid_z() / 2;
        // Build a continuous conductive channel from ix = 4..=16 (left half wet, right half metal)
        for ix in 4..=10 {
            let i = grid.idx(ix, cz);
            grid.cells[i].moisture = 0.85;
        }
        for ix in 11..=16 {
            let [wx, wz] = grid.cell_to_world(ix, cz);
            grid.set_conductive_circle(wx, wz, 0.15, true);
        }
        // Leave ix = 17..=19 completely DRY and non-conductive (insulating gap!)
        // Place an isolated wet pool on the far side of the gap: ix = 20..=25
        for ix in 20..=25 {
            let i = grid.idx(ix, cz);
            grid.cells[i].moisture = 0.90;
        }

        // Inject Electricity at the start of the bridge (ix = 4)
        let [start_x, start_z] = grid.cell_to_world(4, cz);
        grid.inject(start_x, start_z, 0.20, ElementKind::Electricity, 1.2);

        let mut saw_arc = false;
        let mut peak_far_bridge = 0.0f32;
        let mut peak_across_gap = 0.0f32;

        for _ in 0..8 {
            let out = step_environment_field(&mut grid, 1.0 / 30.0);
            if out
                .events
                .iter()
                .any(|e| e.kind == ChemistryEventKind::ElectricArc)
            {
                saw_arc = true;
            }
            peak_far_bridge = peak_far_bridge.max(grid.cell_at(16, cz).unwrap().charge);
            peak_across_gap = peak_across_gap.max(grid.cell_at(21, cz).unwrap().charge);
        }

        assert!(saw_arc, "Conducting electricity must emit ChemistryEventKind::ElectricArc");
        assert!(
            peak_far_bridge > 0.20,
            "Charge must conduct all the way across the wet+metal bridge (12 cells), got {peak_far_bridge:.3}"
        );
        assert!(
            peak_across_gap < 1e-5,
            "Dry non-conductive gap must completely insulate the far pool, got {peak_across_gap:.5}"
        );

        // Verify charge decays cleanly to zero after simulation settles
        for _ in 0..120 {
            step_environment_field(&mut grid, 1.0 / 20.0);
        }
        let max_residual = grid
            .cells
            .iter()
            .map(|c| c.charge)
            .fold(0.0f32, f32::max);
        assert!(
            max_residual < 0.01,
            "Electrical charge must decay cleanly without lingering energy, got {max_residual:.4}"
        );
    }

    #[test]
    fn ink_studio_ecology_fuel_depletion_char_persistence_updraft_and_damp_regrowth() {
        let mut grid = EnvironmentFieldGrid::new(EnvironmentFieldConfig {
            grid_x: 16,
            grid_z: 16,
            cell_size: 0.25,
            auto_center: true,
            base_wind_xz: [0.0, 0.0],
            updraft_strength: 7.0,
            ecology_regrowth_rate: 0.12,
            ..Default::default()
        });

        // Seed dry meadow biomass
        for c in &mut grid.cells {
            c.fuel = 0.75;
            c.moisture = 0.05;
        }

        // Ignite center and burn through fuel
        grid.inject(0.0, 0.0, 0.50, ElementKind::Fire, 1.4);
        let mut peak_updraft = 0.0f32;
        for _ in 0..180 {
            let out = step_environment_field(&mut grid, 0.05);
            let s = grid.sample_world(0.0, 0.0);
            peak_updraft = peak_updraft.max(s.updraft_y);
            let _ = out;
        }

        assert!(
            peak_updraft > 3.5,
            "Active fire must generate significant BotW thermal updraft_y, got {peak_updraft:.2}"
        );

        let burned = grid.sample_world(0.0, 0.0);
        assert!(
            burned.cell.fuel < 0.15,
            "Sustained combustion must deplete fuel, got {:.3}",
            burned.cell.fuel
        );
        assert!(
            burned.cell.char_ash > 0.45,
            "Combustion must leave persistent char_ash, got {:.3}",
            burned.cell.char_ash
        );

        // Extinguish / cool and moisten the scorched ground (like rain after wildfire)
        grid.inject(0.0, 0.0, 1.5, ElementKind::Extinguish, 1.5);
        grid.inject(0.0, 0.0, 1.5, ElementKind::Water, 0.7);

        let char_before_regrowth = grid.sample_world(0.0, 0.0).cell.char_ash;
        let fuel_before_regrowth = grid.sample_world(0.0, 0.0).cell.fuel;

        let mut saw_regrown = false;
        for _ in 0..160 {
            let out = step_environment_field(&mut grid, 0.05);
            if out
                .events
                .iter()
                .any(|e| e.kind == ChemistryEventKind::Regrown)
            {
                saw_regrown = true;
            }
        }

        let regrown = grid.sample_world(0.0, 0.0);
        assert!(
            regrown.cell.char_ash < char_before_regrowth - 0.25,
            "Damp quiet ground should gradually fade char_ash ({:.3} -> {:.3})",
            char_before_regrowth,
            regrown.cell.char_ash
        );
        assert!(
            regrown.cell.fuel > fuel_before_regrowth + 0.25,
            "Ink Studio K.ecology regrowth must recover fuel ({:.3} -> {:.3})",
            fuel_before_regrowth,
            regrown.cell.fuel
        );
        assert!(
            saw_regrown,
            "Recovering fuel past regrowth milestone should emit ChemistryEventKind::Regrown"
        );
    }

    #[test]
    fn texture_packing_sparse_ron_roundtrip_terrain_seeding_and_adversarial_nan_stability() {
        // 1. Seed from real TerrainComp & verify biome-aware moisture/fuel/temperature
        let mut terrain = TerrainComp::new(TerrainGenConfig {
            grid_x: 32,
            grid_z: 32,
            cell_size: 0.25,
            amplitude: 1.4,
            island_falloff: 0.0,
            water_level: Some(-0.20),
            ..Default::default()
        });
        // Add one gentle raised plateau & snow peak via sparse deltas to exercise all biome branches
        {
            let tg = terrain.ensure_grid().clone();
            let mid_idx = tg.idx(16, 16) as u32;
            terrain.height_deltas.insert(mid_idx, 2.2);
            terrain.reclassify_biomes();
        }
        let mut comp = EnvironmentFieldComp::new(EnvironmentFieldConfig {
            grid_x: 24,
            grid_z: 24,
            cell_size: 0.25,
            auto_center: true,
            ..Default::default()
        });
        {
            let grid = comp.ensure_grid();
            grid.seed_from_terrain(&terrain, Mat4::IDENTITY);
            // Verify terrain seeding populated wet underwater, dry grassy fuel, and cool snow peak cells
            let has_wet = grid.cells.iter().any(|c| c.moisture >= 0.85);
            let has_fuel = grid.cells.iter().any(|c| c.fuel >= 0.80);
            let has_cool = grid
                .cells
                .iter()
                .any(|c| c.temperature < grid.config.ambient_temp_c - 5.0);
            assert!(has_wet, "Terrain seeding must mark underwater/river cells wet");
            assert!(has_fuel, "Terrain seeding must populate grassy biomass fuel");
            assert!(has_cool, "Terrain seeding must cool snow peaks / high elevations");

            // Inject distinct elemental spots for RGBA32F & heatmap verification
            grid.inject(-1.0, 0.0, 0.5, ElementKind::Fire, 1.2);
            grid.inject(1.0, 0.0, 0.5, ElementKind::Frost, 1.2);
            grid.inject(0.0, 1.0, 0.5, ElementKind::Electricity, 1.0);
            step_environment_field(grid, 0.05);

            // Pack GPU Rgba32Float buffer
            let packed = pack_chemistry_rgba32f(grid);
            assert_eq!(packed.len(), (24 * 24) as usize);
            for px in &packed {
                for &ch in px {
                    assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
                }
            }

            // Render diagnostic RGBA8 heatmap
            let (w, h, rgba) = render_heatmap_rgba8(grid);
            assert_eq!((w, h), (24, 24));
            assert_eq!(rgba.len(), (24 * 24 * 4) as usize);
            assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
        }

        // Verify JsonSchema derivation works cleanly for Agent / CLI schema inspection
        let schema = schemars::schema_for!(EnvironmentFieldComp);
        let schema_json = serde_json::to_string(&schema).expect("serialize JSON schema");
        assert!(schema_json.contains("sparse_overrides"));
        assert!(!schema_json.contains("runtime_grid"));

        // 2. Sparse RON roundtrip persistence (runtime_grid stripped on serde!)
        comp.commit_overrides_from_grid();
        assert!(!comp.sparse_overrides.is_empty());
        let snap_before = comp.inspect_snapshot();
        assert_eq!(snap_before.grid_x, 24);
        assert_eq!(snap_before.sparse_override_count, comp.sparse_overrides.len());

        let ron_str = ron::ser::to_string_pretty(&comp, ron::ser::PrettyConfig::default())
            .expect("serialize EnvironmentFieldComp RON");
        let mut restored: EnvironmentFieldComp =
            ron::from_str(&ron_str).expect("deserialize EnvironmentFieldComp RON");
        assert!(
            restored.runtime_grid.is_none(),
            "runtime_grid must be #[serde(skip)] for clean Edit/Play isolation"
        );
        let restored_grid = restored.ensure_grid();
        for (&idx, &expected) in &comp.sparse_overrides {
            let actual = restored_grid.cells[idx as usize];
            assert!(
                actual.approx_eq(&expected, 1e-3, 1e-4),
                "RON roundtrip mismatch at cell {idx}: {actual:?} vs {expected:?}"
            );
        }

        // Verify reset_runtime_state drops runtime grid cleanly
        restored.reset_runtime_state();
        assert!(restored.runtime_grid.is_none());
        assert!(restored.dirty_texture);

        // 3. Adversarial NaN / Inf / degenerate config & extreme dt stability
        let mut bad_grid = EnvironmentFieldGrid::new(EnvironmentFieldConfig {
            grid_x: 0,
            grid_z: 99999,
            cell_size: f32::NAN,
            auto_center: false,
            origin_xz: [f32::INFINITY, f32::NEG_INFINITY],
            ambient_temp_c: f32::NAN,
            base_wind_xz: [f32::INFINITY, f32::NAN],
            ignition_temp_c: -500.0,
            freeze_temp_c: 500.0,
            fire_spread_rate: f32::INFINITY,
            wind_advection: f32::NAN,
            cooling_rate: -10.0,
            charge_conductivity_threshold: f32::NAN,
            charge_decay_rate: 0.0,
            updraft_strength: f32::INFINITY,
            ecology_regrowth_rate: f32::NAN,
            max_substep_dt: 0.0,
        });
        assert!(bad_grid.grid_x() >= MIN_FIELD_DIM && bad_grid.grid_z() <= MAX_FIELD_DIM);
        assert!(bad_grid.cell_size().is_finite() && bad_grid.cell_size() >= MIN_CELL_SIZE);

        // NaN/Inf/negative injections & conductive masks must safely return 0
        assert_eq!(bad_grid.inject(f32::NAN, 0.0, 1.0, ElementKind::Fire, 1.0), 0);
        assert_eq!(bad_grid.inject(0.0, 0.0, -2.0, ElementKind::Fire, 1.0), 0);
        assert_eq!(bad_grid.inject(0.0, 0.0, 1.0, ElementKind::Water, f32::INFINITY), 0);
        assert_eq!(bad_grid.set_conductive_circle(f32::NAN, 0.0, 1.0, true), 0);
        assert!(bad_grid.world_to_cell(f32::NAN, f32::INFINITY).is_none());

        // Poison a cell manually with NaN/Inf and step with NaN, negative, and extreme dt!
        bad_grid.cells[0] = ChemCell {
            temperature: f32::NAN,
            moisture: f32::INFINITY,
            fuel: f32::NEG_INFINITY,
            burn: f32::NAN,
            char_ash: 50.0,
            charge: -10.0,
            oil: f32::NAN,
            frost: f32::INFINITY,
        };
        let _ = step_environment_field(&mut bad_grid, f32::NAN);
        let _ = step_environment_field(&mut bad_grid, -5.0);
        let out_extreme = step_environment_field(&mut bad_grid, 1_000_000.0);
        assert!(out_extreme.max_temp_c.is_finite());
        assert!(out_extreme.total_updraft.is_finite());
        assert!(out_extreme.events.len() <= MAX_EVENTS_PER_STEP);

        for c in &bad_grid.cells {
            assert!(c.is_finite(), "Every cell must remain strictly finite: {c:?}");
            assert!((MIN_TEMP_C..=MAX_TEMP_C).contains(&c.temperature));
            assert!((0.0..=1.0).contains(&c.moisture));
            assert!((0.0..=1.0).contains(&c.fuel));
            assert!((0.0..=1.0).contains(&c.burn));
            assert!((0.0..=1.0).contains(&c.char_ash));
            assert!((0.0..=1.0).contains(&c.charge));
            assert!((0.0..=1.0).contains(&c.oil));
            assert!((0.0..=1.0).contains(&c.frost));
        }
        let sample_nan = bad_grid.sample_world(f32::NAN, f32::NEG_INFINITY);
        assert!(!sample_nan.in_bounds);
        assert!(sample_nan.cell.is_finite());
    }

    #[test]
    fn water_only_extinguish_reaches_zero_burn_and_enables_ecology_regrowth() {
        let mut grid = EnvironmentFieldGrid::new(EnvironmentFieldConfig {
            grid_x: 16,
            grid_z: 16,
            cell_size: 0.3,
            base_wind_xz: [0.0, 0.0],
            ecology_regrowth_rate: 0.12,
            ..Default::default()
        });
        for c in &mut grid.cells {
            c.fuel = 0.85;
            c.moisture = 0.05;
        }
        // Ignite center and let it char
        grid.inject(0.0, 0.0, 0.45, ElementKind::Fire, 1.0);
        for _ in 0..45 {
            let _ = step_environment_field(&mut grid, 0.05);
        }
        let burning_now = grid.sample_world(0.0, 0.0).cell;
        assert!(burning_now.burn > 0.25 && burning_now.char_ash > 0.10);

        // Extinguish strictly with ElementKind::Water (NO ElementKind::Extinguish!)
        grid.inject(0.0, 0.0, 1.8, ElementKind::Water, 1.0);
        let mut saw_steam = false;
        for _ in 0..30 {
            let out = step_environment_field(&mut grid, 0.05);
            if out.events.iter().any(|e| e.kind == ChemistryEventKind::SteamBurst) {
                saw_steam = true;
            }
        }
        assert!(saw_steam, "Water quenching active fire must emit SteamBurst");
        let after_quench = grid.sample_world(0.0, 0.0).cell;
        assert_eq!(
            after_quench.burn, 0.0,
            "Water-only extinguish must reach exact 0.0 burn (no stuck dead-zone ember): {:?}",
            after_quench
        );

        // Keep damp & step ecology regrowth — char must fade and fuel must regrow!
        grid.inject(0.0, 0.0, 1.2, ElementKind::Water, 0.6);
        let char_before = grid.sample_world(0.0, 0.0).cell.char_ash;
        let fuel_before = grid.sample_world(0.0, 0.0).cell.fuel;
        for _ in 0..80 {
            let _ = step_environment_field(&mut grid, 0.10);
        }
        let regrown = grid.sample_world(0.0, 0.0).cell;
        assert!(
            regrown.char_ash < char_before - 0.05 && regrown.fuel > fuel_before + 0.05,
            "K.ecology regrowth must activate after Water-only extinguish: before=({char_before:.3},{fuel_before:.3}) after=({:.3},{:.3})",
            regrown.char_ash,
            regrown.fuel
        );
    }
}
