pub mod climate;
pub mod compiler;
pub mod graph;
pub mod whittaker;

pub use climate::{
    ClimateConfig, ClimateField, TEMP_MAX_C, TEMP_MIN_C, generate_climate_field, temp01_to_celsius,
};
pub use compiler::{
    ChemCellSeed, CompiledPropSpec, CompiledWorldPlan, PcgInspectSnapshot, compile_world_recipe,
    hash_world_recipe, inspect_compiled_plan,
};
pub use graph::{
    GrammarRule, PcgLandmarkKind, PcgNode, PcgWorldComp, PcgWorldRecipe, ZoneCoord,
};
pub use whittaker::{
    WhittakerBiomeKind, WhittakerBiomeSpec, apply_whittaker_biomes, classify_whittaker_biome,
    default_whittaker_palette, whittaker_scatter_rules,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_terrain::grid::{HeightfieldGrid, MAX_GRID_DIM, MIN_CELL_SIZE, MIN_GRID_DIM};
    use engine_terrain::spline::{TerrainSplineKind, sample_catmull_rom};
    use glam::{Quat, Vec2, Vec3};

    #[test]
    fn determinism_and_ron_json_roundtrip_bit_identical() {
        let recipe = PcgWorldRecipe::living_valley_default();

        // 1. Two independent compilations produce bit-identical results
        let plan_a = compile_world_recipe(&recipe);
        let plan_b = compile_world_recipe(&recipe);

        assert_eq!(plan_a.recipe_hash, plan_b.recipe_hash);
        assert_ne!(plan_a.recipe_hash, 0);
        assert_eq!(plan_a.props, plan_b.props);
        assert_eq!(plan_a.biome_histogram, plan_b.biome_histogram);
        assert_eq!(plan_a.climate, plan_b.climate);
        assert_eq!(plan_a.chem_seeds, plan_b.chem_seeds);

        let grid_a = plan_a.terrain.materialize_grid();
        let grid_b = plan_b.terrain.materialize_grid();
        assert_eq!(grid_a.heights, grid_b.heights);
        assert_eq!(grid_a.biomes, grid_b.biomes);
        assert_eq!(grid_a.flow, grid_b.flow);

        // 2. Different zone coordinate produces distinct deterministic hash & seamless different relief
        let mut recipe_east = recipe.clone();
        recipe_east.zone = ZoneCoord { qx: 1, qz: 0 };
        let plan_east = compile_world_recipe(&recipe_east);
        assert_ne!(plan_east.recipe_hash, plan_a.recipe_hash);
        assert_ne!(
            plan_east.terrain.materialize_grid().heights,
            grid_a.heights
        );

        // 3. JSON roundtrip of PcgWorldRecipe and CompiledWorldPlan
        let recipe_json =
            serde_json::to_string_pretty(&recipe).expect("serialize PcgWorldRecipe JSON");
        let recipe_from_json: PcgWorldRecipe =
            serde_json::from_str(&recipe_json).expect("deserialize PcgWorldRecipe JSON");
        assert_eq!(recipe, recipe_from_json);
        assert_eq!(
            hash_world_recipe(&recipe_from_json),
            plan_a.recipe_hash
        );

        let plan_json =
            serde_json::to_string(&plan_a).expect("serialize CompiledWorldPlan JSON");
        let plan_from_json: CompiledWorldPlan =
            serde_json::from_str(&plan_json).expect("deserialize CompiledWorldPlan JSON");
        assert_eq!(plan_from_json.recipe_hash, plan_a.recipe_hash);
        assert_eq!(plan_from_json.props, plan_a.props);
        assert_eq!(plan_from_json.chem_seeds, plan_a.chem_seeds);
        let grid_json = plan_from_json.terrain.materialize_grid();
        assert_eq!(grid_json.heights, grid_a.heights);
        assert_eq!(grid_json.biomes, grid_a.biomes);
        assert_eq!(grid_json.flow, grid_a.flow);

        // 4. RON roundtrip of PcgWorldComp and CompiledWorldPlan
        let mut comp = PcgWorldComp {
            recipe: recipe.clone(),
            auto_compile_on_load: true,
            last_compiled_hash: plan_a.recipe_hash,
        };
        let comp_ron = ron::ser::to_string_pretty(&comp, ron::ser::PrettyConfig::default())
            .expect("serialize PcgWorldComp RON");
        let comp_restored: PcgWorldComp =
            ron::from_str(&comp_ron).expect("deserialize PcgWorldComp RON");
        assert_eq!(comp_restored.last_compiled_hash, 0, "transient hash must skip serde");
        assert_eq!(comp_restored.recipe, recipe);
        comp.reset_runtime_state();
        assert_eq!(comp.last_compiled_hash, 0);

        let plan_ron = ron::ser::to_string_pretty(&plan_a, ron::ser::PrettyConfig::default())
            .expect("serialize CompiledWorldPlan RON");
        let plan_from_ron: CompiledWorldPlan =
            ron::from_str(&plan_ron).expect("deserialize CompiledWorldPlan RON");
        assert_eq!(plan_from_ron.recipe_hash, plan_a.recipe_hash);
        assert_eq!(plan_from_ron.props, plan_a.props);
        let grid_ron = plan_from_ron.terrain.materialize_grid();
        assert_eq!(grid_ron.heights, grid_a.heights);
        assert_eq!(grid_ron.biomes, grid_a.biomes);
        assert_eq!(grid_ron.flow, grid_a.flow);

        // 5. Inspect snapshot coherence
        let snap = inspect_compiled_plan(&plan_a);
        assert_eq!(snap.recipe_name, "LivingValley");
        assert_eq!(snap.seed, recipe.seed);
        assert_eq!(snap.zone, [0, 0]);
        assert_eq!(snap.node_count, recipe.nodes.len());
        assert_eq!(snap.grid_dims, [64, 64]);
        assert_eq!(snap.prop_count, plan_a.props.len());
        assert_eq!(snap.recipe_hash, plan_a.recipe_hash);
        let total_cells: u32 = snap.biome_histogram.values().sum();
        assert_eq!(total_cells, 64 * 64);
    }

    #[test]
    fn rain_shadow_asymmetry_and_altitude_lapse_rate_on_synthetic_ridge() {
        // Construct a clean synthetic N-S mountain ridge centered at ix = 24
        let gx = 48u32;
        let gz = 24u32;
        let mut grid = HeightfieldGrid::new(gx, gz, 0.25, 16);
        grid.water_level = Some(-0.5);

        for iz in 0..gz {
            for ix in 0..gx {
                let dx = (ix as f32 - 24.0) / 5.0;
                // Tall Gaussian ridge peaking at height 3.2 along ix = 24
                let h = 3.2 * (-dx * dx).exp();
                let idx = grid.idx(ix, iz);
                grid.heights[idx] = h;
            }
        }

        // Strong westerly wind (+X) pushing moist air from ix = 0 across the ridge toward ix = 47
        let cfg = ClimateConfig {
            prevailing_wind_xz: [1.0, 0.0],
            base_temperature: 0.72,
            altitude_lapse_rate: 0.22,
            latitude_gradient: 0.0,
            moisture_bias: 0.62,
            rain_shadow_strength: 0.85,
            water_moisture_radius: 0.0,
            seed: 42,
        };
        let climate = generate_climate_field(&grid, &cfg);

        let mid_z = gz / 2;
        // 1. Altitude temperature lapse rate: ridge crest (ix=24) must be dramatically colder than lowland (ix=4)
        let lowland_temp_c = climate.temp_celsius(4, mid_z);
        let peak_temp_c = climate.temp_celsius(24, mid_z);
        assert!(
            lowland_temp_c - peak_temp_c > 20.0,
            "Expected strong altitude cooling: lowland={lowland_temp_c:.2}C, peak={peak_temp_c:.2}C"
        );
        assert!(
            peak_temp_c < 0.0,
            "High ridge peak should drop below freezing, got {peak_temp_c:.2}C"
        );

        // 2. Rain-shadow moisture asymmetry: windward slope (ix=18..22) must be significantly wetter than leeward shadow (ix=28..36)
        let mut windward_sum = 0.0f32;
        for ix in 18..=22 {
            windward_sum += climate.moisture[climate.idx(ix, mid_z)];
        }
        let windward_avg = windward_sum / 5.0;

        let mut leeward_sum = 0.0f32;
        for ix in 28..=36 {
            leeward_sum += climate.moisture[climate.idx(ix, mid_z)];
        }
        let leeward_avg = leeward_sum / 9.0;

        assert!(
            windward_avg > leeward_avg + 0.20,
            "Expected strong windward/leeward rain shadow: windward={windward_avg:.3}, leeward={leeward_avg:.3}"
        );

        // 3. Reversing prevailing wind (-X) flips the rain shadow to the west side!
        let mut rev_cfg = cfg.clone();
        rev_cfg.prevailing_wind_xz = [-1.0, 0.0];
        let rev_climate = generate_climate_field(&grid, &rev_cfg);
        let east_windward = rev_climate.moisture[rev_climate.idx(27, mid_z)];
        let west_leeward = rev_climate.moisture[rev_climate.idx(16, mid_z)];
        assert!(
            east_windward > west_leeward + 0.15,
            "Reversed wind must cast rain shadow to west: east={east_windward:.3}, west={west_leeward:.3}"
        );
    }

    #[test]
    fn whittaker_ten_biome_coverage_and_chemistry_seeding_accuracy() {
        let palette = default_whittaker_palette();
        assert_eq!(palette.len(), 10);
        for (i, spec) in palette.iter().enumerate() {
            assert_eq!(spec.kind.index() as usize, i);
            assert!(spec.initial_fuel.is_finite() && (0.0..=1.0).contains(&spec.initial_fuel));
            assert!(
                spec.initial_moisture.is_finite() && (0.0..=1.0).contains(&spec.initial_moisture)
            );
            assert!(spec.flammability.is_finite() && (0.0..=1.0).contains(&spec.flammability));
        }

        // Verify every single one of the 10 Whittaker biomes is classified accurately
        let cases: [(WhittakerBiomeKind, f32, f32, f32, f32, Option<f32>, bool); 10] = [
            (WhittakerBiomeKind::AlpineSnow, 0.12, 0.55, 2.2, 12.0, Some(-0.2), false),
            (WhittakerBiomeKind::BorealTaiga, 0.32, 0.55, 1.2, 14.0, Some(-0.2), false),
            (WhittakerBiomeKind::TemperateMeadow, 0.56, 0.38, 0.6, 10.0, Some(-0.2), false),
            (WhittakerBiomeKind::LushForest, 0.58, 0.65, 0.7, 12.0, Some(-0.2), false),
            (WhittakerBiomeKind::WetlandMarsh, 0.55, 0.86, 0.3, 4.0, Some(-0.2), false),
            (WhittakerBiomeKind::AridSteppe, 0.62, 0.18, 0.6, 12.0, Some(-0.2), false),
            (WhittakerBiomeKind::DesertDunes, 0.86, 0.10, 0.5, 8.0, Some(-0.2), false),
            (WhittakerBiomeKind::RockyCliff, 0.52, 0.45, 1.4, 52.0, Some(-0.2), false),
            (WhittakerBiomeKind::RiverCanyon, 0.55, 0.90, -0.4, 6.0, Some(-0.2), true),
            (WhittakerBiomeKind::ShoreSand, 0.58, 0.50, -0.1, 8.0, Some(-0.2), false),
        ];

        for (expected, t, m, h, slope, wl, flow) in cases {
            let got = classify_whittaker_biome(t, m, h, slope, wl, flow);
            assert_eq!(
                got,
                expected.index(),
                "Expected {:?} ({}), got {:?} ({})",
                expected,
                expected.index(),
                WhittakerBiomeKind::from_index(got),
                got
            );
        }

        // Verify biome-to-chemistry seeding accuracy on a compiled world plan
        let plan = compile_world_recipe(&PcgWorldRecipe::living_valley_default());
        let grid = plan.terrain.materialize_grid();
        assert_eq!(plan.chem_seeds.len(), grid.cell_count());

        let mut saw_river_wet = false;
        let mut saw_dry_fuel = false;
        let mut saw_oil_barrel_slick = false;

        for (i, seed) in plan.chem_seeds.iter().enumerate() {
            assert!(seed.temperature.is_finite());
            assert!(seed.moisture.is_finite() && (0.0..=1.0).contains(&seed.moisture));
            assert!(seed.fuel.is_finite() && (0.0..=1.0).contains(&seed.fuel));
            assert!(seed.oil.is_finite() && (0.0..=1.0).contains(&seed.oil));

            let b = WhittakerBiomeKind::from_index(grid.biomes[i]);
            if b == WhittakerBiomeKind::RiverCanyon {
                assert!(
                    seed.moisture >= 0.95 && seed.fuel <= 1e-4,
                    "RiverCanyon cells must be saturated with zero fuel, got {seed:?}"
                );
                saw_river_wet = true;
            }
            if matches!(
                b,
                WhittakerBiomeKind::TemperateMeadow
                    | WhittakerBiomeKind::LushForest
                    | WhittakerBiomeKind::BorealTaiga
                    | WhittakerBiomeKind::AridSteppe
            ) && seed.fuel > 0.35
            {
                saw_dry_fuel = true;
            }
            if seed.oil > 0.5 {
                saw_oil_barrel_slick = true;
            }
        }

        assert!(saw_river_wet, "LivingValley should contain saturated RiverCanyon cells");
        assert!(saw_dry_fuel, "LivingValley should seed combustible vegetation fuel");
        let has_oil_barrels = plan
            .props
            .iter()
            .any(|p| p.kind == PcgLandmarkKind::ExplosiveOilBarrel);
        if has_oil_barrels {
            assert!(
                saw_oil_barrel_slick,
                "ExplosiveOilBarrel landmarks must seed local oil slicks in chem_seeds"
            );
        }
    }

    #[test]
    fn watershed_river_downhill_bridge_alignment_and_non_overlapping_landmarks() {
        let recipe = PcgWorldRecipe::living_valley_default();
        let plan = compile_world_recipe(&recipe);
        let grid = plan.terrain.materialize_grid();

        // 1. Verify at least one watershed river was traced and flows downhill with active Flow Map
        let rivers: Vec<_> = plan
            .terrain
            .splines
            .iter()
            .filter(|s| s.kind == TerrainSplineKind::River)
            .collect();
        assert!(
            !rivers.is_empty(),
            "LivingValley must trace at least one WatershedRiver spline"
        );

        for river in &rivers {
            assert!(
                river.points_xz.len() >= 3,
                "River {} should have smooth control points",
                river.name
            );
            let p_start = river.points_xz[0];
            let p_end = river.points_xz[river.points_xz.len() - 1];
            let h_start = grid.sample_height(p_start[0], p_start[1]);
            let h_end = grid.sample_height(p_end[0], p_end[1]);
            assert!(
                h_start > h_end,
                "River {} must flow downhill from source ({h_start:.3}) to mouth ({h_end:.3})",
                river.name
            );
            // Midpoint of river spline must carry non-zero Flow Map velocity
            let mid = river.points_xz[river.points_xz.len() / 2];
            let flow = grid.sample_flow(mid[0], mid[1]);
            assert!(
                flow[0].hypot(flow[1]) > 0.2,
                "River {} midpoint must populate Flow Map, got {flow:?}",
                river.name
            );
        }

        // 2. Verify wooden bridge is placed across a river crossing and aligned perpendicular to river tangent
        let bridge = plan
            .props
            .iter()
            .find(|p| p.kind == PcgLandmarkKind::DestructibleWoodenBridge)
            .expect("LivingValley must place a DestructibleWoodenBridge across a traced river");

        let bpos = Vec2::new(bridge.pos[0], bridge.pos[2]);
        let mut best_d2 = f32::INFINITY;
        let mut best_tan = Vec2::X;
        for river in &rivers {
            for (sp, tan) in sample_catmull_rom(&river.points_xz, 12) {
                let d2 = sp.distance_squared(bpos);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_tan = tan.normalize_or_zero();
                }
            }
        }
        assert!(
            best_d2.sqrt() < 0.35,
            "Wooden bridge must sit directly on a traced river crossing (dist={:.3})",
            best_d2.sqrt()
        );
        // Under right-handed Y-up rotation, bridge local +X span vector must be perpendicular to river tangent
        let span_3d = Quat::from_rotation_y(bridge.yaw_deg.to_radians()) * Vec3::X;
        let span_xz = Vec2::new(span_3d.x, span_3d.z).normalize_or_zero();
        let dot_abs = span_xz.dot(best_tan).abs();
        assert!(
            dot_abs < 0.08,
            "Bridge span {span_xz:?} must be perpendicular to river tangent {best_tan:?} (|dot|={dot_abs:.4})"
        );

        // 3. Verify all placed landmarks strictly obey non-overlapping `min_spacing` rules
        let rules: Vec<&GrammarRule> = recipe
            .nodes
            .iter()
            .flat_map(|n| match n {
                PcgNode::LandmarkGrammar { rules } => rules.iter().collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .collect();
        let min_spacing_for = |kind: PcgLandmarkKind| -> f32 {
            rules
                .iter()
                .find(|r| r.kind == kind)
                .map(|r| r.min_spacing)
                .unwrap_or(0.5)
        };

        assert!(
            plan.props.len() >= 5,
            "LivingValley should place multiple landmarks, got {}",
            plan.props.len()
        );
        for i in 0..plan.props.len() {
            for j in (i + 1)..plan.props.len() {
                let a = &plan.props[i];
                let b = &plan.props[j];
                let pa = Vec2::new(a.pos[0], a.pos[2]);
                let pb = Vec2::new(b.pos[0], b.pos[2]);
                let req = min_spacing_for(a.kind).max(min_spacing_for(b.kind));
                let dist = pa.distance(pb);
                assert!(
                    dist >= req - 1e-4,
                    "Props {} and {} violate min_spacing: dist={dist:.3} < req={req:.3}",
                    a.name,
                    b.name
                );
            }
        }
    }

    #[test]
    fn adversarial_nan_inf_zero_and_huge_dims_never_panic() {
        let hostile_recipe = PcgWorldRecipe {
            name: "   ".into(),
            seed: u32::MAX,
            zone: ZoneCoord {
                qx: i32::MIN / 2,
                qz: i32::MAX / 2,
            },
            grid_x: 0,
            grid_z: 99_999,
            cell_size: f32::NAN,
            chunk_size: 0,
            nodes: vec![
                PcgNode::BaseRelief {
                    amplitude: f32::INFINITY,
                    frequency: f32::NEG_INFINITY,
                    octaves: 0,
                    ridge_weight: f32::NAN,
                    terrace_steps: Some(0),
                    island_falloff: -5.0,
                },
                PcgNode::Erosion {
                    iterations: 9999,
                    thermal_talus: f32::NAN,
                    hydraulic_strength: f32::INFINITY,
                },
                PcgNode::WatershedRiver {
                    source_count: 999,
                    min_length: 0,
                    width: -10.0,
                    falloff: f32::NAN,
                    depth: f32::INFINITY,
                    flow_speed: f32::NEG_INFINITY,
                },
                PcgNode::RoadSpline {
                    name: "".into(),
                    waypoints_xz: vec![[f32::NAN, 0.0], [f32::INFINITY, -f32::INFINITY]],
                    width: 0.0,
                    depth: f32::NAN,
                },
                PcgNode::ClimateAndBiomes {
                    climate: ClimateConfig {
                        prevailing_wind_xz: [0.0, 0.0],
                        base_temperature: f32::NAN,
                        altitude_lapse_rate: f32::NEG_INFINITY,
                        latitude_gradient: f32::INFINITY,
                        moisture_bias: -4.0,
                        rain_shadow_strength: f32::NAN,
                        water_moisture_radius: f32::INFINITY,
                        seed: 0,
                    },
                    water_level: Some(f32::NAN),
                },
                PcgNode::LandmarkGrammar {
                    rules: vec![GrammarRule {
                        name: "".into(),
                        kind: PcgLandmarkKind::DestructibleWatchtower,
                        count: 100_000,
                        min_spacing: f32::NAN,
                        allowed_biomes: vec![],
                        max_slope_deg: -10.0,
                        near_river: false,
                        min_water_clearance: f32::NAN,
                        scale_range: [f32::INFINITY, f32::NEG_INFINITY],
                    }],
                },
            ],
        };

        let plan = compile_world_recipe(&hostile_recipe);
        assert!(plan.climate.grid_x >= MIN_GRID_DIM && plan.climate.grid_x <= MAX_GRID_DIM);
        assert!(plan.climate.grid_z >= MIN_GRID_DIM && plan.climate.grid_z <= MAX_GRID_DIM);
        assert!(plan.climate.cell_size.is_finite() && plan.climate.cell_size >= MIN_CELL_SIZE);
        assert!(plan.recipe_hash != 0);

        let grid = plan.terrain.materialize_grid();
        for &h in &grid.heights {
            assert!(h.is_finite(), "Compiled height must be finite, got {h}");
        }
        for &t in &plan.climate.temperature {
            assert!(t.is_finite() && (0.0..=1.0).contains(&t));
        }
        for &m in &plan.climate.moisture {
            assert!(m.is_finite() && (0.0..=1.0).contains(&m));
        }
        for seed in &plan.chem_seeds {
            assert!(seed.temperature.is_finite());
            assert!(seed.moisture.is_finite());
            assert!(seed.fuel.is_finite());
            assert!(seed.oil.is_finite());
        }
        for prop in &plan.props {
            assert!(prop.pos.iter().all(|v| v.is_finite()));
            assert!(prop.yaw_deg.is_finite());
            assert!(prop.scale.is_finite() && prop.scale > 0.0);
        }

        // Direct API NaN/empty guards
        let (st, sm) = plan.climate.sample(f32::NAN, f32::INFINITY);
        assert!(st.is_finite() && sm.is_finite());
        let empty_climate = ClimateField {
            grid_x: 0,
            grid_z: 0,
            cell_size: f32::NAN,
            temperature: Vec::new(),
            moisture: Vec::new(),
        };
        let (et, em) = empty_climate.sample(0.0, 0.0);
        assert!(et.is_finite() && em.is_finite());
        assert!(empty_climate.temp_celsius(99, 99).is_finite());

        let nb = classify_whittaker_biome(
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            Some(f32::NAN),
            false,
        );
        assert!(nb < 10);
    }

    #[test]
    fn schema_generation_chunk_bake_and_none_option_ron_roundtrip() {
        // 1. Verify JsonSchema generation succeeds for all ECS & compiled plan types
        let comp_schema = schemars::schema_for!(PcgWorldComp);
        let plan_schema = schemars::schema_for!(CompiledWorldPlan);
        let snap_schema = schemars::schema_for!(PcgInspectSnapshot);
        assert!(!serde_json::to_string(&comp_schema).unwrap().is_empty());
        assert!(!serde_json::to_string(&plan_schema).unwrap().is_empty());
        assert!(!serde_json::to_string(&snap_schema).unwrap().is_empty());

        // 2. Verify PcgNode variants with Option::None roundtrip cleanly in both RON & JSON
        let dry_recipe = PcgWorldRecipe {
            name: "DryMesa".into(),
            seed: 77,
            zone: ZoneCoord { qx: -1, qz: 2 },
            grid_x: 32,
            grid_z: 32,
            cell_size: 0.25,
            chunk_size: 16,
            nodes: vec![
                PcgNode::BaseRelief {
                    amplitude: 1.5,
                    frequency: 0.2,
                    octaves: 4,
                    ridge_weight: 0.3,
                    terrace_steps: None,
                    island_falloff: 0.0,
                },
                PcgNode::ClimateAndBiomes {
                    climate: ClimateConfig::default(),
                    water_level: None,
                },
            ],
        };
        let ron_s = ron::ser::to_string_pretty(&dry_recipe, ron::ser::PrettyConfig::default())
            .expect("serialize dry_recipe RON");
        let dry_rt: PcgWorldRecipe = ron::from_str(&ron_s).expect("deserialize dry_recipe RON");
        assert_eq!(dry_recipe, dry_rt);

        // 3. Verify compiled TerrainComp bakes clean Pixel-GS chunk splats with 10-biome Whittaker palette
        let plan = compile_world_recipe(&dry_recipe);
        let grid = plan.terrain.materialize_grid();
        assert_eq!(plan.terrain.biomes.len(), 10);
        let bake = plan.terrain.bake_chunk(&grid, 0, 0);
        assert!(!bake.splats.is_empty());
        assert_eq!(bake.splats.len(), bake.trail_reactions.len());
    }
}
