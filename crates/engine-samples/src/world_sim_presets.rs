use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_chemistry::{EnvironmentFieldComp, EnvironmentFieldConfig};
use engine_core::camera::ProjectionMode;
use engine_core::render_settings::FootprintShape;
use engine_destruct::{
    AnchorPolicy, DestructibleVoxelComp, VoxelMaterialKind, VoxelRecipe, VoxelVolume,
};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, PointLightComp, SkyLightComp, Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_pcg::{
    ClimateConfig, GrammarRule, PcgLandmarkKind, PcgNode, PcgWorldComp, PcgWorldRecipe,
    WhittakerBiomeKind, ZoneCoord, compile_world_recipe,
};
use engine_scene::scene_doc::spawn_compiled_world_plan;
use engine_splat::components::{PixelMaterialComp, ProceduralSdfComp};
use engine_splat::sdf::{CsgOp, SdfShape};

/// Dedicated World-Sim Chemistry & Destructibles Test Lab (`chemistry_destruct_lab`):
/// - Compact studio arena floor with crisp lighting and a diagonally framed primary camera.
/// - `32×32` `EnvironmentFieldComp` pre-seeded with distinct elemental zones:
///   - Dry grass/biomass fuel band (west flank)
///   - Flammable oil slick linking a paired `OilBarrel` chain-detonation cluster
///   - Sub-zero frost zone beneath a meltable `Ice` voxel block
///   - Standing water puddle enveloping a `Metal` conductor pillar for wet chain lightning
/// - Destructible voxel structures exercising all key `VoxelRecipe`s, `VoxelMaterialKind`s,
///   and `AnchorPolicy` modes:
///   - `OilBarrelA` & `OilBarrelB` (`VoxelRecipe::OilBarrel`, `Explosive` + `Wood` + `Metal`)
///   - `IceBlock` (`VoxelRecipe::FromSdf`, `VoxelMaterialKind::Ice`, next to fire zone)
///   - `MetalConductorPillar` (`VoxelRecipe::Custom`, `VoxelMaterialKind::Metal`, hardness 4.5)
///   - `GlassScreen` (`VoxelRecipe::Custom`, `VoxelMaterialKind::Glass`, hardness 0.45)
///   - `StoneArchWall` (`VoxelRecipe::StoneWall`, `VoxelMaterialKind::Stone`, hardness 2.4)
///   - `CrateStack` (`VoxelRecipe::CrateStack`, `VoxelMaterialKind::Wood`)
///   - `CantileverBridge` (`VoxelRecipe::WoodenBridge` with `AnchorPolicy::ExplicitCoords`)
///   - `DestructibleStatue` (`VoxelRecipe::FromSdf`, `VoxelMaterialKind::Brick`)
pub fn preset_chemistry_destruct_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — Chemistry & Destructibles Lab".to_string(),
        default_res: 0.10,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.09, 0.13, 0.21],
    });

    // 1. Compact Studio Test Arena Floor (top surface flush at y = 0.0)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabArenaFloor".into(),
            tags: vec!["static".into(), "floor".into(), "arena".into()],
            transform: Transform {
                pos: [0.0, -0.18, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [4.8, 0.18, 4.2],
                    radius: 0.05,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.14),
                splat_scale: 0.94,
                anisotropy: 0.22,
                jitter: 0.12,
            }),
            material: Some(PixelMaterialComp {
                color: [76, 86, 108],
                color_alt: Some([62, 70, 90]),
                color_noise: 0.07,
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.99,
                outline_group_id: 1,
                roughness: 0.78,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 2. Pre-seeded 32×32 Persistent Environment Chemistry Field (`[-4.65, +4.65]` XZ)
    let mut ef = EnvironmentFieldComp::new(EnvironmentFieldConfig {
        grid_x: 32,
        grid_z: 32,
        cell_size: 0.30,
        auto_center: true,
        base_wind_xz: [1.6, 0.0],
        fire_spread_rate: 1.55,
        wind_advection: 0.90,
        ecology_regrowth_rate: 0.05,
        ..Default::default()
    });
    ef.seed_from_scene_terrain = true;
    {
        let grid = ef.ensure_grid();
        let gx = grid.grid_x();
        let gz = grid.grid_z();
        for iz in 0..gz {
            for ix in 0..gx {
                let [wx, wz] = grid.cell_to_world(ix, iz);
                let Some(cell) = grid.cell_mut(ix, iz) else {
                    continue;
                };

                // Zone A: Dry combustible grass/fuel meadow band on the west side
                if (-4.0..=-0.6).contains(&wx) && (-1.6..=1.6).contains(&wz) {
                    cell.fuel = 0.90;
                    cell.moisture = 0.04;
                }

                // Zone B: Flammable oil slick lane connecting west ignition point to OilBarrelA & OilBarrelB
                if (-3.0..=0.2).contains(&wx) && (-1.35..=-0.25).contains(&wz) {
                    cell.oil = 0.85;
                    cell.fuel = cell.fuel.max(0.45);
                    cell.moisture = 0.0;
                }

                // Zone C: Cold frost patch beneath IceBlock (-1.0, 0.9)
                let dx_ice = wx - (-1.0);
                let dz_ice = wz - 0.9;
                if dx_ice * dx_ice + dz_ice * dz_ice <= 0.95 * 0.95 {
                    cell.temperature = -8.0;
                    cell.frost = 0.70;
                    cell.moisture = 0.25;
                    cell.fuel = 0.0;
                    cell.oil = 0.0;
                }

                // Zone D: Standing water puddle on the east flank for chain lightning across MetalConductorPillar
                if (0.8..=3.6).contains(&wx) && (0.6..=2.4).contains(&wz) {
                    cell.moisture = 0.92;
                    cell.fuel = 0.0;
                    cell.oil = 0.0;
                    cell.frost = 0.0;
                    cell.temperature = 14.0;
                }
            }
        }
    }
    ef.commit_overrides_from_grid();
    ef.reset_runtime_state();

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabChemistryField".into(),
            tags: vec!["chemistry".into(), "environment".into(), "lab".into()],
            environment_field: Some(ef),
            ..Default::default()
        },
    );

    // 3. Explosive OilBarrel Pair (1.05m spacing -> guaranteed chain detonation within 2.2m blast radius)
    let mut barrel_a = DestructibleVoxelComp::new(
        VoxelRecipe::OilBarrel {
            radius_vox: 2,
            height: 6,
        },
        0.16,
    );
    barrel_a.outline_group_id = 101;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "OilBarrelA".into(),
            tags: vec!["destructible".into(), "explosive".into(), "oil".into()],
            transform: Transform {
                pos: [-1.6, 0.0, -0.8],
                ..Default::default()
            },
            destructible_voxel: Some(barrel_a),
            ..Default::default()
        },
    );

    let mut barrel_b = DestructibleVoxelComp::new(
        VoxelRecipe::OilBarrel {
            radius_vox: 2,
            height: 6,
        },
        0.16,
    );
    barrel_b.outline_group_id = 102;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "OilBarrelB".into(),
            tags: vec!["destructible".into(), "explosive".into(), "oil".into()],
            transform: Transform {
                pos: [-0.55, 0.0, -0.8],
                ..Default::default()
            },
            destructible_voxel: Some(barrel_b),
            ..Default::default()
        },
    );

    // 4. Meltable Ice Voxel Block (FromSdf with VoxelMaterialKind::Ice, adjacent to fire/oil lane)
    let mut ice_block = DestructibleVoxelComp::new(
        VoxelRecipe::FromSdf {
            shape: SdfShape::RoundBox {
                half_extents: [0.46, 0.50, 0.46],
                radius: 0.06,
            },
            dims: [8, 8, 8],
            material: VoxelMaterialKind::Ice,
        },
        0.14,
    );
    ice_block.outline_group_id = 103;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "IceBlock".into(),
            tags: vec!["destructible".into(), "ice".into(), "chemistry".into()],
            transform: Transform {
                pos: [-1.0, 0.0, 0.9],
                ..Default::default()
            },
            destructible_voxel: Some(ice_block),
            ..Default::default()
        },
    );

    // 5. Metal Conductor Pillar (Custom recipe, hardness 4.5, conductivity 0.98, seated in water puddle)
    let metal_dims = [4, 10, 4];
    let mut metal_vol = VoxelVolume::new_empty(metal_dims, 0.16, AnchorPolicy::BottomLayer);
    for z in 0..metal_dims[2] {
        for y in 0..metal_dims[1] {
            for x in 0..metal_dims[0] {
                metal_vol.set(x, y, z, VoxelMaterialKind::Metal);
            }
        }
    }
    let mut metal_pillar = DestructibleVoxelComp::new(
        VoxelRecipe::Custom {
            dims: metal_dims,
            cells: metal_vol.to_dense_cells(),
        },
        0.16,
    );
    metal_pillar.outline_group_id = 104;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MetalConductorPillar".into(),
            tags: vec!["destructible".into(), "metal".into(), "conductor".into()],
            transform: Transform {
                pos: [2.2, 0.0, 1.5],
                ..Default::default()
            },
            destructible_voxel: Some(metal_pillar),
            ..Default::default()
        },
    );

    // 6. Brittle Glass Screen (Custom recipe, hardness 0.45, positioned next to Metal & Stone for blast comparison)
    let glass_dims = [8, 8, 2];
    let mut glass_vol = VoxelVolume::new_empty(glass_dims, 0.16, AnchorPolicy::BottomLayer);
    for z in 0..glass_dims[2] {
        for y in 0..glass_dims[1] {
            for x in 0..glass_dims[0] {
                glass_vol.set(x, y, z, VoxelMaterialKind::Glass);
            }
        }
    }
    let mut glass_screen = DestructibleVoxelComp::new(
        VoxelRecipe::Custom {
            dims: glass_dims,
            cells: glass_vol.to_dense_cells(),
        },
        0.16,
    );
    glass_screen.outline_group_id = 105;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "GlassScreen".into(),
            tags: vec!["destructible".into(), "glass".into()],
            transform: Transform {
                pos: [2.2, 0.0, -0.4],
                ..Default::default()
            },
            destructible_voxel: Some(glass_screen),
            ..Default::default()
        },
    );

    // 7. Stone Arch Wall (StoneWall recipe, hardness 2.4, arched doorway opening)
    let mut stone_wall = DestructibleVoxelComp::new(
        VoxelRecipe::StoneWall {
            width: 10,
            height: 8,
            depth: 3,
            arch_opening: true,
        },
        0.16,
    );
    stone_wall.outline_group_id = 106;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StoneArchWall".into(),
            tags: vec!["destructible".into(), "stone".into(), "wall".into()],
            transform: Transform {
                pos: [2.4, 0.0, -2.3],
                ..Default::default()
            },
            destructible_voxel: Some(stone_wall),
            ..Default::default()
        },
    );

    // 8. Wooden Crate Stack (CrateStack recipe, flammable Wood)
    let mut crate_stack = DestructibleVoxelComp::new(
        VoxelRecipe::CrateStack {
            width: 6,
            height: 6,
            depth: 4,
        },
        0.16,
    );
    crate_stack.outline_group_id = 107;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CrateStack".into(),
            tags: vec!["destructible".into(), "crates".into(), "wood".into()],
            transform: Transform {
                pos: [-3.0, 0.0, 1.8],
                rot_deg: [0.0, 14.0, 0.0],
                scale: [1.0; 3],
            },
            destructible_voxel: Some(crate_stack),
            ..Default::default()
        },
    );

    // 9. Cantilever Wooden Bridge with AnchorPolicy::ExplicitCoords (anchored strictly on left abutment base)
    let mut explicit_anchors = Vec::new();
    for z in 0..4u32 {
        for x in 0..2u32 {
            explicit_anchors.push([x, 0, z]);
        }
    }
    let mut cantilever_bridge = DestructibleVoxelComp::new(
        VoxelRecipe::WoodenBridge {
            length: 14,
            width: 4,
            thickness: 2,
            pillar_height: 3,
        },
        0.16,
    )
    .with_anchor_policy(AnchorPolicy::ExplicitCoords {
        coords: explicit_anchors,
    });
    cantilever_bridge.outline_group_id = 108;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CantileverBridge".into(),
            tags: vec![
                "destructible".into(),
                "bridge".into(),
                "wood".into(),
                "explicit_anchor".into(),
            ],
            transform: Transform {
                pos: [-0.4, 0.0, -2.6],
                ..Default::default()
            },
            destructible_voxel: Some(cantilever_bridge),
            ..Default::default()
        },
    );

    // 10. Destructible Brick Statue (FromSdf HexPrism with VoxelMaterialKind::Brick)
    let mut statue = DestructibleVoxelComp::new(
        VoxelRecipe::FromSdf {
            shape: SdfShape::HexPrism {
                radius: 0.42,
                half_height: 0.72,
            },
            dims: [10, 10, 10],
            material: VoxelMaterialKind::Brick,
        },
        0.14,
    );
    statue.outline_group_id = 109;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DestructibleStatue".into(),
            tags: vec!["destructible".into(), "statue".into(), "brick".into()],
            transform: Transform {
                pos: [-3.1, 0.0, -2.4],
                ..Default::default()
            },
            destructible_voxel: Some(statue),
            ..Default::default()
        },
    );

    // 11. Crisp Studio Lighting & Diagonally Framed Primary Camera
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabSun".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [5.5, 9.0, 5.0],
                rot_deg: [-44.0, 36.0, 0.0],
                scale: [1.0; 3],
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.96, 0.89],
                intensity: 1.05,
                ambient: 0.34,
                enabled: true,
                cast_shadows: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabWarmAccent".into(),
            tags: vec!["light".into(), "point".into()],
            transform: Transform {
                pos: [-1.4, 2.2, -0.6],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [1.0, 0.78, 0.48],
                intensity: 3.0,
                radius: 7.0,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabSky".into(),
            tags: vec!["light".into(), "sky".into()],
            sky_light: Some(SkyLightComp {
                zenith_color: [0.16, 0.24, 0.42],
                horizon_color: [0.30, 0.38, 0.52],
                ground_color: [0.09, 0.11, 0.16],
                intensity: 0.85,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: [9.0, 8.2, 9.6],
                rot_deg: [-34.0, 43.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Orthographic,
                fov_y_deg: 40.0,
                ortho_half_height: 5.2,
                near: 0.1,
                far: 120.0,
                focus_distance: 15.0,
                is_primary: true,
                ..Default::default()

            }),
            ..Default::default()
        },
    );

    world.rebuild_children_and_transforms();
    world
}

/// Compact, fast-compiling (<200ms) PCG Biomes & Multi-Zone Lab (`pcg_biomes_lab`):
/// - `40×40` deterministic `PcgWorldComp` recipe exercising all 6 `PcgNode` pipeline stages:
///   `BaseRelief`, `Erosion`, `WatershedRiver`, `RoadSpline`, `ClimateAndBiomes`, and `LandmarkGrammar`.
/// - Spawns the compiled Whittaker multi-biome terrain, biome-seeded `EnvironmentFieldComp`,
///   and procedural landmarks alongside crisp studio sun/sky lighting and a framed primary camera.
pub fn preset_pcg_biomes_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();

    let recipe = PcgWorldRecipe {
        name: "PcgBiomesLab".into(),
        seed: 4096,
        zone: ZoneCoord { qx: 0, qz: 0 },
        grid_x: 40,
        grid_z: 40,
        cell_size: 0.24,
        chunk_size: 16,
        nodes: vec![
            PcgNode::BaseRelief {
                amplitude: 2.8,
                frequency: 0.18,
                octaves: 4,
                ridge_weight: 0.48,
                terrace_steps: Some(8),
                island_falloff: 0.06,
            },
            PcgNode::Erosion {
                iterations: 3,
                thermal_talus: 0.18,
                hydraulic_strength: 0.22,
            },
            PcgNode::WatershedRiver {
                source_count: 1,
                min_length: 6,
                width: 0.50,
                falloff: 0.65,
                depth: 0.82,
                flow_speed: 2.1,
            },
            PcgNode::RoadSpline {
                name: "BiomesSurveyRoad".into(),
                waypoints_xz: vec![[-3.8, -1.4], [-1.0, -0.2], [1.2, 0.6], [3.8, 1.5]],
                width: 0.40,
                depth: 0.12,
            },
            PcgNode::ClimateAndBiomes {
                climate: ClimateConfig::default(),
                water_level: Some(-0.72),
            },
            PcgNode::LandmarkGrammar {
                rules: vec![
                    GrammarRule {
                        name: "SurveyTimberBridge".into(),
                        kind: PcgLandmarkKind::DestructibleWoodenBridge,
                        count: 1,
                        min_spacing: 2.0,
                        allowed_biomes: Vec::new(),
                        max_slope_deg: 50.0,
                        near_river: true,
                        min_water_clearance: -1.5,
                        scale_range: [0.95, 1.0],
                    },
                    GrammarRule {
                        name: "BiomesWatchtower".into(),
                        kind: PcgLandmarkKind::DestructibleWatchtower,
                        count: 1,
                        min_spacing: 2.4,
                        allowed_biomes: vec![
                            WhittakerBiomeKind::TemperateMeadow,
                            WhittakerBiomeKind::BorealTaiga,
                            WhittakerBiomeKind::AridSteppe,
                            WhittakerBiomeKind::LushForest,
                        ],
                        max_slope_deg: 28.0,
                        near_river: false,
                        min_water_clearance: 0.18,
                        scale_range: [0.9, 1.05],
                    },
                    GrammarRule {
                        name: "SurveyOilBarrel".into(),
                        kind: PcgLandmarkKind::ExplosiveOilBarrel,
                        count: 2,
                        min_spacing: 1.4,
                        allowed_biomes: Vec::new(),
                        max_slope_deg: 30.0,
                        near_river: false,
                        min_water_clearance: 0.10,
                        scale_range: [0.95, 1.05],
                    },
                    GrammarRule {
                        name: "BiomesBoulder".into(),
                        kind: PcgLandmarkKind::BoulderCluster,
                        count: 3,
                        min_spacing: 1.4,
                        allowed_biomes: Vec::new(),
                        max_slope_deg: 42.0,
                        near_river: false,
                        min_water_clearance: 0.08,
                        scale_range: [0.85, 1.2],
                    },
                ],
            },
        ],
    }
    .sanitized();

    let plan = compile_world_recipe(&recipe);

    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — PCG Biomes Lab".to_string(),
        default_res: 0.12,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.15, 0.24, 0.40],
    });

    // 1. PcgWorldComp Controller
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "PcgController".into(),
            tags: vec!["pcg".into(), "biomes_lab".into()],
            pcg_world: Some(PcgWorldComp {
                recipe,
                auto_compile_on_load: false,
                last_compiled_hash: plan.recipe_hash,
            }),
            ..Default::default()
        },
    );

    // 2. Spawn compiled Whittaker terrain, biome-seeded EnvironmentFieldComp, and procedural landmarks
    let _receipt = spawn_compiled_world_plan(&mut world, &plan, true);

    // 3. Crisp Sun + Sky Lighting & Framed Primary Camera
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "BiomesSun".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [6.0, 9.5, 4.5],
                rot_deg: [-44.0, 36.0, 0.0],
                scale: [1.0; 3],
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.96, 0.88],
                intensity: 1.05,
                ambient: 0.36,
                enabled: true,
                cast_shadows: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "BiomesSky".into(),
            tags: vec!["light".into(), "sky".into()],
            sky_light: Some(SkyLightComp {
                zenith_color: [0.16, 0.26, 0.46],
                horizon_color: [0.34, 0.44, 0.58],
                ground_color: [0.10, 0.12, 0.16],
                intensity: 0.85,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: [9.2, 8.6, 9.8],
                rot_deg: [-35.0, 43.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Orthographic,
                fov_y_deg: 40.0,
                ortho_half_height: 5.4,
                near: 0.1,
                far: 140.0,
                focus_distance: 15.2,
                is_primary: true,
                ..Default::default()

            }),
            ..Default::default()
        },
    );

    world.rebuild_children_and_transforms();
    world
}
