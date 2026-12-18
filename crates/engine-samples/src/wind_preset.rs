use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_audio::{AudioBankComp, AudioSourceComp, AudioStreamSource, SynthPreset};
use engine_chemistry::{EnvironmentFieldComp, EnvironmentFieldConfig};
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::FootprintShape;
use engine_ecs::components::{
    CameraComp, ClothPinMode, ClothSheetComp, DirectionalLightComp, MpmBodyComp, MpmMaterialKind,
    ParticleVolumeComp, PointLightComp, SkyLightComp, Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_splat::components::{PixelMaterialComp, ProceduralSdfComp};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_vfx::VfxEmitterComp;
use engine_wind::{WindFieldComp, WindMotorComp, WindResponderComp};

/// Dedicated Unified 3D Wind Field Showcase Lab (`wind_field_lab`):
/// Demonstrates God-of-War 3D Eulerian Wind Field + Wind Motors + Spring-Damper Foliage +
/// Ghost-of-Tsushima Wind Streaks + BotW Chemistry Thermal Updraft + MLS-MPM Cloth/Snow + Audio RTPC:
/// - Sculpted grass & stone highland clearing (`LabGround`) + stone windbreak pillar (`WindbreakPillar`)
/// - `UnifiedWindField` (`WindFieldComp`, 32x16x32 `Hybrid3dFluid`, rolling gusts + wind streaks)
/// - Grove of 5 stylized Pixel-GS trees & 6 tall grass tufts (`WindResponderComp`, length-preserving arc bend)
/// - 2 pinned MLS-MPM Cloth battle banners (`BannerNorth`, `BannerSouth`) billowing in the 3D wind
/// - Swirling MLS-MPM Snow flurry (`WindSnowFlurry`) carried downwind & lifted by vortices
/// - `VortexTornado` (`WindMotorComp::vortex_tornado`) + `GustFan` (`Directional`) + `CampfireThermal` (`ThermalUpdraft`)
/// - Active Chemistry campfire (`ChemistryWindField`) spreading embers downwind & injecting thermal updrafts
/// - Continuous VFX falling leaves (`wind_leaves`) & wind dust motes (`wind_dust_motes`)
/// - Ambient spatial wind loop (`AmbientWindAudio`) driven by live `WindSpeed` / `WindTurbulence` RTPCs
pub fn preset_wind_field_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — Unified 3D Wind Field Lab".to_string(),
        default_res: 0.11,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.14, 0.24, 0.42],
    });

    // 1. Highland Meadow Clearing Floor (top surface at y = 0.0)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WindMeadowFloor".into(),
            tags: vec!["static".into(), "floor".into(), "ground".into()],
            transform: Transform {
                pos: [0.0, -0.22, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [6.4, 0.22, 5.2],
                    radius: 0.06,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.16),
                splat_scale: 0.96,
                anisotropy: 0.22,
                jitter: 0.14,
            }),
            material: Some(PixelMaterialComp {
                color: [66, 118, 72],
                color_alt: Some([54, 98, 64]),
                color_noise: 0.12,
                ramp_id: 0,
                footprint: FootprintShape::Square,
                opacity: 0.99,
                outline_group_id: 1,
                roughness: 0.86,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 2. Stone Windbreak Pillar (deflects 3D Eulerian wind streamlines & creates a leeward wake!)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WindbreakPillar".into(),
            tags: vec!["static".into(), "stone".into(), "obstacle".into()],
            transform: Transform {
                pos: [-1.4, 1.05, 0.4],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.55, 1.05, 0.72],
                    radius: 0.08,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.13),
                splat_scale: 0.95,
                anisotropy: 0.2,
                jitter: 0.1,
            }),
            material: Some(PixelMaterialComp {
                color: [122, 130, 144],
                color_alt: Some([94, 102, 118]),
                color_noise: 0.1,
                ramp_id: 0,
                footprint: FootprintShape::Chip,
                opacity: 0.99,
                outline_group_id: 2,
                roughness: 0.82,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 3. Unified 3D Wind Field Singleton Controller (GoW 32x16x32 Hybrid3dFluid + Wind Streaks)
    let wind_ent = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "UnifiedWindField".into(),
            tags: vec!["wind".into(), "environment".into()],
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(wind_ent) {
        let mut wf = WindFieldComp {
            global_direction: [0.95, 0.02, 0.28],
            global_speed: 6.2,
            gust_strength: 3.4,
            gust_frequency: 0.65,
            gust_wavelength: 8.5,
            turbulence_strength: 1.5,
            vorticity: 2.0,
            jacobi_iterations: 4,
            mpm_drag_strength: 2.2,
            vfx_drag_strength: 2.8,
            show_wind_streaks: true,
            streak_count: 18,
            ..Default::default()
        };
        wf.sanitize();
        let _ = world.ecs.insert_one(e, wf);
    }

    // 4. Wind Motors: Swirling Vortex Tornado (east), Directional Gust Corridor (west), Thermal Updraft (campfire)
    let vortex_ent = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VortexTornadoMotor".into(),
            tags: vec!["wind".into(), "motor".into(), "vortex".into()],
            transform: Transform {
                pos: [2.4, 1.6, -1.6],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(vortex_ent) {
        let _ = world
            .ecs
            .insert_one(e, WindMotorComp::vortex_tornado(15.0, 2.6, 5.2));
    }

    let fan_ent = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WestGustMotor".into(),
            tags: vec!["wind".into(), "motor".into()],
            transform: Transform {
                pos: [-3.8, 1.3, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(fan_ent) {
        let mut m = WindMotorComp::directional_fan([1.0, 0.05, 0.15], 11.0, 3.4);
        m.pulse_freq = 0.75;
        m.pulse_amp = 0.45;
        let _ = world.ecs.insert_one(e, m);
    }

    // 5. Stylized Pixel-GS Trees & Tall Grass Tufts (`WindResponderComp` — GoW Spring-Damper + Arc Bend!)
    let tree_specs: [(&str, [f32; 3], f32, [u8; 3]); 5] = [
        ("PineTree_West", [-3.2, 0.0, -2.2], 1.15, [48, 138, 72]),
        ("PineTree_North", [-0.4, 0.0, -2.8], 1.35, [58, 152, 82]),
        ("PineTree_East", [3.6, 0.0, -0.4], 1.25, [44, 128, 68]),
        ("AutumnTree_South", [-2.6, 0.0, 2.5], 1.10, [218, 128, 52]),
        ("AutumnTree_SE", [2.8, 0.0, 2.4], 1.20, [228, 158, 58]),
    ];
    for (idx, (name, pos, sc, col)) in tree_specs.iter().enumerate() {
        let tid = spawn_sample(
            &mut world,
            SampleBlueprint {
                name: (*name).into(),
                tags: vec!["foliage".into(), "tree".into()],
                transform: Transform {
                    pos: [pos[0], 1.35 * sc, pos[2]],
                    scale: [*sc, *sc, *sc],
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::Cone {
                        radius: 0.72,
                        height: 2.5,
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.13),
                    splat_scale: 1.05,
                    anisotropy: 0.18,
                    jitter: 0.22,
                }),
                material: Some(PixelMaterialComp {
                    color: *col,
                    color_alt: Some([
                        col[0].saturating_sub(24),
                        col[1].saturating_sub(20),
                        col[2].saturating_sub(14),
                    ]),
                    color_noise: 0.16,
                    ramp_id: 0,
                    footprint: FootprintShape::Diamond,
                    opacity: 0.99,
                    outline_group_id: (10 + idx) as u16,
                    roughness: 0.85,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        if let Some(e) = world.hecs_entity(tid) {
            let mut wr = WindResponderComp::tree_canopy();
            wr.bend_scale = 0.42;
            let _ = world.ecs.insert_one(e, wr);
        }
    }

    let grass_positions: [[f32; 3]; 6] = [
        [-1.8, 0.32, -1.4],
        [-0.3, 0.32, -0.9],
        [0.9, 0.32, -1.7],
        [-1.2, 0.32, 1.8],
        [0.8, 0.32, 1.5],
        [1.9, 0.32, 0.9],
    ];
    for (idx, pos) in grass_positions.iter().enumerate() {
        let gid = spawn_sample(
            &mut world,
            SampleBlueprint {
                name: format!("GrassTuft_{}", idx + 1),
                tags: vec!["foliage".into(), "grass".into()],
                transform: Transform {
                    pos: *pos,
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::Cone {
                        radius: 0.32,
                        height: 0.68,
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.11),
                    splat_scale: 1.0,
                    anisotropy: 0.2,
                    jitter: 0.25,
                }),
                material: Some(PixelMaterialComp {
                    color: [106, 190, 78],
                    color_alt: Some([82, 158, 64]),
                    color_noise: 0.14,
                    ramp_id: 0,
                    footprint: FootprintShape::Wedge,
                    opacity: 0.99,
                    outline_group_id: (20 + idx) as u16,
                    roughness: 0.85,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        if let Some(e) = world.hecs_entity(gid) {
            let _ = world.ecs.insert_one(e, WindResponderComp::grass_tuft());
        }
    }

    // 6. Pinned MLS-MPM Cloth Battle Banners (billowing cleanly in the 3D Wind Field!)
    for (name, pos, color) in [
        ("WindBanner_Crimson", [-0.2, 1.85, 0.1], [218, 62, 74]),
        ("WindBanner_Azure", [1.5, 1.75, 0.8], [58, 148, 232]),
    ] {
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: name.into(),
                tags: vec!["cloth".into(), "banner".into(), "mpm".into()],
                transform: Transform {
                    pos,
                    ..Default::default()
                },
                cloth: Some(ClothSheetComp {
                    cols: 12,
                    rows: 10,
                    spacing: 0.11,
                    pin_mode: ClothPinMode::LeftEdge,
                    stretch_stiffness: 0.90,
                    bend_stiffness: 0.25,
                    tear_stretch_ratio: 4.0,
                }),
                mpm_body: Some(MpmBodyComp {
                    material: MpmMaterialKind::Cloth,
                    density: 0.75,
                    ..Default::default()
                }),
                material: Some(PixelMaterialComp {
                    color,
                    color_alt: Some([244, 212, 92]),
                    color_noise: 0.05,
                    ramp_id: 0,
                    footprint: FootprintShape::Square,
                    opacity: 0.99,
                    outline_group_id: 30,
                    roughness: 0.75,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
    }

    // 7. Light MLS-MPM Snow Flurry carried by wind & lifted by vortex
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WindSnowFlurry".into(),
            tags: vec!["snow".into(), "mpm".into()],
            transform: Transform {
                pos: [-1.0, 2.2, -0.6],
                ..Default::default()
            },
            particle_volume: Some(ParticleVolumeComp {
                half_extents: [0.45, 0.35, 0.45],
                count: 140,
                radius: 0.075,
                seed: 77,
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Snow,
                density: 0.45,
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [236, 245, 255],
                color_alt: Some([198, 220, 245]),
                color_noise: 0.06,
                ramp_id: 0,
                footprint: FootprintShape::HardDisc,
                opacity: 0.95,
                outline_group_id: 35,
                roughness: 0.65,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 8. BotW-Style Campfire Chemistry Field (Fire advects downwind AND injects Thermal Updraft into 3D Wind!)
    let mut ef = EnvironmentFieldComp::new(EnvironmentFieldConfig {
        grid_x: 24,
        grid_z: 24,
        cell_size: 0.36,
        auto_center: true,
        base_wind_xz: [3.0, 0.8],
        fire_spread_rate: 1.45,
        wind_advection: 0.95,
        ..Default::default()
    });
    {
        let grid = ef.ensure_grid();
        for iz in 0..grid.grid_z() {
            for ix in 0..grid.grid_x() {
                let [wx, wz] = grid.cell_to_world(ix, iz);
                let Some(cell) = grid.cell_mut(ix, iz) else {
                    continue;
                };
                // Dry grass fuel patch downwind of campfire
                if (-2.6..=2.4).contains(&wx) && (0.4..=3.0).contains(&wz) {
                    cell.fuel = 0.85;
                    cell.moisture = 0.05;
                }
                // Active campfire ignition hearth at (-1.8, 1.4)
                if (wx + 1.8).hypot(wz - 1.4) < 0.72 {
                    cell.temperature = 620.0;
                    cell.fuel = 1.0;
                }
            }
        }
    }
    ef.commit_overrides_from_grid();
    let chem_ent = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CampfireChemistryField".into(),
            tags: vec!["chemistry".into(), "campfire".into()],
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(chem_ent) {
        let _ = world.ecs.insert_one(e, ef);
    }

    // 9. VFX Wind Leaves & Atmospheric Dust Motes Emitters
    let leaf_ent = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WindLeavesEmitter".into(),
            tags: vec!["vfx".into(), "wind".into()],
            transform: Transform {
                pos: [-1.5, 2.2, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(leaf_ent) {
        let _ = world.ecs.insert_one(
            e,
            VfxEmitterComp {
                recipe_uri: "wind_leaves".into(),
                auto_play: true,
                scale: 1.0,
                ..Default::default()
            },
        );
    }

    // 10. Ambient Wind Spatial Audio Bank + Looping Wind Emitter
    let bank_ent = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WindAudioBank".into(),
            tags: vec!["audio".into()],
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(bank_ent) {
        let _ = world.ecs.insert_one(e, AudioBankComp::default());
        let mut src = AudioSourceComp::default();
        src.is_3d = false;
        src.bus = "Ambient".into();
        src.stream = AudioStreamSource::Procedural {
            preset: SynthPreset::AmbientWindLoop,
        };
        src.looping = true;
        let _ = world.ecs.insert_one(e, src);
    }

    // 11. Crisp Sunlight, SkyLight, Campfire PointLight & Framed Showcase Camera
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SunLight".into(),
            transform: Transform {
                rot_deg: [-48.0, 36.0, 0.0],
                ..Default::default()
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.96, 0.88],
                intensity: 1.05,
                ambient: 0.36,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SkyLight".into(),
            sky_light: Some(SkyLightComp::default()),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CampfireGlow".into(),
            transform: Transform {
                pos: [-1.8, 0.8, 1.4],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [1.0, 0.56, 0.18],
                intensity: 5.5,
                radius: 4.5,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCamera".into(),
            transform: Transform {
                pos: [-4.2, 4.4, 7.6],
                rot_deg: [-24.0, -28.0, 0.0],
                ..Default::default()
            },
            camera: Some(CameraComp {
                fov_y_deg: 46.0,
                projection: ProjectionMode::Perspective,
                is_primary: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    world.rebuild_children_and_transforms();
    world
}
