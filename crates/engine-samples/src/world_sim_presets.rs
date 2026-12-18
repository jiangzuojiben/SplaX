use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_anim::{
    AnimClip, AnimNotifyEvent, AnimNotifyKind, AnimParamValue, AnimPlayerComp, AnimState,
    AnimStateMachine, AnimTransition, BoneDef, BoneTrack, CompareOp, Easing, Keyframe,
    SkeletonComp, SkeletonRig, TransitionCondition,
};
use engine_audio::{AudioBackendKind, AudioBankComp, AudioListenerComp};
use engine_chemistry::{EnvironmentFieldComp, EnvironmentFieldConfig};
use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_render_config::render_settings::{FootprintShape, RenderSettings, StylizationPipelineMode};
use engine_destruct::{
    AnchorPolicy, DestructibleVoxelComp, VoxelMaterialKind, VoxelRecipe, VoxelVolume,
};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, EntityId, MpmBodyComp, MpmMaterialKind, PointLightComp,
    ScriptComp, SkyLightComp, Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_gameplay::{
    CharacterControlMode, CharacterControllerComp, NavAgentComp, NavGoal, NavGridComp,
};
use engine_gas::{AbilitySystemComp, GameplayTag};
use engine_pcg::{
    ClimateConfig, GrammarRule, PcgLandmarkKind, PcgNode, PcgWorldComp, PcgWorldRecipe,
    WhittakerBiomeKind, ZoneCoord, compile_world_recipe,
};
use engine_scene::scene_doc::spawn_compiled_world_plan;
use engine_splat::components::{PixelMaterialComp, ProceduralSdfComp};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_terrain::{BiomeLayer, TerrainComp, TerrainGenConfig, TrailReaction};
use engine_wind::{WindFieldComp, WindResponderComp};
use glam::Vec3;
use std::collections::BTreeMap;

fn build_lab_biped_anim(rig_name: &str) -> (SkeletonComp, AnimPlayerComp) {
    let rig = SkeletonRig {
        name: rig_name.into(),
        bones: vec![
            BoneDef {
                name: "Root".into(),
                parent: None,
                rest_pos: [0.0; 3],
                rest_rot_deg: [0.0; 3],
                rest_scale: [1.0; 3],
                bound_entity_name: None,
                spring: None,
            },
            BoneDef {
                name: "Torso".into(),
                parent: Some(0),
                rest_pos: [0.0, 0.56, 0.0],
                rest_rot_deg: [0.0; 3],
                rest_scale: [1.0; 3],
                bound_entity_name: None,
                spring: None,
            },
        ],
        sockets: vec![],
        weight_zones: vec![],
    };
    let idle_clip = AnimClip {
        name: "Idle".into(),
        duration: 0.90,
        looping: true,
        quantize_fps: None,
        tracks: vec![BoneTrack {
            bone_name: "Torso".into(),
            keyframes: vec![
                Keyframe::pos(0.0, [0.0, 0.56, 0.0], Easing::EaseInOut),
                Keyframe::pos(0.45, [0.0, 0.59, 0.0], Easing::EaseInOut),
                Keyframe::pos(0.90, [0.0, 0.56, 0.0], Easing::Linear),
            ],
        }],
        notifies: vec![],
    };
    let run_clip = AnimClip {
        name: "Run".into(),
        duration: 0.46,
        looping: true,
        quantize_fps: None,
        tracks: vec![BoneTrack {
            bone_name: "Torso".into(),
            keyframes: vec![
                Keyframe::pos(0.0, [0.0, 0.54, 0.0], Easing::EaseOut),
                Keyframe::pos(0.23, [0.0, 0.62, 0.0], Easing::EaseIn),
                Keyframe::pos(0.46, [0.0, 0.54, 0.0], Easing::Linear),
            ],
        }],
        notifies: vec![
            AnimNotifyEvent {
                time: 0.10,
                tag: "Cue.Footstep.L".into(),
                kind: AnimNotifyKind::GameplayCue,
                magnitude: 1.0,
                payload: serde_json::Value::Null,
            },
            AnimNotifyEvent {
                time: 0.33,
                tag: "Cue.Footstep.R".into(),
                kind: AnimNotifyKind::GameplayCue,
                magnitude: 1.0,
                payload: serde_json::Value::Null,
            },
        ],
    };
    let sm = AnimStateMachine {
        entry_state: "Idle".into(),
        states: vec![
            AnimState {
                name: "Idle".into(),
                clip_name: "Idle".into(),
                speed: 1.0,
                looping: Some(true),
            },
            AnimState {
                name: "Run".into(),
                clip_name: "Run".into(),
                speed: 1.0,
                looping: Some(true),
            },
        ],
        transitions: vec![
            AnimTransition {
                from_state: "Idle".into(),
                to_state: "Run".into(),
                crossfade_duration: 0.08,
                priority: 1,
                conditions: vec![TransitionCondition::Float {
                    param: "Speed".into(),
                    op: CompareOp::Greater,
                    value: 0.15,
                }],
            },
            AnimTransition {
                from_state: "Run".into(),
                to_state: "Idle".into(),
                crossfade_duration: 0.08,
                priority: 1,
                conditions: vec![TransitionCondition::Float {
                    param: "Speed".into(),
                    op: CompareOp::LessEq,
                    value: 0.15,
                }],
            },
        ],
        initial_params: BTreeMap::from([
            ("Speed".into(), AnimParamValue::Float(0.0)),
            ("Grounded".into(), AnimParamValue::Bool(true)),
            ("VerticalVel".into(), AnimParamValue::Float(0.0)),
            ("Moving".into(), AnimParamValue::Bool(false)),
        ]),
    };
    (
        SkeletonComp {
            rig,
            skinned: false,
            ..Default::default()
        },
        AnimPlayerComp {
            clips: vec![idle_clip, run_clip],
            state_machine: Some(sm),
            quantize_fps: Some(12.0),
            ..Default::default()
        },
    )
}

/// Compute exact Euler `rot_deg` (`YXZ`) matching `orbit_camera_from_comp` so a camera at `eye`
/// looks cleanly at `target` with zero roll.
fn look_at_rot_deg(eye: [f32; 3], target: [f32; 3]) -> [f32; 3] {
    let dir = (Vec3::from(target) - Vec3::from(eye)).normalize_or_zero();
    if dir.length_squared() < 1e-6 {
        return [0.0, 0.0, 0.0];
    }
    let back = -dir;
    let pitch_deg = -back.y.clamp(-1.0, 1.0).asin().to_degrees();
    let yaw_deg = if back.x * back.x + back.z * back.z > 1e-6 {
        back.x.atan2(back.z).to_degrees()
    } else {
        0.0
    };
    [pitch_deg, yaw_deg, 0.0]
}

fn spawn_perspective_cam(
    world: &mut GameWorld,
    name: &str,
    eye: [f32; 3],
    target: [f32; 3],
    fov_y_deg: f32,
) -> EntityId {
    let dist = (Vec3::from(target) - Vec3::from(eye)).length().max(2.0);
    spawn_sample(
        world,
        SampleBlueprint {
            name: name.into(),
            tags: vec!["camera".into(), "station".into()],
            transform: Transform {
                pos: eye,
                rot_deg: look_at_rot_deg(eye, target),
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Perspective,
                fov_y_deg,
                ortho_half_height: 4.5,
                near: 0.1,
                far: 120.0,
                focus_distance: dist,
                is_primary: false,
                ..Default::default()
            }),
            ..Default::default()
        },
    )
}

fn spawn_chem_dummy(
    world: &mut GameWorld,
    name: &str,
    pos: [f32; 3],
    body_color: [u8; 3],
    body_alt: [u8; 3],
    outline_group_id: u16,
    role_tag: &str,
) -> EntityId {
    let mut asc = AbilitySystemComp::combat_starter(150.0, 100.0, 10.0);
    asc.initial_tags.push(GameplayTag::new("Faction.TestDummy"));
    asc.initial_tags.push(GameplayTag::new(role_tag));
    spawn_sample(
        world,
        SampleBlueprint {
            name: name.into(),
            tags: vec![
                "chemistry".into(),
                "gas_target".into(),
                "dummy".into(),
            ],
            transform: Transform {
                pos: [pos[0], pos[1] + 0.44, pos[2]],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.24,
                    half_height: 0.22,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.085),
                splat_scale: 0.94,
                anisotropy: 0.16,
                jitter: 0.08,
            }),
            material: Some(PixelMaterialComp {
                color: body_color,
                color_alt: Some(body_alt),
                color_noise: 0.08,
                ramp_id: 0,
                footprint: FootprintShape::HardDisc,
                opacity: 0.99,
                outline_group_id,
                roughness: 0.45,
                metallic: 0.12,
                ..Default::default()
            }),
            ability_system: Some(asc),
            ..Default::default()
        },
    )
}

fn spawn_station_beacon(
    world: &mut GameWorld,
    name: &str,
    pos: [f32; 3],
    emissive: [f32; 3],
    cap_rgb: [u8; 3],
    outline_group_id: u16,
) {
    let base_id = spawn_sample(
        world,
        SampleBlueprint {
            name: name.into(),
            tags: vec!["static".into(), "lab_prop".into(), "beacon".into()],
            transform: Transform {
                pos: [pos[0], pos[1] + 0.30, pos[2]],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cylinder {
                    radius: 0.13,
                    half_height: 0.30,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.08),
                splat_scale: 0.92,
                anisotropy: 0.18,
                jitter: 0.05,
            }),
            material: Some(PixelMaterialComp {
                color: [66, 74, 92],
                color_alt: Some([54, 60, 76]),
                color_noise: 0.05,
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.99,
                outline_group_id,
                roughness: 0.55,
                metallic: 0.45,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: format!("{name}_Cap"),
            tags: vec!["static".into(), "lab_prop".into(), "beacon_cap".into()],
            parent: Some(base_id),
            transform: Transform {
                pos: [0.0, 0.38, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.14 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.075),
                splat_scale: 0.94,
                anisotropy: 0.12,
                jitter: 0.04,
            }),
            material: Some(PixelMaterialComp {
                color: cap_rgb,
                color_alt: None,
                color_noise: 0.03,
                ramp_id: 0,
                footprint: FootprintShape::HardDisc,
                opacity: 0.99,
                outline_group_id,
                roughness: 0.22,
                emissive_color: emissive,
                emissive_intensity: 2.2,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
}

/// Curated render settings for `chemistry_destruct_lab.ron`:
/// crisp `pixel_scale = 2` HDR-to-Pixel pipeline with bloom (ember/arc glow) and procedural
/// volumes enabled for transient `FireSmokePlume` & `SteamCloud` reactions.
pub fn chemistry_destruct_lab_render_settings() -> RenderSettings {
    let mut rs = RenderSettings::default();
    rs.pixel_scale = 2;
    rs.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
    rs.use_color_ramps = false;
    rs.dither_strength = 0.45;
    rs.outline_enabled = true;
    rs.outline_depth_thresh = 0.55;
    rs.outline_normal_thresh = -1.0;
    rs.outline_color_srgb = [0.08, 0.06, 0.12];
    rs.sun_azimuth_deg = 38.0;
    rs.sun_elevation_deg = 54.0;
    rs.sun_intensity = 1.15;
    rs.ambient_strength = 0.40;
    rs.background_srgb = [0.09, 0.13, 0.21];
    rs.post.bloom_enabled = true;
    rs.post.bloom_threshold = 0.95;
    rs.post.bloom_intensity = 0.30;
    rs.volume.enabled = true;
    rs.volumetric_fog.enabled = false;
    rs
}

/// Default editor camera framing the full 5-bay modular laboratory platform.
pub fn chemistry_destruct_lab_editor_camera() -> OrbitCamera {
    let mut cam = OrbitCamera::new_isometric();
    cam.target = Vec3::new(0.15, 0.45, 0.05);
    cam.yaw = std::f32::consts::FRAC_PI_4;
    cam.pitch = 0.6154797;
    cam.distance = 19.5;
    cam.fov_y_deg = 40.0;
    cam.ortho_half_height = 6.2;
    cam.projection = ProjectionMode::Orthographic;
    cam.pixel_snap = true;
    cam
}

/// Dedicated World-Sim Chemistry & Destructibles Test Lab (`chemistry_destruct_lab`):
/// Compact 5-bay modular laboratory platform (`11.2m × 9.6m`) built on a flat sculpted
/// `TerrainComp` deck so `chemistry_surface.wgsl` paints live `burn`, `char_ash`, `frost`,
/// and `charge` directly onto the floor alongside destructible voxels:
/// - **Bay 1 (Pyro-Oil Trench)**: Recessed `OilTrenchRock` linking west ignition lane to
///   `OilBarrelA` & `OilBarrelB` for downwind `OilFlash` and chain detonation.
/// - **Bay 2 (Wildfire & K.ecology Meadow)**: `DryGrassMeadow` coupled to `LabWindField`
///   (`+X` breeze) with `WindGrassTuft_1..4`, `CrateStack`, and `ChemDummy_Fire` (`State.Burning` / `State.Wet`)
///   for downwind wildfire, thermal updrafts, water `SteamBurst` extinguish, and `K.ecology` regrowth.
/// - **Bay 3 (Cryo-Thermal Basin)**: Sub-zero `FrostIceBasin` beneath meltable `IceBlock`
///   for bidirectional `IceMelted` <-> `Frozen` phase transitions.
/// - **Bay 4 (Electro-Hydro Bridge vs Dry Insulator Gap)**: `WaterPoolA` + `MetalConductorPillar`
///   + `MetalConduitBar` -> `ChemDummy_Conductor` (`State.Electrified`), separated by a 3-cell
///   dry `InsulatorStoneRock` barrier from isolated `WaterPoolB` + `ChemDummy_Insulated`
///   (demonstrating strict insulation until bridged with Water!).
/// - **Bay 5 (Destructibles & Hardness Row)**: `DestructibleStatue` (Brick),
///   `CantileverBridge` (`AnchorPolicy::ExplicitCoords`), `StoneArchWall` (Stone, hardness 2.4),
///   and `GlassScreen` (Glass, hardness 0.45) for fracture & hardness comparison.
/// - **Interactive Controller (`LabController`)**: Quiet on Play entry; hotkeys `1`–`7`, `W`, `C`, `Space`.
pub fn preset_chemistry_destruct_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — Chemistry & Destructibles Lab".to_string(),
        default_res: 0.10,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.09, 0.13, 0.21],
    });

    // ── 1. Compact Modular Laboratory Terrain Deck (`TerrainComp` -> full `chemistry_surface.wgsl` tinting!) ──
    let lab_biomes = vec![
        // 0: Default architectural lab slate (dry, non-flammable, insulating)
        BiomeLayer {
            name: "LabSlateRock".into(),
            color: [84, 94, 116],
            ramp_id: 0,
            footprint: FootprintShape::Square,
            roughness: 0.78,
            friction: 0.68,
            color_noise: 0.05,
            min_height: -100.0,
            max_height: 100.0,
            max_slope_deg: 90.0,
            trail_reaction: TrailReaction::None,
        },
        // 1: Dry golden grass/straw meadow (high biomass fuel for Bay 2 wildfire & regrowth)
        BiomeLayer {
            name: "DryGrassMeadow".into(),
            color: [192, 170, 74],
            ramp_id: 0,
            footprint: FootprintShape::HardDisc,
            roughness: 0.88,
            friction: 0.62,
            color_noise: 0.10,
            min_height: 50.0,
            max_height: 60.0,
            max_slope_deg: 90.0,
            trail_reaction: TrailReaction::PressGrass,
        },
        // 2: Recessed glossy dark oil containment trench (Bay 1)
        BiomeLayer {
            name: "OilTrenchRock".into(),
            color: [24, 20, 32],
            ramp_id: 0,
            footprint: FootprintShape::Square,
            roughness: 0.22,
            friction: 0.42,
            color_noise: 0.06,
            min_height: 50.0,
            max_height: 60.0,
            max_slope_deg: 90.0,
            trail_reaction: TrailReaction::None,
        },
        // 3: Arctic frost & ice basin beneath IceBlock (Bay 3)
        BiomeLayer {
            name: "FrostIceBasin".into(),
            color: [186, 236, 255],
            ramp_id: 0,
            footprint: FootprintShape::Chip,
            roughness: 0.26,
            friction: 0.22,
            color_noise: 0.08,
            min_height: 50.0,
            max_height: 60.0,
            max_slope_deg: 90.0,
            trail_reaction: TrailReaction::Footprint,
        },
        // 4: Shallow laboratory conductive water pool bed (Bay 4 Pool A & isolated Pool B)
        BiomeLayer {
            name: "WaterPoolBed".into(),
            color: [42, 168, 226],
            ramp_id: 0,
            footprint: FootprintShape::Square,
            roughness: 0.16,
            friction: 0.30,
            color_noise: 0.06,
            min_height: 50.0,
            max_height: 60.0,
            max_slope_deg: 90.0,
            trail_reaction: TrailReaction::WaterRipple,
        },
        // 5: Warm dry ceramic/stone electrical insulator barrier between Pool A and Pool B
        BiomeLayer {
            name: "InsulatorStoneRock".into(),
            color: [208, 198, 174],
            ramp_id: 0,
            footprint: FootprintShape::Square,
            roughness: 0.84,
            friction: 0.72,
            color_noise: 0.05,
            min_height: 50.0,
            max_height: 60.0,
            max_slope_deg: 90.0,
            trail_reaction: TrailReaction::None,
        },
    ];

    let mut terrain = TerrainComp::new(TerrainGenConfig {
        seed: 707,
        grid_x: 71,
        grid_z: 61,
        cell_size: 0.16,
        chunk_size: 16,
        amplitude: 0.0,
        frequency: 0.1,
        octaves: 1,
        ridge_weight: 0.0,
        terrace_steps: None,
        island_falloff: 0.0,
        erosion_iterations: 0,
        water_level: None,
        contour_enabled: false,
        cliff_fill_enabled: true,
        scatter_enabled: false,
        scatter_density: 0.0,
        splat_scale: 1.06,
        outline_group_id: 1,
        ..Default::default()
    });
    terrain.biomes = lab_biomes;
    terrain.scatter_rules.clear();

    // Paint clean modular bay footprints onto `LabArenaFloor` via sparse biome & height deltas
    {
        let grid = terrain.grid_cow().into_owned();
        let mut biome_overrides = BTreeMap::new();
        let mut height_deltas = BTreeMap::new();
        for iz in 0..grid.grid_z {
            for ix in 0..grid.grid_x {
                let (wx, wz) = grid.vertex_local_xz(ix, iz);
                let idx = grid.idx(ix, iz) as u32;

                // Bay 1: Recessed Pyro-Oil Trench
                if (-3.80..=0.20).contains(&wx) && (-1.55..=-0.25).contains(&wz) {
                    biome_overrides.insert(idx, 2u8);
                    height_deltas.insert(idx, -0.08f32);
                }
                // Bay 2: Dry Grass / Biomass Meadow
                else if (-4.80..=-1.50).contains(&wx) && (0.45..=3.25).contains(&wz) {
                    biome_overrides.insert(idx, 1u8);
                    height_deltas.insert(idx, 0.02f32);
                }
                // Bay 3: Cryo-Thermal Frost Basin
                else if (-1.15..=0.45).contains(&wx) && (0.75..=2.55).contains(&wz) {
                    biome_overrides.insert(idx, 3u8);
                    height_deltas.insert(idx, -0.05f32);
                }
                // Bay 4a: Primary Conductive Water Pool A
                else if (0.85..=2.55).contains(&wx) && (0.60..=2.80).contains(&wz) {
                    biome_overrides.insert(idx, 4u8);
                    height_deltas.insert(idx, -0.08f32);
                }
                // Bay 4b: Raised Dry Insulator Stone Barrier (strictly dry non-conductive gap!)
                else if (3.35..=4.15).contains(&wx) && (0.60..=2.80).contains(&wz) {
                    biome_overrides.insert(idx, 5u8);
                    height_deltas.insert(idx, 0.03f32);
                }
                // Bay 4c: Isolated Far Water Pool B (behind insulator gap)
                else if (4.25..=5.15).contains(&wx) && (0.80..=2.60).contains(&wz) {
                    biome_overrides.insert(idx, 4u8);
                    height_deltas.insert(idx, -0.08f32);
                }
            }
        }
        terrain.biome_overrides = biome_overrides;
        terrain.height_deltas = height_deltas;
        terrain.reset_runtime_state();
    }

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabArenaFloor".into(),
            tags: vec![
                "static".into(),
                "floor".into(),
                "arena".into(),
                "terrain".into(),
            ],
            terrain: Some(terrain),
            ..Default::default()
        },
    );

    // Architectural beveled lab plinth beneath the terrain deck for crisp diorama thickness
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabPlinthBase".into(),
            tags: vec!["static".into(), "plinth".into(), "lab_prop".into()],
            transform: Transform {
                pos: [0.0, -0.40, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [5.85, 0.28, 5.05],
                    radius: 0.07,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.18),
                splat_scale: 0.96,
                anisotropy: 0.22,
                jitter: 0.08,
            }),
            material: Some(PixelMaterialComp {
                color: [44, 50, 64],
                color_alt: Some([36, 40, 54]),
                color_noise: 0.05,
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.99,
                outline_group_id: 2,
                roughness: 0.82,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // Subtle modular bay curb dividers & color-coded station beacon pylons
    let curbs: [(&str, [f32; 3], [f32; 3]); 3] = [
        ("LabCurb_NorthRow", [0.0, 0.04, -2.05], [5.15, 0.045, 0.09]),
        ("LabCurb_WestMid", [-1.32, 0.04, 1.85], [0.09, 0.045, 1.45]),
        ("LabCurb_CryoElectro", [0.64, 0.04, 1.70], [0.09, 0.045, 1.15]),
    ];
    for (cname, cpos, che) in curbs {
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: cname.into(),
                tags: vec!["static".into(), "lab_prop".into(), "curb".into()],
                transform: Transform {
                    pos: cpos,
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::RoundBox {
                        half_extents: che,
                        radius: 0.02,
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.09),
                    splat_scale: 0.94,
                    anisotropy: 0.18,
                    jitter: 0.04,
                }),
                material: Some(PixelMaterialComp {
                    color: [112, 122, 142],
                    color_alt: Some([92, 102, 122]),
                    color_noise: 0.05,
                    ramp_id: 2,
                    footprint: FootprintShape::Square,
                    opacity: 0.99,
                    outline_group_id: 3,
                    roughness: 0.72,
                    metallic: 0.15,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
    }

    spawn_station_beacon(
        &mut world,
        "Beacon_PyroOil",
        [-4.35, 0.0, -0.90],
        [1.0, 0.45, 0.08],
        [255, 148, 56],
        10,
    );
    spawn_station_beacon(
        &mut world,
        "Beacon_Wildfire",
        [-5.15, 0.0, 1.85],
        [0.92, 0.76, 0.18],
        [232, 206, 86],
        11,
    );
    spawn_station_beacon(
        &mut world,
        "Beacon_Cryo",
        [-1.05, 0.0, 3.15],
        [0.32, 0.86, 1.0],
        [136, 228, 255],
        12,
    );
    spawn_station_beacon(
        &mut world,
        "Beacon_Electro",
        [2.35, 0.0, 3.25],
        [0.42, 0.72, 1.0],
        [132, 184, 255],
        13,
    );

    // ── 2. High-Resolution 44×38 Persistent Environment Chemistry Field (`[-5.375, +5.375] × [-4.625, +4.625]`) ──
    let mut ef = EnvironmentFieldComp::new(EnvironmentFieldConfig {
        grid_x: 44,
        grid_z: 38,
        cell_size: 0.25,
        auto_center: true,
        base_wind_xz: [2.2, 0.0],
        fire_spread_rate: 1.65,
        wind_advection: 0.92,
        cooling_rate: 0.35,
        charge_conductivity_threshold: 0.30,
        charge_decay_rate: 2.2,
        updraft_strength: 7.0,
        ecology_regrowth_rate: 0.10,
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

                // Bay 1: Flammable oil slick lane connecting west ignition point to OilBarrelA & OilBarrelB
                if (-3.80..=0.20).contains(&wx) && (-1.55..=-0.25).contains(&wz) {
                    cell.oil = 0.88;
                    cell.fuel = 0.45;
                    cell.moisture = 0.0;
                    cell.frost = 0.0;
                    cell.temperature = 20.0;
                }
                // Bay 2: Dry combustible grass/biomass meadow for downwind wildfire & K.ecology regrowth
                else if (-4.80..=-1.50).contains(&wx) && (0.45..=3.25).contains(&wz) {
                    cell.fuel = 0.90;
                    cell.moisture = 0.04;
                    cell.oil = 0.0;
                    cell.frost = 0.0;
                    cell.temperature = 20.0;
                }
                // Bay 3: Sub-zero frost basin beneath IceBlock
                else if (-1.15..=0.45).contains(&wx) && (0.75..=2.55).contains(&wz) {
                    cell.temperature = -8.0;
                    cell.frost = 0.72;
                    cell.moisture = 0.25;
                    cell.fuel = 0.0;
                    cell.oil = 0.0;
                }
                // Bay 4a: Primary standing water pool enveloping MetalConductorPillar
                else if (0.85..=2.55).contains(&wx) && (0.60..=2.80).contains(&wz) {
                    cell.moisture = 0.94;
                    cell.fuel = 0.0;
                    cell.oil = 0.0;
                    cell.frost = 0.0;
                    cell.temperature = 14.0;
                }
                // Bay 4b: Dry insulating stone barrier (explicitly zero moisture so charge never leaks)
                else if (3.35..=4.15).contains(&wx) && (0.60..=2.80).contains(&wz) {
                    cell.moisture = 0.0;
                    cell.fuel = 0.0;
                    cell.oil = 0.0;
                    cell.frost = 0.0;
                    cell.temperature = 20.0;
                }
                // Bay 4c: Isolated far water pool B
                else if (4.25..=5.15).contains(&wx) && (0.80..=2.60).contains(&wz) {
                    cell.moisture = 0.94;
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

    // ── 3. Unified 3D Wind Field (bidirectional coupling: advects wildfire + lifts ThermalUpdrafts!) ──
    let mut wind_cfg = WindFieldComp {
        enabled: true,
        grid_dims: [24, 12, 24],
        voxel_size: 0.55,
        global_direction: [1.0, 0.0, 0.0],
        global_speed: 2.2,
        gust_strength: 0.75,
        gust_frequency: 0.55,
        gust_wavelength: 9.0,
        turbulence_strength: 0.65,
        chemistry_coupling: true,
        audio_coupling: false,
        show_wind_streaks: true,
        streak_count: 8,
        debug_draw_vectors: false,
        ..Default::default()
    };
    wind_cfg.sanitize();
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabWindField".into(),
            tags: vec!["wind".into(), "environment".into(), "chemistry".into()],
            wind_field: Some(wind_cfg),
            ..Default::default()
        },
    );

    // Subtle wind-responsive dry grass tufts along Bay 2 edge to visualize prevailing +X breeze & thermal lift
    let tuft_positions: [[f32; 3]; 4] = [
        [-4.45, 0.28, 0.78],
        [-3.35, 0.28, 0.74],
        [-2.15, 0.28, 0.78],
        [-4.45, 0.28, 2.90],
    ];
    for (idx, pos) in tuft_positions.iter().enumerate() {
        let mut wr = WindResponderComp::grass_tuft();
        wr.bend_scale = 0.48;
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: format!("WindGrassTuft_{}", idx + 1),
                tags: vec!["foliage".into(), "grass".into(), "wind".into()],
                transform: Transform {
                    pos: *pos,
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::Cone {
                        radius: 0.22,
                        height: 0.52,
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.09),
                    splat_scale: 0.96,
                    anisotropy: 0.20,
                    jitter: 0.22,
                }),
                material: Some(PixelMaterialComp {
                    color: [194, 174, 76],
                    color_alt: Some([158, 142, 58]),
                    color_noise: 0.14,
                    ramp_id: 0,
                    footprint: FootprintShape::Wedge,
                    opacity: 0.99,
                    outline_group_id: (20 + idx) as u16,
                    roughness: 0.86,
                    ..Default::default()
                }),
                wind_responder: Some(wr),
                ..Default::default()
            },
        );
    }

    // ── 4. Bay 1: Explosive OilBarrel Pair (1.05m spacing in recessed OilTrench -> guaranteed chain blast!) ──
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
                pos: [-2.0, -0.06, -0.9],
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
                pos: [-0.95, -0.06, -0.9],
                ..Default::default()
            },
            destructible_voxel: Some(barrel_b),
            ..Default::default()
        },
    );

    // ── 5. Bay 3: Meltable Ice Voxel Block seated inside recessed FrostIceBasin ──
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
                pos: [-0.35, -0.04, 1.65],
                ..Default::default()
            },
            destructible_voxel: Some(ice_block),
            ..Default::default()
        },
    );

    // ── 6. Bay 4: Metal Conductor Pillar + Metal Conduit Bar (bridging WaterPoolA -> ChemDummy_Conductor) ──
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
                pos: [2.35, -0.04, 1.70],
                ..Default::default()
            },
            destructible_voxel: Some(metal_pillar),
            ..Default::default()
        },
    );

    let conduit_dims = [6, 1, 2];
    let mut conduit_vol = VoxelVolume::new_empty(conduit_dims, 0.16, AnchorPolicy::BottomLayer);
    for z in 0..conduit_dims[2] {
        for x in 0..conduit_dims[0] {
            conduit_vol.set(x, 0, z, VoxelMaterialKind::Metal);
        }
    }
    let mut conduit_bar = DestructibleVoxelComp::new(
        VoxelRecipe::Custom {
            dims: conduit_dims,
            cells: conduit_vol.to_dense_cells(),
        },
        0.16,
    );
    conduit_bar.outline_group_id = 110;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MetalConduitBar".into(),
            tags: vec!["destructible".into(), "metal".into(), "conductor".into()],
            transform: Transform {
                pos: [2.60, 0.02, 1.70],
                ..Default::default()
            },
            destructible_voxel: Some(conduit_bar),
            ..Default::default()
        },
    );

    // ── 7. Bay 5 & Mid-East: Destructible Hardness & Anchor Comparison Structures ──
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
                pos: [2.40, 0.0, -0.90],
                ..Default::default()
            },
            destructible_voxel: Some(glass_screen),
            ..Default::default()
        },
    );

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
                pos: [2.80, 0.0, -3.10],
                ..Default::default()
            },
            destructible_voxel: Some(stone_wall),
            ..Default::default()
        },
    );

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
                pos: [-3.90, 0.02, 2.45],
                rot_deg: [0.0, 12.0, 0.0],
                scale: [1.0; 3],
            },
            destructible_voxel: Some(crate_stack),
            ..Default::default()
        },
    );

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
                pos: [-0.60, 0.0, -3.10],
                ..Default::default()
            },
            destructible_voxel: Some(cantilever_bridge),
            ..Default::default()
        },
    );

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
                pos: [-3.80, 0.0, -3.10],
                ..Default::default()
            },
            destructible_voxel: Some(statue),
            ..Default::default()
        },
    );

    // ── 8. Four GAS Elemental Test Dummies (State.Burning / State.Wet / State.Frozen / State.Electrified parity) ──
    spawn_chem_dummy(
        &mut world,
        "ChemDummy_Fire",
        [-2.60, 0.02, 1.80],
        [232, 152, 74],
        [194, 112, 54],
        120,
        "Role.WildfireProbe",
    );
    spawn_chem_dummy(
        &mut world,
        "ChemDummy_Cryo",
        [-0.35, -0.02, 2.38],
        [142, 232, 255],
        [92, 186, 224],
        123,
        "Role.CryoProbe",
    );
    spawn_chem_dummy(
        &mut world,
        "ChemDummy_Conductor",
        [2.95, 0.0, 1.70],
        [82, 198, 224],
        [56, 154, 186],
        121,
        "Role.ConductorProbe",
    );
    spawn_chem_dummy(
        &mut world,
        "ChemDummy_Insulated",
        [4.75, -0.04, 1.70],
        [192, 196, 206],
        [152, 158, 172],
        122,
        "Role.InsulatedProbe",
    );

    // ── 8b. MPM Thermal Updraft Probe in Bay 2 (lifted by ThermalUpdraft velocity impulses on wildfire!) ──
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ThermalFloatOrb".into(),
            tags: vec!["mpm".into(), "chemistry".into(), "updraft_probe".into()],
            transform: Transform {
                pos: [-2.55, 0.26, 2.68],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.24 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.10),
                splat_scale: 0.94,
                anisotropy: 0.20,
                jitter: 0.10,
            }),
            material: Some(PixelMaterialComp {
                color: [255, 192, 72],
                color_alt: Some([238, 122, 46]),
                color_noise: 0.08,
                ramp_id: 5,
                footprint: FootprintShape::HardDisc,
                opacity: 0.98,
                outline_group_id: 125,
                emissive_color: [1.0, 0.62, 0.20],
                emissive_intensity: 0.45,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                youngs_modulus: 620.0,
                poissons_ratio: 0.28,
                density: 0.55,
                fill_interior: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // ── 8c. 2.5D Chemistry-Aware NavGrid & AI Patrol Bot (auto-detours around active fire / electricity / frost!) ──
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabNavGrid".into(),
            tags: vec!["nav".into(), "navgrid".into(), "chemistry".into()],
            nav_grid: Some(NavGridComp {
                bounds_min: [-5.35, -4.55],
                bounds_max: [5.35, 4.55],
                cell_size: 0.35,
                agent_radius: 0.26,
                agent_height: 1.15,
                max_step_height: 0.35,
                max_drop_height: 0.60,
                max_slope_deg: 45.0,
                hazard_cost_weight: 18.0,
                auto_bake_on_play: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    let (bot_skel, bot_anim) = build_lab_biped_anim("ChemPatrolBot_Rig");
    let mut bot_asc = AbilitySystemComp::combat_starter(120.0, 60.0, 8.0);
    bot_asc.add_loose_tag(&GameplayTag::new("Role.HazardPatrol"));
    let bot_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ChemPatrolBot".into(),
            tags: vec!["npc".into(), "nav_agent".into(), "chemistry".into()],
            transform: Transform {
                pos: [-3.45, 0.0, 3.65],
                rot_deg: [0.0, 90.0, 0.0],
                scale: [1.0; 3],
            },
            character_controller: Some(CharacterControllerComp {
                radius: 0.26,
                height: 1.15,
                move_speed: 2.6,
                step_height: 0.35,
                control_mode: CharacterControlMode::NavAgent,
                auto_drive_anim: true,
                ..Default::default()
            }),
            nav_agent: Some(NavAgentComp {
                goal: NavGoal::Patrol {
                    waypoints: vec![
                        [-3.45, 0.0, 3.65],
                        [-2.60, 0.0, 0.65],
                        [3.75, 0.0, 0.20],
                        [1.85, 0.0, 3.65],
                    ],
                    loop_patrol: true,
                    wait_seconds: 0.35,
                },
                stopping_distance: 0.38,
                repath_interval: 0.30,
                avoidance_strength: 1.0,
                avoidance_radius: 0.42,
                avoid_hazards: true,
                ..Default::default()
            }),
            ability_system: Some(bot_asc),
            skeleton: Some(bot_skel),
            anim_player: Some(bot_anim),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ChemPatrolBotBody".into(),
            tags: vec!["npc_mesh".into()],
            parent: Some(bot_id),
            transform: Transform {
                pos: [0.0, 0.50, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.22,
                    half_height: 0.28,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.08),
                splat_scale: 0.92,
                anisotropy: 0.16,
                jitter: 0.05,
            }),
            material: Some(PixelMaterialComp {
                color: [66, 206, 174],
                color_alt: Some([46, 152, 134]),
                color_noise: 0.05,
                ramp_id: 3,
                footprint: FootprintShape::HardDisc,
                opacity: 0.98,
                outline_group_id: 126,
                roughness: 0.42,
                metallic: 0.25,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ChemPatrolBotHead".into(),
            tags: vec!["npc_mesh".into()],
            parent: Some(bot_id),
            transform: Transform {
                pos: [0.0, 0.96, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.18 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.08),
                splat_scale: 0.92,
                anisotropy: 0.14,
                jitter: 0.04,
            }),
            material: Some(PixelMaterialComp {
                color: [244, 212, 92],
                ramp_id: 4,
                footprint: FootprintShape::HardDisc,
                opacity: 0.98,
                outline_group_id: 127,
                emissive_color: [1.0, 0.85, 0.35],
                emissive_intensity: 0.35,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // ── 8d. Playable Lab Explorer (WASD + Shift + Space KCC: ice friction + hazard GAS + Surface Audio!) ──
    let (hero_skel, hero_anim) = build_lab_biped_anim("ChemLabExplorer_Rig");
    let mut hero_asc = AbilitySystemComp::combat_starter(150.0, 100.0, 12.0);
    hero_asc.add_loose_tag(&GameplayTag::new("Role.LabExplorer"));
    let hero_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ChemLabExplorer".into(),
            tags: vec!["player".into(), "character".into(), "chemistry".into()],
            transform: Transform {
                pos: [1.05, 0.0, 3.92],
                rot_deg: [0.0, 180.0, 0.0],
                scale: [1.0; 3],
            },
            character_controller: Some(CharacterControllerComp {
                control_mode: CharacterControlMode::PlayerInput,
                radius: 0.26,
                height: 1.20,
                move_speed: 3.4,
                step_height: 0.35,
                auto_drive_anim: true,
                ..Default::default()
            }),
            audio_listener: Some(AudioListenerComp::default()),
            ability_system: Some(hero_asc),
            skeleton: Some(hero_skel),
            anim_player: Some(hero_anim),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ChemLabExplorerBody".into(),
            tags: vec!["character_mesh".into()],
            parent: Some(hero_id),
            transform: Transform {
                pos: [0.0, 0.54, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.23,
                    half_height: 0.30,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.08),
                splat_scale: 0.92,
                anisotropy: 0.16,
                jitter: 0.05,
            }),
            material: Some(PixelMaterialComp {
                color: [72, 166, 248],
                color_alt: Some([48, 122, 206]),
                color_noise: 0.05,
                ramp_id: 3,
                footprint: FootprintShape::HardDisc,
                opacity: 0.98,
                outline_group_id: 128,
                roughness: 0.45,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ChemLabExplorerHead".into(),
            tags: vec!["character_mesh".into()],
            parent: Some(hero_id),
            transform: Transform {
                pos: [0.0, 1.02, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.19 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.08),
                splat_scale: 0.92,
                anisotropy: 0.14,
                jitter: 0.04,
            }),
            material: Some(PixelMaterialComp {
                color: [242, 246, 255],
                ramp_id: 1,
                footprint: FootprintShape::HardDisc,
                opacity: 0.98,
                outline_group_id: 129,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // ── 8e. Surface-Material Audio Bank (probes Ice / Water / Wood / Stone footsteps from ChemField!) ──
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SceneAudioBank".into(),
            tags: vec!["audio".into(), "bank".into()],
            audio_bank: Some(AudioBankComp {
                backend_preference: AudioBackendKind::Auto,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // ── 9. Interactive Luau Lab Controller (quiet on Play entry; hotkeys 1-7, W, C, Space) ──
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabController".into(),
            tags: vec!["controller".into(), "script".into(), "chemistry".into()],
            script: Some(ScriptComp {
                enabled: true,
                script_path: "behaviors/chemistry_destruct_lab".to_string(),
                params: BTreeMap::new(),
            }),
            ..Default::default()
        },
    );

    // ── 10. Crisp Dual-Tone Studio Lighting & 4 Station Cameras ──
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabSun".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [6.0, 9.8, 5.5],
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
                pos: [-2.4, 2.4, 0.4],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [1.0, 0.78, 0.48],
                intensity: 2.8,
                radius: 7.5,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabCoolAccent".into(),
            tags: vec!["light".into(), "point".into()],
            transform: Transform {
                pos: [2.4, 2.4, 1.8],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [0.58, 0.86, 1.0],
                intensity: 2.4,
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
                zenith_color: [0.16, 0.25, 0.44],
                horizon_color: [0.32, 0.40, 0.56],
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
                pos: [10.4, 9.2, 10.8],
                rot_deg: [-34.0, 43.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Orthographic,
                fov_y_deg: 40.0,
                ortho_half_height: 6.2,
                near: 0.1,
                far: 120.0,
                focus_distance: 17.5,
                is_primary: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_perspective_cam(
        &mut world,
        "Cam_PyroOil",
        [-0.2, 4.4, 5.2],
        [-2.4, 0.4, 0.4],
        42.0,
    );
    spawn_perspective_cam(
        &mut world,
        "Cam_CryoElectro",
        [2.1, 4.6, 6.2],
        [2.0, 0.4, 1.6],
        42.0,
    );
    spawn_perspective_cam(
        &mut world,
        "Cam_DestructRow",
        [0.4, 4.4, 2.2],
        [-0.2, 0.7, -3.0],
        44.0,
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

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::scene_doc::SceneDoc;
    use std::path::PathBuf;

    #[test]
    fn chemistry_destruct_lab_preset_structure_and_ron_roundtrip() {
        let world = preset_chemistry_destruct_lab();
        let names: Vec<String> = world
            .list_entities(None)
            .into_iter()
            .map(|e| e.name)
            .collect();

        for required in [
            "LabArenaFloor",
            "LabPlinthBase",
            "LabChemistryField",
            "LabWindField",
            "LabController",
            "OilBarrelA",
            "OilBarrelB",
            "IceBlock",
            "MetalConductorPillar",
            "MetalConduitBar",
            "GlassScreen",
            "StoneArchWall",
            "CrateStack",
            "CantileverBridge",
            "DestructibleStatue",
            "ChemDummy_Fire",
            "ChemDummy_Cryo",
            "ChemDummy_Conductor",
            "ChemDummy_Insulated",
            "ThermalFloatOrb",
            "LabNavGrid",
            "ChemPatrolBot",
            "ChemLabExplorer",
            "SceneAudioBank",
            "MainCamera",
            "Cam_PyroOil",
            "Cam_CryoElectro",
            "Cam_DestructRow",
        ] {
            assert!(
                names.iter().any(|n| n == required),
                "missing expected entity '{required}' in chemistry_destruct_lab"
            );
        }

        // Verify LabArenaFloor uses TerrainComp so chemistry_surface.wgsl renders on ground
        let floor_id = world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "LabArenaFloor")
            .unwrap()
            .id;
        let floor_e = world.hecs_entity(floor_id).unwrap();
        assert!(
            world.ecs.get::<&TerrainComp>(floor_e).is_ok(),
            "LabArenaFloor must have TerrainComp for GPU chemistry surface tinting"
        );

        let doc = SceneDoc::from_world_with_settings(
            &world,
            Some(chemistry_destruct_lab_render_settings()),
            Some(chemistry_destruct_lab_editor_camera()),
        );
        assert_eq!(
            doc.render_settings.as_ref().map(|s| s.pipeline_mode),
            Some(StylizationPipelineMode::StylizedHdrToPixel)
        );
        let ron_str = ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default())
            .expect("serialize chemistry_destruct_lab RON");
        let decoded = SceneDoc::load_from_str(&ron_str, "ron", "chemistry_destruct_lab")
            .expect("deserialize chemistry_destruct_lab RON");
        let restored = decoded.to_world();
        assert_eq!(restored.entity_count(), world.entity_count());
    }

    #[test]
    #[ignore = "Generates scenes/chemistry_destruct_lab.ron on demand"]
    fn export_chemistry_destruct_lab_scene() {
        let world = preset_chemistry_destruct_lab();
        let doc = SceneDoc::from_world_with_settings(
            &world,
            Some(chemistry_destruct_lab_render_settings()),
            Some(chemistry_destruct_lab_editor_camera()),
        );
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scenes")
            .join("chemistry_destruct_lab.ron");
        doc.save_ron(&root)
            .unwrap_or_else(|e| panic!("failed to save {}: {e}", root.display()));
    }
}
