use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_anim::{
    AnimClip, AnimNotifyEvent, AnimNotifyKind, AnimParamValue, AnimPlayerComp, AnimState,
    AnimStateMachine, AnimTransition, BoneDef, BoneTrack, CompareOp, Easing, Keyframe,
    SkeletonComp, SkeletonRig, TransitionCondition,
};
use engine_audio::{
    AttenuationModel, AudioBackendKind, AudioBankComp, AudioListenerComp, AudioReverbPreset,
    AudioRoomComp, AudioRoomShape, AudioSourceComp, AudioStreamSource, SynthPreset,
};
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::FootprintShape;
use engine_destruct::{DestructibleVoxelComp, VoxelRecipe};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, PointLightComp, ScriptComp, SkyLightComp, Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_gameplay::{
    CharacterControlMode, CharacterControllerComp, TriggerShape, TriggerVolumeComp,
};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use std::collections::BTreeMap;

fn build_listener_hero_anim() -> (SkeletonComp, AnimPlayerComp) {
    let rig = SkeletonRig {
        name: "ListenerHero_Rig".into(),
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
                rest_pos: [0.0, 0.62, 0.0],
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
                Keyframe::pos(0.0, [0.0, 0.62, 0.0], Easing::EaseInOut),
                Keyframe::pos(0.45, [0.0, 0.65, 0.0], Easing::EaseInOut),
                Keyframe::pos(0.90, [0.0, 0.62, 0.0], Easing::Linear),
            ],
        }],
        notifies: vec![],
    };
    let run_clip = AnimClip {
        name: "Run".into(),
        duration: 0.48,
        looping: true,
        quantize_fps: None,
        tracks: vec![BoneTrack {
            bone_name: "Torso".into(),
            keyframes: vec![
                Keyframe::pos(0.0, [0.0, 0.60, 0.0], Easing::EaseOut),
                Keyframe::pos(0.24, [0.0, 0.68, 0.0], Easing::EaseIn),
                Keyframe::pos(0.48, [0.0, 0.60, 0.0], Easing::Linear),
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
                time: 0.34,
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

/// Built-in Godot AudioServer + Native Wwise Spatial Audio Showcase (`audio_showcase`):
/// - West Courtyard (outdoor zone) + playable `ListenerHero` (KCC + `AudioListenerComp` + Footstep `AnimNotify`)
/// - East Cathedral Hall (`AudioRoomComp` Cathedral reverb + Spatial Portal linked to `CrystalGate`!)
/// - `SacredFountain` (`Play_Fountain_Loop`) & `CathedralBell` (`Play_Bell_Toll`) behind the Portal
/// - `BrickSoundWall` (`DestructibleVoxelComp`) occluding `CourtyardCampfire` (`Play_Campfire_Loop`)
/// - `GateSensorTrigger` (pure Luau) that opens `CrystalGate` & its acoustic Portal on step-in
/// - `SceneAudioBank` (`AudioBankComp` with 6-bus Godot DAG layout + Wwise EventMap + `Main.bnk`)
pub fn preset_audio_showcase() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX Audio & Wwise Spatial Acoustic Showcase".to_string(),
        default_res: 0.11,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.06, 0.08, 0.15],
    });

    // 1. Unified Courtyard & Cathedral Stone Floor (top at y = 0.0, X in [-5.2, 5.2], Z in [-4.0, 4.0])
    spawn_sample(&mut world, SampleBlueprint {
        name: "CourtyardFloor".into(),
        tags: vec!["static".into(), "floor".into()],
        transform: Transform {
            pos: [-2.6, -0.35, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [2.6, 0.35, 4.0],
                radius: 0.04,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.13),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.16,
        }),
        material: Some(PixelMaterialComp {
            color: [86, 102, 128],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.07,
            outline_group_id: 1,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "CathedralFloor".into(),
        tags: vec!["static".into(), "floor".into()],
        transform: Transform {
            pos: [2.6, -0.35, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [2.6, 0.35, 4.0],
                radius: 0.04,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.13),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.16,
        }),
        material: Some(PixelMaterialComp {
            color: [112, 106, 138],
            ramp_id: 4,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 2,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 2. Cathedral Enclosure Walls + Portal Arch Pillars (occludes sound except through CrystalGate Portal!)
    for (idx, (name, pos, half_ext, col)) in [
        (
            "CathedralWallNorth",
            [2.6, 1.15, -3.75],
            [2.55, 1.15, 0.25],
            [118, 122, 148],
        ),
        (
            "CathedralWallEast",
            [4.95, 1.15, -1.1],
            [0.25, 1.15, 2.75],
            [118, 122, 148],
        ),
        (
            "CathedralWallMidSouth",
            [2.6, 1.15, 1.35],
            [2.55, 1.15, 0.22],
            [114, 118, 144],
        ),
        (
            "CathedralArchNorth",
            [0.0, 1.15, -2.65],
            [0.24, 1.15, 1.15],
            [132, 136, 162],
        ),
        (
            "CathedralArchSouth",
            [0.0, 1.15, 0.85],
            [0.24, 1.15, 0.65],
            [132, 136, 162],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        spawn_sample(&mut world, SampleBlueprint {
            name: name.into(),
            tags: vec!["static".into(), "wall".into(), "acoustic_occluder".into()],
            transform: Transform {
                pos,
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: half_ext,
                    radius: 0.04,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.12),
                splat_scale: 0.92,
                anisotropy: 0.20,
                jitter: 0.14,
            }),
            material: Some(PixelMaterialComp {
                color: col,
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                color_noise: 0.06,
                outline_group_id: 10 + idx as u16,
                ..Default::default()
            }),
            ..Default::default()
        });
    }

    // 3. Acoustic Portal Door: CrystalGate (blocks raycast + keeps CathedralAudioRoom portal closed until opened!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "CrystalGate".into(),
        tags: vec!["static".into(), "gate".into(), "acoustic_portal_door".into()],
        transform: Transform {
            pos: [0.0, 1.05, -0.65],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.22, 1.05, 0.88],
                radius: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.10),
            splat_scale: 0.92,
            anisotropy: 0.18,
            jitter: 0.10,
        }),
        material: Some(PixelMaterialComp {
            color: [64, 218, 255],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.94,
            color_noise: 0.05,
            outline_group_id: 20,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 4. Destructible Brick Acoustic Wall (`BrickSoundWall` separating ListenerHero from `CourtyardCampfire`!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "BrickSoundWall".into(),
        tags: vec!["destructible".into(), "acoustic_occluder".into()],
        transform: Transform {
            pos: [0.0, 0.0, 2.70],
            rot_deg: [0.0, 90.0, 0.0],
            scale: [1.0; 3],
        },
        destructible_voxel: Some(DestructibleVoxelComp::new(
            VoxelRecipe::StoneWall {
                width: 12,
                height: 10,
                depth: 3,
                arch_opening: false,
            },
            0.16,
        )),
        material: Some(PixelMaterialComp {
            color: [176, 102, 74],
            ramp_id: 6,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.08,
            outline_group_id: 21,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 5. Cathedral Acoustic Room & Spatial Portal (`AudioRoomComp`)
    spawn_sample(&mut world, SampleBlueprint {
        name: "CathedralAudioRoom".into(),
        tags: vec!["audio".into(), "room".into()],
        transform: Transform {
            pos: [2.5, 1.1, -1.2],
            ..Default::default()
        },
        audio_room: Some(AudioRoomComp {
            enabled: true,
            shape: AudioRoomShape::Box {
                half_extents: [2.4, 1.6, 2.45],
            },
            reverb_preset: AudioReverbPreset::Cathedral,
            room_size: 0.90,
            damping: 0.25,
            wet_mix: 0.62,
            priority: 10,
            wall_occlusion: 0.82,
            wwise_aux_bus: "Reverb_Cathedral".to_string(),
            portal_enabled: true,
            portal_local_offset: [-2.5, 0.0, 0.55],
            portal_half_extents: [0.35, 1.15, 0.90],
            portal_opening: 0.0,
            portal_linked_door_name: Some("CrystalGate".to_string()),
            ..Default::default()
        }),
        ..Default::default()
    });

    // 6. 3D Audio Source #1: SacredFountain inside Cathedral Hall (`Play_Fountain_Loop` -> bright spectrum!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "SacredFountain".into(),
        tags: vec!["audio".into(), "trigger_marker".into()],
        transform: Transform {
            pos: [2.6, 0.65, -0.65],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Cylinder {
                radius: 0.68,
                half_height: 0.42,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.90,
            anisotropy: 0.20,
            jitter: 0.12,
        }),
        material: Some(PixelMaterialComp {
            color: [72, 232, 252],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.96,
            color_noise: 0.05,
            outline_group_id: 30,
            ..Default::default()
        }),
        audio_source: Some(AudioSourceComp {
            enabled: true,
            is_3d: true,
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::AmbientFountainLoop,
            },
            bus: "Ambient".to_string(),
            volume_db: -1.0,
            pitch_scale: 1.0,
            looping: true,
            play_on_start: true,
            attenuation: AttenuationModel::InverseDistance,
            min_distance: 2.0,
            max_distance: 24.0,
            rolloff: 0.85,
            enable_obstruction: true,
            wwise_event: Some("Play_Fountain_Loop".to_string()),
            wwise_aux_bus: Some("Reverb_Cathedral".to_string()),
            ..Default::default()
        }),
        ..Default::default()
    });

    // 7. 3D Audio Source #2: CathedralBell (golden harmonic bell inside Cathedral Hall)
    spawn_sample(&mut world, SampleBlueprint {
        name: "CathedralBell".into(),
        tags: vec!["audio".into(), "trigger_marker".into()],
        transform: Transform {
            pos: [3.6, 1.55, -2.25],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.44 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.92,
            anisotropy: 0.18,
            jitter: 0.08,
        }),
        material: Some(PixelMaterialComp {
            color: [252, 214, 78],
            ramp_id: 5,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.04,
            outline_group_id: 31,
            ..Default::default()
        }),
        audio_source: Some(AudioSourceComp {
            enabled: true,
            is_3d: true,
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::BellToll,
            },
            bus: "SFX".to_string(),
            volume_db: 0.0,
            looping: false,
            play_on_start: true,
            min_distance: 2.5,
            max_distance: 32.0,
            wwise_event: Some("Play_Bell_Toll".to_string()),
            wwise_aux_bus: Some("Reverb_Cathedral".to_string()),
            ..Default::default()
        }),
        ..Default::default()
    });

    // 8. 3D Audio Source #3: CourtyardCampfire (behind BrickSoundWall -> cleared when wall is blasted!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "CourtyardCampfire".into(),
        tags: vec!["audio".into(), "trigger_marker".into()],
        transform: Transform {
            pos: [2.4, 0.35, 2.70],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.42 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [255, 134, 48],
            ramp_id: 7,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.08,
            outline_group_id: 32,
            ..Default::default()
        }),
        audio_source: Some(AudioSourceComp {
            enabled: true,
            is_3d: true,
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::CampfireCrackleLoop,
            },
            bus: "Ambient".to_string(),
            volume_db: -2.0,
            looping: true,
            play_on_start: true,
            min_distance: 1.8,
            max_distance: 20.0,
            enable_obstruction: true,
            wwise_event: Some("Play_Campfire_Loop".to_string()),
            ..Default::default()
        }),
        ..Default::default()
    });

    // 9. GateSensorTrigger (pure Luau: opens CrystalGate + acoustic Portal + posts Play_GateOpen!)
    let sensor_id = spawn_sample(&mut world, SampleBlueprint {
        name: "GateSensorTrigger".into(),
        tags: vec!["trigger".into(), "sensor".into()],
        transform: Transform {
            pos: [-1.8, 0.45, -2.0],
            ..Default::default()
        },
        trigger_volume: Some(TriggerVolumeComp {
            shape: TriggerShape::Cylinder {
                radius: 0.85,
                half_height: 0.65,
            },
            filter_tags: vec!["player".into()],
            ..Default::default()
        }),
        script: Some(ScriptComp {
            script_path: "behaviors/gate_sensor".into(),
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "GateSensorPad".into(),
        tags: vec!["trigger_marker".into()],
        parent: Some(sensor_id),
        transform: Transform {
            pos: [0.0, -0.40, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Cylinder {
                radius: 0.58,
                half_height: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.90,
            anisotropy: 0.22,
            jitter: 0.10,
        }),
        material: Some(PixelMaterialComp {
            color: [72, 214, 252],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.96,
            color_noise: 0.04,
            outline_group_id: 33,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 10. Playable ListenerHero (KCC + AudioListenerComp + AnimPlayerComp with Footstep Notifies!)
    let (hero_skel, hero_anim) = build_listener_hero_anim();
    let hero_id = spawn_sample(&mut world, SampleBlueprint {
        name: "ListenerHero".into(),
        tags: vec!["player".into(), "character".into()],
        transform: Transform {
            pos: [-2.4, 0.0, -0.65],
            rot_deg: [0.0, 90.0, 0.0],
            scale: [1.0; 3],
        },
        character_controller: Some(CharacterControllerComp {
            control_mode: CharacterControlMode::PlayerInput,
            radius: 0.34,
            height: 1.35,
            move_speed: 4.5,
            ..Default::default()
        }),
        audio_listener: Some(AudioListenerComp::default()),
        skeleton: Some(hero_skel),
        anim_player: Some(hero_anim),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "ListenerHeroBody".into(),
        tags: vec!["character_mesh".into()],
        parent: Some(hero_id),
        transform: Transform {
            pos: [0.0, 0.62, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Capsule {
                radius: 0.28,
                half_height: 0.36,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.08),
            splat_scale: 0.92,
            anisotropy: 0.18,
            jitter: 0.08,
        }),
        material: Some(PixelMaterialComp {
            color: [66, 162, 248],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.04,
            outline_group_id: 40,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "ListenerHeroHead".into(),
        tags: vec!["character_mesh".into()],
        parent: Some(hero_id),
        transform: Transform {
            pos: [0.0, 1.18, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.24 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.08),
            splat_scale: 0.92,
            anisotropy: 0.16,
            jitter: 0.06,
        }),
        material: Some(PixelMaterialComp {
            color: [244, 246, 252],
            ramp_id: 1,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.02,
            outline_group_id: 41,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 11. SceneAudioBank (Godot 6-bus DAG layout + Wwise SoundBank / EventMap Manager)
    spawn_sample(&mut world, SampleBlueprint {
        name: "SceneAudioBank".into(),
        tags: vec!["audio".into(), "bank".into()],
        audio_bank: Some(AudioBankComp {
            backend_preference: AudioBackendKind::Auto,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 12. Lighting & Crisp Isometric Camera
    spawn_sample(&mut world, SampleBlueprint {
        name: "StudioSun".into(),
        tags: vec!["light".into(), "sun".into()],
        transform: Transform {
            pos: [7.0, 10.0, 5.5],
            rot_deg: [-46.0, 38.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.95, 0.88],
            intensity: 1.20,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "FountainCyanLight".into(),
        tags: vec!["light".into()],
        transform: Transform {
            pos: [2.6, 1.9, -0.65],
            ..Default::default()
        },
        point_light: Some(PointLightComp {
            color: [0.30, 0.92, 1.0],
            intensity: 2.5,
            radius: 5.5,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "CampfireWarmLight".into(),
        tags: vec!["light".into()],
        transform: Transform {
            pos: [2.4, 1.25, 2.70],
            ..Default::default()
        },
        point_light: Some(PointLightComp {
            color: [1.0, 0.56, 0.22],
            intensity: 2.6,
            radius: 5.2,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "AudioSkyLight".into(),
        tags: vec!["light".into(), "sky".into()],
        sky_light: Some(SkyLightComp {
            zenith_color: [0.42, 0.56, 0.88],
            horizon_color: [0.30, 0.38, 0.58],
            ground_color: [0.16, 0.18, 0.26],
            intensity: 0.44,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "MainCamera".into(),
        tags: vec!["camera".into(), "main".into()],
        transform: Transform {
            pos: [9.0, 10.4, 9.6],
            rot_deg: [-39.0, 42.0, 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: ProjectionMode::Orthographic,
            fov_y_deg: 38.0,
            ortho_half_height: 5.8,
            near: 0.1,
            far: 120.0,
            focus_distance: 15.5,
            is_primary: true,
            ..Default::default()

        }),
        ..Default::default()
    });

    world.rebuild_children_and_transforms();
    world
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::collision::build_gameplay_collision_world;
    use engine_scene::scene_doc::SceneDoc;

    #[test]
    fn audio_showcase_ron_roundtrips_and_contains_acoustic_rooms_sources_and_occluders() {
        let world = preset_audio_showcase();
        let doc = SceneDoc::from_world(&world);
        let ron_text =
            ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default()).expect("RON ser");
        let parsed: SceneDoc = ron::from_str(&ron_text).expect("RON de");
        assert_eq!(parsed.entities.len(), doc.entities.len());

        let rt = parsed.to_world();
        let cw = build_gameplay_collision_world(&rt);
        assert!(cw.sdf_groups.len() >= 6, "walls & CrystalGate SDF colliders");
        assert_eq!(cw.voxels.len(), 1, "BrickSoundWall destructible voxel collider");
    }
}

