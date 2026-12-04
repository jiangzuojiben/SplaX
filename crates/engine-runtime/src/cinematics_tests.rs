use crate::cinematics_bridge::SequenceRenderOptions;
use crate::host::EngineHost;
use engine_cinematics::{
    CameraAimMode, CameraBlendDef, CameraBodyMode, CameraBrainComp, CameraLensDef, SequenceAsset,
    SequencerComp, SpringArmConfig, VirtualCameraComp,
};
use engine_curve::{ControlPoint, CurveKind, Easing, Spline3D, SplineComp};
use engine_ecs::components::{DirectionalLightComp, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::SceneDoc;
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_vfs::{ProjectContext, ProjectManifest};
use serde_json::json;
use std::path::PathBuf;

#[test]
fn cinematics_e2e_vcam_blend_spring_arm_nested_sequencer_and_offline_trailer_sheet() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "codeclaw_cinematics_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("sequences")).unwrap();

    // 1. Save external .seq.ron BossIntro preset (with nested SubSequence, CameraCut, Lighting, Audio, VFX, EventMarker!)
    let mut seq_asset = SequenceAsset::preset_boss_intro();
    seq_asset.duration = 2.4;
    let seq_ron = seq_asset.to_ron_pretty().unwrap();
    std::fs::write(tmp_dir.join("sequences/boss_intro.seq.ron"), seq_ron).unwrap();

    // 2. Build Boss Arena scene with:
    //    - SunLight (animated by LightingAndStyleTrack)
    //    - Stone Arena Floor + Pillar Wall (tests SpringArm obstacle avoidance!)
    //    - BossSentinel (animated by nested BossRoarSubSeq!)
    //    - CameraDollySpline (3D spline rail)
    //    - VCam_WideDolly (DollyOnSpline + LookAt BossSentinel)
    //    - VCam_BossClose (Dramatic Dutch-angle close-up with SpringArm anti-clipping + blend_in!)
    //    - CameraBrain + SequencerDirector
    let mut world = GameWorld::new(SceneMeta {
        name: "BossCinematicsArena".into(),
        ..SceneMeta::default()
    });

    world.spawn_blueprint(
        EntityBlueprint {
            name: "SunLight".into(),
            transform: Transform {
                pos: [0.0, 7.0, 0.0],
                rot_deg: [-44.0, 32.0, 0.0],
                scale: [1.0; 3],
            },
            ..Default::default()
        }
        .with_comp(
            "directional_light",
            &DirectionalLightComp {
                color: [1.0, 0.94, 0.86],
                intensity: 2.4,
                cast_shadows: true,
                ..Default::default()
            },
        ),
    );

    world.spawn_blueprint(
        EntityBlueprint {
            name: "ArenaFloor".into(),
            transform: Transform {
                pos: [0.0, -0.25, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [5.5, 0.25, 5.5],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [74, 80, 96],
                roughness: 0.82,
                ..Default::default()
            },
        ),
    );

    // Arena Pillar positioned behind BossSentinel so SpringArm pull-in can be tested cleanly
    world.spawn_blueprint(
        EntityBlueprint {
            name: "SpringArmWall".into(),
            transform: Transform {
                pos: [2.6, 1.4, 2.2],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.55, 1.5, 0.55],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [118, 92, 74],
                roughness: 0.72,
                ..Default::default()
            },
        ),
    );

    let boss_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "BossSentinel".into(),
            transform: Transform {
                pos: [0.0, 0.7, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.48,
                    half_height: 0.65,
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [228, 76, 62],
                metallic: 0.45,
                roughness: 0.35,
                emissive_intensity: 0.85,
                ..Default::default()
            },
        ),
    );

    // Golden Crown Orb orbiting above BossSentinel for clear visual orientation in every frame
    world.spawn_blueprint(
        EntityBlueprint {
            name: "BossCrown".into(),
            transform: Transform {
                pos: [0.0, 1.85, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.28 },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [255, 212, 76],
                metallic: 0.85,
                roughness: 0.2,
                emissive_intensity: 1.5,
                ..Default::default()
            },
        ),
    );

    let mut rail_spline = Spline3D {
        kind: CurveKind::CatmullRom,
        closed: false,
        resolution_per_seg: 16,
        points: vec![
            ControlPoint::at([-4.2, 2.4, 4.8]),
            ControlPoint::at([-1.2, 2.8, 5.6]),
            ControlPoint::at([2.4, 2.2, 4.4]),
        ],
        ..Default::default()
    };
    rail_spline.sanitize();
    let rail_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "CameraRail".into(),
            ..Default::default()
        }
        .with_comp("spline", &SplineComp::from_spline(rail_spline)),
    );

    let _vcam_wide = world.spawn_blueprint(
        EntityBlueprint {
            name: "VCam_WideDolly".into(),
            transform: Transform {
                pos: [-3.8, 2.5, 4.8],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "virtual_camera",
            &VirtualCameraComp {
                priority: 10,
                enabled: true,
                lens: CameraLensDef {
                    fov_y_deg: 46.0,
                    ..Default::default()
                },
                body: CameraBodyMode::DollyOnSpline {
                    spline_entity: rail_id.0,
                    path_t: 0.35,
                    auto_dolly_target: None,
                    damping: 6.0,
                    apply_spline_bank: false,
                },
                aim: CameraAimMode::LookAtTarget {
                    target_entity: boss_id.0,
                    offset: [0.0, 0.45, 0.0],
                    dead_zone: [0.02, 0.02],
                    soft_zone: [0.25, 0.25],
                    damping: 14.0,
                },
                spring_arm: Some(SpringArmConfig::default()),
                blend_in: CameraBlendDef {
                    duration: 0.5,
                    easing: Easing::EaseInOut,
                },
                noise: None,
                player_index: 0,
            },
        ),
    );

    let vcam_close = world.spawn_blueprint(
        EntityBlueprint {
            name: "VCam_BossClose".into(),
            transform: Transform {
                pos: [-1.85, 1.85, 3.25],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "virtual_camera",
            &VirtualCameraComp {
                priority: 15,
                enabled: false,
                lens: CameraLensDef {
                    fov_y_deg: 36.0,
                    roll_deg: -5.0,
                    ..Default::default()
                },
                body: CameraBodyMode::Fixed,
                aim: CameraAimMode::LookAtTarget {
                    target_entity: boss_id.0,
                    offset: [0.0, 0.55, 0.0],
                    dead_zone: [0.0, 0.0],
                    soft_zone: [0.15, 0.15],
                    damping: 18.0,
                },
                spring_arm: None,
                blend_in: CameraBlendDef {
                    duration: 0.75,
                    easing: Easing::EaseInOut,
                },
                noise: None,
                player_index: 0,
            },
        ),
    );

    // Extra virtual camera specifically placed behind `SpringArmWall` to verify live SDF obstacle pull-in!
    let vcam_occluded = world.spawn_blueprint(
        EntityBlueprint {
            name: "VCam_SpringArmProbe".into(),
            transform: Transform {
                pos: [4.6, 1.5, 4.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "virtual_camera",
            &VirtualCameraComp {
                priority: 5,
                enabled: true,
                body: CameraBodyMode::Fixed,
                aim: CameraAimMode::LookAtTarget {
                    target_entity: boss_id.0,
                    offset: [0.0, 0.6, 0.0],
                    dead_zone: [0.0, 0.0],
                    soft_zone: [0.2, 0.2],
                    damping: 20.0,
                },
                spring_arm: Some(SpringArmConfig {
                    enabled: true,
                    probe_radius: 0.25,
                    min_dist: 0.8,
                    pull_in_speed: 45.0,
                    return_speed: 8.0,
                }),
                ..Default::default()
            },
        ),
    );

    let seq_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "BossDirector".into(),
            ..Default::default()
        }
        .with_comp("camera_brain", &CameraBrainComp::default())
        .with_comp(
            "sequencer",
            &SequencerComp {
                sequence_uri: "res://sequences/boss_intro.seq.ron".into(),
                inline_asset: None,
                auto_play: true,
                play_rate: 1.0,
                loop_mode_override: None,
                runtime: Default::default(),
            },
        ),
    );

    let doc = SceneDoc::from_world(&world);
    doc.save_ron(&tmp_dir.join("scenes/boss_arena.ron")).unwrap();
    let mut manifest = ProjectManifest::default();
    manifest.name = "BossCinematicsTest".into();
    manifest.startup_scene = "res://scenes/boss_arena.ron".into();
    manifest.save_ron(&tmp_dir.join("claw.project.ron")).unwrap();

    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        480,
        270,
        project,
        None,
    );

    // 3. Verify OpenRPC endpoints: cam_list, seq_validate, non-destructive Edit seq_scrub, seq_stop
    let cams = host
        .handle_rpc(&gpu.device, &gpu.queue, "engine.cam_list", json!({}))
        .expect("engine.cam_list");
    assert!(cams["cameras"].as_array().unwrap().len() >= 3);

    let val = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.seq_validate",
            json!({ "entity": seq_id.0 }),
        )
        .expect("engine.seq_validate");
    assert_eq!(val["valid"].as_bool(), Some(true));
    assert_eq!(val["max_subsequence_depth"].as_u64(), Some(1));

    // Edit-mode scrub preview must NOT mutate `self.state.world` BossSentinel Y!
    let edit_boss_y_before = host
        .state
        .world
        .hecs_entity(boss_id)
        .and_then(|e| host.state.world.ecs.get::<&Transform>(e).ok().map(|t| t.pos[1]))
        .unwrap();
    let scrub_res = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.seq_scrub",
            json!({ "entity": seq_id.0, "time": 1.95 }),
        )
        .expect("engine.seq_scrub");
    assert_eq!(scrub_res["mode"].as_str(), Some("edit_preview"));
    assert_eq!(scrub_res["impulses_fired"].as_u64(), Some(0));
    let edit_boss_y_after = host
        .state
        .world
        .hecs_entity(boss_id)
        .and_then(|e| host.state.world.ecs.get::<&Transform>(e).ok().map(|t| t.pos[1]))
        .unwrap();
    assert!(
        (edit_boss_y_before - edit_boss_y_after).abs() < 1e-6,
        "Edit scrub must NEVER mutate Edit world state!"
    );
    let _ = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.seq_stop",
            json!({ "entity": seq_id.0 }),
        )
        .expect("engine.seq_stop");

    // 4. Verify live SpringArm obstacle avoidance via `engine.cam_set_active` on `VCam_SpringArmProbe`!
    let sa_res = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.cam_set_active",
            json!({ "entity": vcam_occluded.0 }),
        )
        .expect("engine.cam_set_active occluded");
    assert_eq!(
        sa_res["pose"]["spring_arm_clipped"].as_bool(),
        Some(true),
        "SpringArm behind SpringArmWall must clip cleanly: {sa_res}"
    );
    assert!(
        sa_res["pose"]["spring_arm_distance"].as_f64().unwrap() < 4.5,
        "SpringArm must pull camera in front of wall: {sa_res}"
    );

    // 5. Run full headless offline trailer exporter (`render_sequence_offline`):
    //    8 frames @ 3.33fps (or 12 frames @ 5fps) -> 4x3 Contact Sheet PNG + sequence_manifest.json + synchronized WAV!
    let render_dir = tmp_dir.join("trailer_out");
    let wav_path = render_dir.join("boss_intro.wav");
    let manifest_out = host
        .render_sequence_offline(
            &gpu.device,
            &gpu.queue,
            &SequenceRenderOptions {
                sequencer_entity: Some(seq_id),
                sequence_asset: None,
                out_dir: render_dir.clone(),
                width: 320,
                height: 180,
                fps: 5.0,
                warmup_frames: 1,
                sheet_cols: Some(4),
                audio_wav: Some(wav_path.clone()),
                write_frames: true,
            },
        )
        .expect("render_sequence_offline");

    assert_eq!(manifest_out.frame_count, 12);
    assert!(render_dir.join("sequence_manifest.json").exists());
    assert!(render_dir.join("contact_sheet.png").exists());
    assert!(wav_path.exists());
    let wav_bytes = std::fs::read(&wav_path).unwrap();
    assert!(wav_bytes.len() > 44 && &wav_bytes[0..4] == b"RIFF", "WAV sidecar must be valid RIFF PCM");

    // Verify camera blended from VCam_WideDolly -> VCam_BossClose with Dutch roll & emitted VFX + nested Audio + nested EventMarker!
    let all_events: Vec<_> = manifest_out
        .frames
        .iter()
        .flat_map(|f| f.events.iter())
        .collect();
    assert!(all_events.iter().any(|e| e.kind == "vfx" && e.name == "metal_sparks"), "expected VFX impulse in manifest");
    assert!(all_events.iter().any(|e| e.kind == "audio" && e.name == "Play_Boss_Roar"), "expected nested Audio impulse in manifest");
    assert!(all_events.iter().any(|e| e.kind == "event_marker" && e.name == "boss_roar_peak"), "expected nested EventMarker in manifest");
    let last_frame = manifest_out.frames.last().unwrap();
    assert_eq!(last_frame.active_camera, Some(vcam_close.0));
    assert!(last_frame.roll_deg < -2.0, "expected Dutch roll on VCam_BossClose, got {}", last_frame.roll_deg);

    if let Ok(out_sheet) = std::env::var("CODECLAW_CAPTURE_CINEMATICS_SHEET_PNG") {
        let dst = PathBuf::from(out_sheet);
        if let Some(parent) = dst.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::copy(render_dir.join("contact_sheet.png"), &dst).unwrap();
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
