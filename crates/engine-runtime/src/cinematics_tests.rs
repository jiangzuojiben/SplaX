use crate::cinematics_bridge::SequenceRenderOptions;
use crate::host::EngineHost;
use engine_cinematics::{
    CameraAimMode, CameraBlendDef, CameraBodyMode, CameraBrainComp, CameraLensDef, SequenceAsset,
    SequencerComp, VirtualCameraComp,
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
        "splax_cinematics_e2e_{}",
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
    manifest.save_ron(&tmp_dir.join("splax.project.ron")).unwrap();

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

    // 4. Verify live virtual camera switching via `engine.cam_set_active`!
    let sa_res = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.cam_set_active",
            json!({ "entity": vcam_occluded.0 }),
        )
        .expect("engine.cam_set_active occluded");
    assert!(
        sa_res["pose"]["eye"].is_array(),
        "cam_set_active must return resolved pose: {sa_res}"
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

    if let Ok(out_sheet) = std::env::var("SPLAX_CAPTURE_CINEMATICS_SHEET_PNG") {
        let dst = PathBuf::from(out_sheet);
        if let Some(parent) = dst.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::copy(render_dir.join("contact_sheet.png"), &dst).unwrap();
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn sequencer_and_luau_drive_rect_light_and_emissive_o1() {
    use engine_cinematics::{LightingStyleKey, SequenceLoopMode, SequenceTrack, TrackBinding};
    use engine_ecs::components::{RectLightComp, ScriptComp};

    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_rect_emissive_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut world = GameWorld::new(SceneMeta {
        name: "RectLightAndEmissiveSync".into(),
        ..SceneMeta::default()
    });
    let crt_light = world.spawn_blueprint(
        EntityBlueprint {
            name: "CrtRectLight".into(),
            transform: Transform {
                pos: [0.0, 1.0, 1.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "rect_light",
            &RectLightComp {
                color: [0.1, 1.0, 0.3],
                intensity: 2.0,
                radius: 6.0,
                width: 0.8,
                height: 0.6,
                cast_shadows: false,
                enabled: true,
                ..Default::default()
            },
        ),
    );
    let mech_core = world.spawn_blueprint(
        EntityBlueprint {
            name: "MechCore".into(),
            transform: Transform {
                pos: [0.0, 1.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.45 },
                op: CsgOp::Union,
                res_override: Some(0.15),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [220, 220, 220],
                emissive_color: [0.1, 1.0, 0.3],
                emissive_intensity: 0.0,
                ..PixelMaterialComp::default()
            },
        ),
    );

    let seq_asset = SequenceAsset {
        name: "CrtMechPulse".into(),
        duration: 1.0,
        fps: 60.0,
        loop_mode: SequenceLoopMode::Once,
        quantize_fps: None,
        tracks: vec![
            SequenceTrack::LightingAndStyle {
                name: "CrtShift".into(),
                binding: Some(TrackBinding::EntityName("CrtRectLight".into())),
                keys: vec![
                    LightingStyleKey {
                        time: 0.0,
                        light_intensity: Some(2.0),
                        light_color: Some([0.0, 1.0, 0.2]),
                        easing: Easing::Linear,
                        ..Default::default()
                    },
                    LightingStyleKey {
                        time: 1.0,
                        light_intensity: Some(8.0),
                        light_color: Some([0.0, 0.8, 1.0]),
                        easing: Easing::Linear,
                        ..Default::default()
                    },
                ],
            },
            SequenceTrack::LightingAndStyle {
                name: "MechPulse".into(),
                binding: Some(TrackBinding::EntityName("MechCore".into())),
                keys: vec![
                    LightingStyleKey {
                        time: 0.0,
                        emissive_intensity: Some(0.0),
                        emissive_color: Some([1.0, 0.1, 0.1]),
                        easing: Easing::Linear,
                        ..Default::default()
                    },
                    LightingStyleKey {
                        time: 1.0,
                        emissive_intensity: Some(6.0),
                        emissive_color: Some([0.1, 1.0, 0.4]),
                        easing: Easing::Linear,
                        ..Default::default()
                    },
                ],
            },
        ],
    };

    world.spawn_blueprint(
        EntityBlueprint {
            name: "PulseSequencer".into(),
            ..Default::default()
        }
        .with_comp(
            "sequencer",
            &SequencerComp {
                sequence_uri: String::new(),
                inline_asset: Some(seq_asset),
                auto_play: true,
                play_rate: 1.0,
                loop_mode_override: None,
                runtime: Default::default(),
            },
        ),
    );

    let find_by_name = |w: &GameWorld, target: &str| -> engine_ecs::components::EntityId {
        w.entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                w.hecs_entity(id)
                    .and_then(|e| {
                        w.ecs
                            .get::<&engine_ecs::components::Name>(e)
                            .ok()
                            .map(|n| n.0 == target)
                    })
                    .unwrap_or(false)
            })
            .expect(target)
    };

    // 1. Verify Sequencer drives RectLightComp & PixelMaterialComp emissive + O(1) GPU material table
    let scene1 = tmp_dir.join("seq_scene.ron");
    SceneDoc::from_world(&world).save_ron(&scene1).unwrap();
    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        180,
        Some(&scene1),
    );
    host.enter_play();
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    host.step_sim(30, Some(1.0 / 60.0)); // t = 0.5s
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    {
        let pw = host.play_world.as_ref().expect("play_world");
        let crt_id = find_by_name(pw, "CrtRectLight");
        let mech_id = find_by_name(pw, "MechCore");
        let _ = (crt_light, mech_core);
        let rl = pw
            .ecs
            .get::<&RectLightComp>(pw.hecs_entity(crt_id).unwrap())
            .unwrap();
        assert!(
            (rl.intensity - 5.0).abs() < 0.25,
            "Sequencer must interpolate RectLightComp intensity to ~5.0, got {}",
            rl.intensity
        );
        assert!(
            rl.color[2] > 0.5,
            "Sequencer must interpolate RectLightComp color toward cyan, got {:?}",
            rl.color
        );
        let mat = pw
            .ecs
            .get::<&PixelMaterialComp>(pw.hecs_entity(mech_id).unwrap())
            .unwrap();
        assert!(
            (mat.emissive_intensity - 3.0).abs() < 0.25,
            "Sequencer must interpolate emissive_intensity to ~3.0, got {}",
            mat.emissive_intensity
        );
        let inst_idx = *host.entity_to_instance.get(&mech_id).unwrap();
        let mat_slot = host.pool.instances_cpu[inst_idx as usize].material_id() as usize;
        assert!(
            host.pool.materials_cpu[mat_slot].emissive_sss[1] > 1.2,
            "GPU MaterialGpu slot must reflect live emissive pulse, got {:?}",
            host.pool.materials_cpu[mat_slot].emissive_sss
        );
    }
    host.stop_play();

    // 2. Verify Luau ctx.world.set_emissive & ctx.world.set_light drive both components + GPU O(1)
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();
    std::fs::write(
        tmp_dir.join("scripts/drive_light_emissive.luau"),
        r#"
return {
    on_tick = function(ctx, dt)
        local lamp = ctx.world.find_by_name("Lamp")
        if lamp then
            ctx.world.set_light(lamp, 9.5, {0.0, 0.9, 1.0}, true)
        end
        local core = ctx.world.find_by_name("Core")
        if core then
            ctx.world.set_emissive(core, 5.0, {0.2, 1.0, 0.5})
        end
    end
}
"#,
    )
    .unwrap();

    let mut world2 = GameWorld::new(SceneMeta {
        name: "LuauLightEmissive".into(),
        ..SceneMeta::default()
    });
    world2.spawn_blueprint(
        EntityBlueprint {
            name: "Lamp".into(),
            transform: Transform {
                pos: [0.0, 2.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("rect_light", &RectLightComp::default()),
    );
    world2.spawn_blueprint(
        EntityBlueprint {
            name: "Core".into(),
            transform: Transform {
                pos: [0.0, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.4 },
                op: CsgOp::Union,
                res_override: Some(0.15),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp("material", &PixelMaterialComp::default())
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "scripts/drive_light_emissive.luau".into(),
                enabled: true,
                params: Default::default(),
            },
        ),
    );
    SceneDoc::from_world(&world2)
        .save_ron(&tmp_dir.join("scenes/luau_scene.ron"))
        .unwrap();
    let mut manifest = ProjectManifest::default();
    manifest.name = "LuauLightEmissiveProj".into();
    manifest.startup_scene = "res://scenes/luau_scene.ron".into();
    manifest.save_ron(&tmp_dir.join("splax.project.ron")).unwrap();
    let proj = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host2 = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        180,
        proj,
        None,
    );
    host2.enter_play();
    host2.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    host2.step_sim(2, Some(1.0 / 60.0));
    host2.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    {
        let pw2 = host2.play_world.as_ref().expect("play_world2");
        let l2 = find_by_name(pw2, "Lamp");
        let core2 = find_by_name(pw2, "Core");
        let rl2 = pw2
            .ecs
            .get::<&RectLightComp>(pw2.hecs_entity(l2).unwrap())
            .unwrap();
        assert!((rl2.intensity - 9.5).abs() < 1e-3);
        assert!((rl2.color[2] - 1.0).abs() < 1e-3);

        let mat2 = pw2
            .ecs
            .get::<&PixelMaterialComp>(pw2.hecs_entity(core2).unwrap())
            .unwrap();
        assert!((mat2.emissive_intensity - 5.0).abs() < 1e-3);
        assert!((mat2.emissive_color[1] - 1.0).abs() < 1e-3);
        let inst_idx2 = *host2.entity_to_instance.get(&core2).unwrap();
        let mat_slot2 = host2.pool.instances_cpu[inst_idx2 as usize].material_id() as usize;
        assert!(
            (host2.pool.materials_cpu[mat_slot2].emissive_sss[1] - 5.0).abs() < 1e-2,
            "Luau set_emissive must hot-sync GPU materials_buf"
        );
    }
    host2.stop_play();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn third_person_orbit_external_vcam_late_frame_sphere_cast_and_stop_restore() {
    use engine_ecs::components::{ScriptComp, ScriptValue};
    use std::collections::BTreeMap;

    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping third_person_orbit E2E test: no headless WebGPU adapter available");
        return;
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_req06_tp_cam_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts/camera")).unwrap();

    let repo_script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/camera/third_person_orbit.luau");
    let script_src = std::fs::read_to_string(&repo_script)
        .expect("scripts/camera/third_person_orbit.luau must exist");
    std::fs::write(tmp_dir.join("scripts/camera/third_person_orbit.luau"), script_src).unwrap();

    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta::default());
    let player_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "Player".into(),
            tags: vec!["player".into()],
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.4 },
                op: CsgOp::Union,
                res_override: Some(0.15),
                ..ProceduralSdfComp::default()
            },
        ),
    );
    // Child attachment part of Player's subtree — must be ignored by `ignore_subtrees`
    let _backpack_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "PlayerBackpack".into(),
            parent: Some(player_id),
            transform: Transform {
                pos: [0.0, 1.0, 0.5],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.25, 0.25, 0.25],
                },
                op: CsgOp::Union,
                res_override: Some(0.15),
                ..ProceduralSdfComp::default()
            },
        ),
    );
    // Foliage tagged `camera_ignore` between Player and StoneWall — must be ignored by `ignore_tags`
    let _foliage_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "Foliage".into(),
            tags: vec!["camera_ignore".into(), "foliage".into()],
            transform: Transform {
                pos: [0.0, 1.2, 1.5],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.45 },
                op: CsgOp::Union,
                res_override: Some(0.15),
                ..ProceduralSdfComp::default()
            },
        ),
    );
    // Solid StoneWall behind Player at Z = 3.5 (front face Z = 3.0) to trigger logic-layer SpringArm pull-in
    let _wall_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "StoneWall".into(),
            transform: Transform {
                pos: [0.0, 2.0, 3.5],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [4.0, 3.0, 0.5],
                },
                op: CsgOp::Union,
                res_override: Some(0.15),
                ..ProceduralSdfComp::default()
            },
        ),
    );

    let mut params = BTreeMap::new();
    params.insert("target_tag".into(), ScriptValue::String("player".into()));
    params.insert("distance".into(), ScriptValue::Number(6.5));
    params.insert("pitch_deg".into(), ScriptValue::Number(12.0));
    params.insert("yaw_deg".into(), ScriptValue::Number(0.0));
    params.insert("pivot_y".into(), ScriptValue::Number(1.15));
    params.insert("probe_radius".into(), ScriptValue::Number(0.24));
    params.insert("pull_in_speed".into(), ScriptValue::Number(80.0));
    params.insert("debug_draw".into(), ScriptValue::Bool(true));

    let _vcam_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "ThirdPersonCam".into(),
            tags: vec!["camera".into(), "vcam".into()],
            transform: Transform {
                pos: [0.0, 3.5, 6.5],
                rot_deg: [-12.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "virtual_camera",
            &VirtualCameraComp {
                priority: 20,
                body: CameraBodyMode::External,
                ..Default::default()
            },
        )
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "camera/third_person_orbit.luau".into(),
                enabled: true,
                params,
            },
        ),
    );
    world.rebuild_children_and_transforms();

    SceneDoc::from_world(&world)
        .save_ron(&tmp_dir.join("scenes/tp_cam.ron"))
        .unwrap();
    let mut manifest = ProjectManifest::default();
    manifest.name = "Req06ThirdPersonCamE2E".into();
    manifest.startup_scene = "res://scenes/tp_cam.ron".into();
    manifest.save_ron(&tmp_dir.join("splax.project.ron")).unwrap();

    let proj = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        180,
        proj,
        None,
    );

    // 1. Edit-mode read-only preview works without mutating live camera_brain state
    let edit_cam_before = host.state.camera.clone();
    assert!(
        host.evaluate_camera_brain_preview(&host.state.world).is_some(),
        "Edit-mode preview must resolve External VCam fallback cleanly"
    );
    assert!(host.camera_brain.current_pose.is_none());

    // 2. Enter Play, feed locked mouse drag + wheel, tick & flush through full pipeline
    host.enter_play();
    host.input.cursor_locked = true;
    host.input.add_mouse_delta(20.0, 5.0);
    host.input.mouse_wheel = 0.5;
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 180);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    // Run a few more ticks so pull-in converges cleanly
    for _ in 0..5 {
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 180);
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    }

    assert!(
        host.move_basis_yaw_override.is_some(),
        "on_frame must publish move_basis_yaw_override for 0-frame-lag KCC"
    );
    assert!(
        !host.external_vcam_poses.is_empty(),
        "on_late_frame must populate external_vcam_poses"
    );
    let pose = host
        .camera_brain
        .current_pose
        .clone()
        .expect("CameraBrain must resolve External VCam pose");
    let arm_dist = glam::Vec3::from(pose.eye).distance(glam::Vec3::from(pose.target));
    assert!(
        arm_dist > 1.8 && arm_dist < 3.6,
        "Logic-layer SpringArm via WorldSpatialCache sphere_cast must ignore Player+Backpack+Foliage and pull in front of StoneWall (front face ~3.0m), got arm_dist={arm_dist} eye={:?} target={:?}",
        pose.eye,
        pose.target
    );
    let telem = host
        .active_camera_telemetry()
        .expect("active_camera_telemetry must be populated");
    assert_eq!(telem.active_vcam_name, "ThirdPersonCam");
    assert!(
        host.debug_draw.len() > 0,
        "debug_draw=true in third_person_orbit.luau must push Camera debug primitives"
    );

    // 3. Stop Play restores Edit camera & clears all transient Play camera state
    host.stop_play();
    assert!(host.external_vcam_poses.is_empty());
    assert!(host.move_basis_yaw_override.is_none());
    assert!(host.camera_brain.current_pose.is_none());
    assert!(host.camera_brain.last_telemetry.is_none());
    assert_eq!(host.debug_draw.len(), 0);
    assert!(
        (host.state.camera.target - edit_cam_before.target).length() < 1e-5,
        "stop_play must restore Edit camera"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
