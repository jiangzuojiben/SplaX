//! Pure headless Cinemachine-style Virtual Camera Stack & Multi-Track Nested Level Sequencer (`engine-cinematics`).
//! Strictly L1 headless: zero `wgpu`, `egui`, `mlua`, `engine-ecs`, or `ureq` dependencies.

pub mod camera_rig;
pub mod player;
pub mod sequence;

pub use camera_rig::{
    CameraAimMode, CameraBlendDef, CameraBodyMode, CameraBrainComp, CameraBrainRuntime,
    CameraDebugTelemetry, CameraLensDef, CameraNoiseProfile, CameraWorldInput, ExternalCameraPose,
    ResolvedCameraPose, VirtualCameraComp, VirtualCameraSnapshot,
};
pub use player::{
    EvaluatedAudioRtpc, EvaluatedCameraCut, EvaluatedLightingStyle, EvaluatedSkeletalAnim,
    EvaluatedTransform, SequenceEvalOutput, SequenceImpulse, evaluate_sequence_scrub,
    step_sequencer,
};
pub use sequence::{
    AudioImpulseEvent, CameraCutSegment, LightingStyleKey, MAX_SUBSEQ_DEPTH, SequenceAsset,
    SequenceEventMarker, SequenceLoopMode, SequenceTrack, SequenceValidationReport,
    SequencerComp, SequencerRuntime, SkeletalAnimSegment, SubSequenceSegment, TrackBinding,
    TransformKey, VfxImpulseEvent,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_curve::Easing;
    use glam::{Mat4, Vec3};
    use std::collections::HashMap;

    #[test]
    fn virtual_camera_priority_smooth_blend_and_external_pose() {
        let mut transforms = HashMap::new();
        transforms.insert(1, Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))); // Hero
        transforms.insert(2, Mat4::from_translation(Vec3::new(-4.0, 3.0, 6.0))); // Cam A
        transforms.insert(3, Mat4::from_translation(Vec3::new(4.0, 2.5, 4.0))); // Cam B

        let cam_a = VirtualCameraComp {
            priority: 10,
            enabled: true,
            body: CameraBodyMode::External,
            aim: CameraAimMode::SameAsTransform,
            ..Default::default()
        };
        let cam_b = VirtualCameraComp {
            priority: 20,
            enabled: false,
            lens: CameraLensDef {
                fov_y_deg: 32.0,
                roll_deg: -6.0,
                ..Default::default()
            },
            blend_in: CameraBlendDef {
                duration: 0.5,
                easing: Easing::EaseInOut,
            },
            ..Default::default()
        };

        let splines = HashMap::new();
        let generations = HashMap::new();
        let mut external_poses = HashMap::new();
        external_poses.insert(
            2,
            ExternalCameraPose {
                eye: [1.0, 3.5, 5.5],
                target: [0.0, 1.2, 0.0],
                fov_y_deg: Some(52.0),
                roll_deg: Some(1.5),
            },
        );
        let mut brain = CameraBrainRuntime::default();
        let cfg = CameraBrainComp::default();

        let vcams = vec![(2, "CamA".into(), cam_a.clone()), (3, "CamB".into(), cam_b.clone())];
        let input = CameraWorldInput {
            entity_transforms: &transforms,
            entity_generations: &generations,
            splines: &splines,
            virtual_cameras: &vcams,
            external_poses: &external_poses,
        };
        let p0 = brain.step(1.0 / 60.0, &cfg, &input).unwrap();
        assert_eq!(p0.eye, [1.0, 3.5, 5.5]);
        assert_eq!(p0.target, [0.0, 1.2, 0.0]);
        assert!((p0.fov_y_deg - 52.0).abs() < 1e-4);
        assert!((p0.roll_deg - 1.5).abs() < 1e-4);
        let telem = brain.last_telemetry.as_ref().expect("telemetry recorded");
        assert_eq!(telem.active_vcam_id, Some(2));
        assert_eq!(telem.active_vcam_name, "CamA");

        // Enable higher-priority Cam B -> brain must smoothly blend over 0.5s instead of snapping!
        let mut cam_b_on = cam_b;
        cam_b_on.enabled = true;
        let vcams2 = vec![(2, "CamA".into(), cam_a), (3, "CamB".into(), cam_b_on)];
        let input2 = CameraWorldInput {
            entity_transforms: &transforms,
            entity_generations: &generations,
            splines: &splines,
            virtual_cameras: &vcams2,
            external_poses: &external_poses,
        };
        let p_mid = brain.step(0.25, &cfg, &input2).unwrap();
        assert!(brain.is_blending(), "expected smooth blend active at t=0.25/0.5");
        assert!(p_mid.fov_y_deg > 34.0 && p_mid.fov_y_deg < 50.0, "FOV must blend smoothly: {}", p_mid.fov_y_deg);
        assert!(p_mid.roll_deg < 1.0 && p_mid.roll_deg > -5.5, "Roll must blend smoothly: {}", p_mid.roll_deg);

        let p_done = brain.step(0.30, &cfg, &input2).unwrap();
        assert!(!brain.is_blending());
        assert!((p_done.fov_y_deg - 32.0).abs() < 1e-3);
        assert!((p_done.roll_deg - (-6.0)).abs() < 1e-3);

        // Verify OrbitCamera conversion preserves roll_rad!
        let orbit = p_done.to_orbit_camera();
        assert!((orbit.roll_rad.to_degrees() - (-6.0)).abs() < 1e-3);
    }

    #[test]
    fn target_despawn_and_generation_reuse_safety_and_legacy_spring_arm_serde() {
        // 1. Legacy JSON/RON containing removed `spring_arm` field must still deserialize cleanly!
        let legacy_json = r#"{
            "priority": 12,
            "enabled": true,
            "body": { "FollowTarget": { "target_entity": 7, "offset": [0.0, 2.0, 4.0] } },
            "aim": { "LookAtTarget": { "target_entity": 7, "offset": [0.0, 1.0, 0.0] } },
            "spring_arm": { "enabled": true, "probe_radius": 0.25, "min_dist": 0.8 }
        }"#;
        let parsed: VirtualCameraComp =
            serde_json::from_str(legacy_json).expect("legacy spring_arm JSON must still deserialize");
        assert_eq!(parsed.priority, 12);

        // 2. Despawning target_entity must freeze last valid pose rather than teleporting to world origin!
        let mut transforms = HashMap::new();
        transforms.insert(10, Mat4::from_translation(Vec3::new(20.0, 2.0, 30.0)));
        transforms.insert(100, Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0)));
        let mut generations = HashMap::new();
        generations.insert(10, 1);

        let vcam = VirtualCameraComp {
            body: CameraBodyMode::FollowTarget {
                target_entity: 10,
                offset: [0.0, 3.0, 6.0],
                damping: [4.0, 4.0, 4.0],
                world_space_offset: true,
            },
            aim: CameraAimMode::LookAtTarget {
                target_entity: 10,
                offset: [0.0, 1.0, 0.0],
                dead_zone: [0.0, 0.0],
                soft_zone: [0.2, 0.2],
                damping: 8.0,
            },
            ..Default::default()
        };
        let splines = HashMap::new();
        let ext = HashMap::new();
        let vcams = vec![(100, "FollowCam".into(), vcam)];
        let mut brain = CameraBrainRuntime::default();
        let cfg = CameraBrainComp::default();

        let p1 = brain
            .step(
                1.0 / 60.0,
                &cfg,
                &CameraWorldInput {
                    entity_transforms: &transforms,
                    entity_generations: &generations,
                    splines: &splines,
                    virtual_cameras: &vcams,
                    external_poses: &ext,
                },
            )
            .unwrap();
        assert!((p1.eye[0] - 20.0).abs() < 1e-3);
        assert!((p1.target[2] - 30.0).abs() < 1e-3);

        // Despawn entity 10 -> eye & target stay frozen near (20, *, 30), NOT origin (0, 0, 0)
        transforms.remove(&10);
        generations.remove(&10);
        let p2 = brain
            .step(
                1.0 / 60.0,
                &cfg,
                &CameraWorldInput {
                    entity_transforms: &transforms,
                    entity_generations: &generations,
                    splines: &splines,
                    virtual_cameras: &vcams,
                    external_poses: &ext,
                },
            )
            .unwrap();
        assert!((p2.eye[0] - 20.0).abs() < 1e-3, "despawned target must not jump eye to origin: {:?}", p2.eye);
        assert!((p2.target[2] - 30.0).abs() < 1e-3, "despawned target must not jump target to origin: {:?}", p2.target);

        // Entity ID 10 reused with a new generation at (-50, 1, -40) -> damping resets immediately (no smear)
        transforms.insert(10, Mat4::from_translation(Vec3::new(-50.0, 1.0, -40.0)));
        generations.insert(10, 2);
        let p3 = brain
            .step(
                1.0 / 60.0,
                &cfg,
                &CameraWorldInput {
                    entity_transforms: &transforms,
                    entity_generations: &generations,
                    splines: &splines,
                    virtual_cameras: &vcams,
                    external_poses: &ext,
                },
            )
            .unwrap();
        assert!((p3.eye[0] - (-50.0)).abs() < 1e-3, "reused ID generation must snap without stale damping: {:?}", p3.eye);
        assert!((p3.target[2] - (-40.0)).abs() < 1e-3);
    }

    #[test]
    fn sequencer_ron_roundtrip_nested_impulses_silent_scrub_and_cycle_detection() {
        let preset = SequenceAsset::preset_boss_intro();
        let ron_str = preset.to_ron_pretty().unwrap();
        let decoded = SequenceAsset::from_ron(&ron_str).unwrap();
        assert_eq!(preset.name, decoded.name);
        assert_eq!(preset.tracks.len(), decoded.tracks.len());

        // Validate clean preset (depth 1 nested sub-sequence)
        let rep = decoded.validate("res://sequences/boss_intro.seq.ron", &|_| None);
        assert!(rep.valid, "preset must validate cleanly: {:?}", rep.errors);
        assert_eq!(rep.max_subsequence_depth, 1);

        // Validate cyclic sub-sequence detection!
        let cyclic = SequenceAsset {
            name: "CycleA".into(),
            duration: 2.0,
            tracks: vec![SequenceTrack::SubSequence {
                name: "LoopBack".into(),
                segments: vec![SubSequenceSegment {
                    start: 0.0,
                    end: 2.0,
                    sequence_uri: "res://seq/a.seq.ron".into(),
                    inline_sequence: None,
                    start_offset: 0.0,
                    time_scale: 1.0,
                    loop_sub: false,
                }],
            }],
            ..Default::default()
        };
        let cyc_rep = cyclic.validate("res://seq/a.seq.ron", &|_| Some(cyclic.clone()));
        assert!(!cyc_rep.valid, "cyclic sub-sequence must be rejected");
        assert!(cyc_rep.errors.iter().any(|e| e.contains("Cyclic")));

        // Scrub evaluation must evaluate pure State tracks WITHOUT firing any Impulse tracks!
        let scrub_out = evaluate_sequence_scrub(&decoded, "boss_intro", 1.75, &|_| None);
        assert!(scrub_out.camera_cut.is_some());
        assert!(!scrub_out.transforms.is_empty(), "nested sub-sequence transform must evaluate at t=1.75");
        assert!(scrub_out.impulses.is_empty(), "scrub must NEVER fire impulses");

        // Forward playback must fire VFX, nested Audio, and nested Contact EventMarker exactly once!
        let mut comp = SequencerComp {
            sequence_uri: "boss_intro".into(),
            inline_asset: Some(decoded.clone()),
            auto_play: true,
            ..Default::default()
        };
        comp.runtime.playing = true;
        let mut vfx_hits = 0;
        let mut audio_hits = 0;
        let mut marker_hits = 0;
        for _ in 0..100 {
            let out = step_sequencer(&mut comp, &decoded, 0.035, &|_| None);
            for imp in out.impulses {
                match imp {
                    SequenceImpulse::Vfx { .. } => vfx_hits += 1,
                    SequenceImpulse::Audio { .. } => audio_hits += 1,
                    SequenceImpulse::EventMarker { .. } => marker_hits += 1,
                }
            }
        }
        assert_eq!(vfx_hits, 1, "Vfx impulse must fire exactly once");
        assert_eq!(audio_hits, 1, "Nested Audio impulse must fire exactly once");
        assert_eq!(marker_hits, 1, "Nested EventMarker impulse must fire exactly once");
        assert!(comp.runtime.completed);
    }
}
