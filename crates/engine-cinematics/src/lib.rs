//! Pure headless Cinemachine-style Virtual Camera Stack & Multi-Track Nested Level Sequencer (`engine-cinematics`).
//! Strictly L1 headless: zero `wgpu`, `egui`, `mlua`, `engine-ecs`, or `ureq` dependencies.

pub mod camera_rig;
pub mod player;
pub mod sequence;

pub use camera_rig::{
    CameraAimMode, CameraBlendDef, CameraBodyMode, CameraBrainComp, CameraBrainRuntime,
    CameraDebugTelemetry, CameraLensDef, CameraNoiseProfile, CameraWorldInput, ResolvedCameraPose,
    SpringArmConfig, VirtualCameraComp, VirtualCameraSnapshot,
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
    fn virtual_camera_priority_smooth_blend_and_spring_arm_avoidance() {
        let mut transforms = HashMap::new();
        transforms.insert(1, Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))); // Hero
        transforms.insert(2, Mat4::from_translation(Vec3::new(-4.0, 3.0, 6.0))); // Cam A
        transforms.insert(3, Mat4::from_translation(Vec3::new(4.0, 2.5, 4.0))); // Cam B

        let cam_a = VirtualCameraComp {
            priority: 10,
            enabled: true,
            body: CameraBodyMode::FollowTarget {
                target_entity: 1,
                offset: [0.0, 2.0, 6.0],
                damping: [0.0, 0.0, 0.0],
                world_space_offset: true,
            },
            aim: CameraAimMode::LookAtTarget {
                target_entity: 1,
                offset: [0.0, 0.5, 0.0],
                dead_zone: [0.0, 0.0],
                soft_zone: [0.2, 0.2],
                damping: 20.0,
            },
            spring_arm: Some(SpringArmConfig {
                enabled: true,
                probe_radius: 0.25,
                min_dist: 0.8,
                pull_in_speed: 60.0,
                return_speed: 10.0,
            }),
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
        let mut brain = CameraBrainRuntime::default();
        let cfg = CameraBrainComp::default();

        // Simulate wall at distance 2.5m along spring arm -> camera must pull in cleanly!
        let wall_probe = |_o: Vec3, _d: Vec3, _max: f32, _r: f32, _ign: Option<u64>| Some(2.5f32);
        let vcams = vec![(2, "CamA".into(), cam_a.clone()), (3, "CamB".into(), cam_b.clone())];
        let input = CameraWorldInput {
            entity_transforms: &transforms,
            splines: &splines,
            virtual_cameras: &vcams,
            spring_arm_probe: &wall_probe,
        };
        let p0 = brain.step(1.0 / 60.0, &cfg, &input).unwrap();
        assert!(p0.spring_arm_clipped, "SpringArm must detect wall obstacle");
        assert!(
            p0.spring_arm_distance <= 2.35,
            "SpringArm must pull inside wall hit minus probe_radius, got {}",
            p0.spring_arm_distance
        );

        // Enable higher-priority Cam B -> brain must smoothly blend over 0.5s instead of snapping!
        let mut cam_b_on = cam_b;
        cam_b_on.enabled = true;
        let vcams2 = vec![(2, "CamA".into(), cam_a), (3, "CamB".into(), cam_b_on)];
        let no_wall = |_o: Vec3, _d: Vec3, _max: f32, _r: f32, _ign: Option<u64>| None;
        let input2 = CameraWorldInput {
            entity_transforms: &transforms,
            splines: &splines,
            virtual_cameras: &vcams2,
            spring_arm_probe: &no_wall,
        };
        let p_mid = brain.step(0.25, &cfg, &input2).unwrap();
        assert!(brain.is_blending(), "expected smooth blend active at t=0.25/0.5");
        assert!(p_mid.fov_y_deg > 34.0 && p_mid.fov_y_deg < 44.0, "FOV must blend smoothly: {}", p_mid.fov_y_deg);
        assert!(p_mid.roll_deg < -1.0 && p_mid.roll_deg > -5.5, "Roll must blend smoothly: {}", p_mid.roll_deg);

        let p_done = brain.step(0.30, &cfg, &input2).unwrap();
        assert!(!brain.is_blending());
        assert!((p_done.fov_y_deg - 32.0).abs() < 1e-3);
        assert!((p_done.roll_deg - (-6.0)).abs() < 1e-3);

        // Verify OrbitCamera conversion preserves roll_rad!
        let orbit = p_done.to_orbit_camera();
        assert!((orbit.roll_rad.to_degrees() - (-6.0)).abs() < 1e-3);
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
