pub mod blend;
pub mod clip;
pub mod ik;
pub mod machine;
pub mod player;
pub mod skeleton;
pub mod spring;

pub use blend::{BoneMask, LayerBlendMode, MotionLayer, blend_poses};
pub use clip::{
    AnimClip, AnimNotifyEvent, AnimNotifyKind, BoneTrack, Easing, Keyframe, quantize_clip_time,
};
pub use ik::{AimConstraint, TwoBoneIkTarget, solve_aim_constraint, solve_two_bone_ik};
pub use machine::{
    ActiveCrossfade, AnimParamValue, AnimState, AnimStateMachine, AnimTransition, CompareOp,
    TransitionCondition,
};
pub use player::{AnimInspectSnapshot, AnimPlayerComp, AnimTickOutput, LayerSnapshot};
pub use skeleton::{
    BoneDef, BonePose, BonePoseOverride, BoneSocketComp, PoseOverrideMode, SkeletonComp,
    SkeletonRig, SkinMode, SocketDef, WeightZone, euler_deg_to_quat, quat_to_euler_deg,
};
pub use spring::{SpringBoneParams, SpringBoneRuntime, SquashStretchFx, step_spring_bones};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, Vec3};
    use std::collections::BTreeMap;

    fn sample_humanoid_rig() -> SkeletonRig {
        SkeletonRig {
            name: "TestKnight".into(),
            bones: vec![
                BoneDef {
                    name: "Pelvis".into(),
                    parent: None,
                    rest_pos: [0.0, 0.8, 0.0],
                    ..Default::default()
                },
                BoneDef {
                    name: "Torso".into(),
                    parent: Some(0),
                    rest_pos: [0.0, 0.4, 0.0],
                    ..Default::default()
                },
                BoneDef {
                    name: "RightArm".into(),
                    parent: Some(1),
                    rest_pos: [0.35, 0.25, 0.0],
                    ..Default::default()
                },
                BoneDef {
                    name: "RightForearm".into(),
                    parent: Some(2),
                    rest_pos: [0.0, -0.35, 0.0],
                    ..Default::default()
                },
                BoneDef {
                    name: "RightHand".into(),
                    parent: Some(3),
                    rest_pos: [0.0, -0.30, 0.0],
                    ..Default::default()
                },
                BoneDef {
                    name: "Cape".into(),
                    parent: Some(1),
                    rest_pos: [0.0, 0.2, -0.2],
                    spring: Some(SpringBoneParams {
                        stiffness: 90.0,
                        damping: 10.0,
                        gravity_weight: 0.4,
                        max_angle_deg: 45.0,
                        tip_length: 0.5,
                    }),
                    ..Default::default()
                },
            ],
            sockets: vec![SocketDef {
                name: "WeaponSocket".into(),
                bone_name: "RightHand".into(),
                local_pos: [0.0, -0.1, 0.15],
                local_rot_deg: [0.0; 3],
                local_scale: [1.0; 3],
            }],
            weight_zones: vec![
                WeightZone {
                    bone_name: "Pelvis".into(),
                    p0: [0.0, 0.6, 0.0],
                    p1: [0.0, 0.9, 0.0],
                    radius: 0.25,
                    falloff: 0.3,
                    weight: 1.0,
                },
                WeightZone {
                    bone_name: "Torso".into(),
                    p0: [0.0, 1.0, 0.0],
                    p1: [0.0, 1.45, 0.0],
                    radius: 0.28,
                    falloff: 0.3,
                    weight: 1.0,
                },
            ],
        }
    }

    #[test]
    fn quaternion_shortest_path_and_stepped_pixel_fps_quantization() {
        let rig = sample_humanoid_rig();
        let clip = AnimClip {
            name: "TurnAndMove".into(),
            duration: 1.0,
            looping: true,
            quantize_fps: Some(10.0), // 0.1s steps
            tracks: vec![
                BoneTrack {
                    bone_name: "Pelvis".into(),
                    keyframes: vec![
                        Keyframe::pos(0.0, [0.0, 0.8, 0.0], Easing::Linear),
                        Keyframe::pos(1.0, [1.0, 0.8, 0.0], Easing::Linear),
                    ],
                },
                BoneTrack {
                    bone_name: "Torso".into(),
                    keyframes: vec![
                        // 170° -> -170° must interpolate shortest path across 180° (20° arc, not 340°!)
                        Keyframe::rot(0.0, [0.0, 170.0, 0.0], Easing::Linear),
                        Keyframe::rot(1.0, [0.0, -170.0, 0.0], Easing::Linear),
                    ],
                },
            ],
            notifies: vec![],
        };

        // At t = 0.54s with 10fps quantization: quantized time = 0.5s!
        let p_a = clip.sample_pose(&rig, 0.54, None, true);
        let p_b = clip.sample_pose(&rig, 0.59, None, true);
        // Smooth root motion -> Pelvis x differs between 0.54 and 0.59
        assert!((p_a[0].pos.x - 0.54).abs() < 1e-4);
        assert!((p_b[0].pos.x - 0.59).abs() < 1e-4);
        // Stepped limb rotation -> Torso rotation identical across [0.50, 0.60)
        assert!(p_a[1].rot.abs_diff_eq(p_b[1].rot, 1e-5));
        // Shortest path at t=0.5s -> yaw = 180° (z-axis flipped to -Z, NOT 0° +Z!)
        let fwd = p_a[1].rot * Vec3::Z;
        assert!(fwd.z < -0.95, "Expected shortest path through 180 deg, got fwd={fwd:?}");
    }

    #[test]
    fn motion_layer_upper_body_mask_and_state_machine_notifies_wrap_cleanly() {
        let rig = sample_humanoid_rig();
        let mut skel = SkeletonComp {
            rig: rig.clone(),
            ..Default::default()
        };
        let walk_clip = AnimClip {
            name: "Walk".into(),
            duration: 0.5,
            looping: true,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "Pelvis".into(),
                keyframes: vec![
                    Keyframe::pos(0.0, [0.0, 0.8, 0.0], Easing::Linear),
                    Keyframe::pos(0.25, [0.0, 0.9, 0.0], Easing::Linear),
                    Keyframe::pos(0.5, [0.0, 0.8, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![
                AnimNotifyEvent {
                    time: 0.0,
                    tag: "Cue.Footstep.L".into(),
                    kind: AnimNotifyKind::GameplayCue,
                    magnitude: 1.0,
                    payload: serde_json::Value::Null,
                },
                AnimNotifyEvent {
                    time: 0.45,
                    tag: "Cue.Footstep.R".into(),
                    kind: AnimNotifyKind::GameplayCue,
                    magnitude: 1.0,
                    payload: serde_json::Value::Null,
                },
            ],
        };
        let attack_clip = AnimClip {
            name: "Attack_Swing".into(),
            duration: 0.4,
            looping: false,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "RightArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [-90.0, 0.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.4, [45.0, 0.0, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![AnimNotifyEvent {
                time: 0.2,
                tag: "Notify.Melee.Hit".into(),
                kind: AnimNotifyKind::GameplayEvent,
                magnitude: 30.0,
                payload: serde_json::json!({ "ability": "Swing" }),
            }],
        };

        let mut player = AnimPlayerComp {
            quantize_fps: None,
            clips: vec![walk_clip, attack_clip],
            state_machine: Some(AnimStateMachine {
                entry_state: "Walk".into(),
                states: vec![AnimState {
                    name: "Walk".into(),
                    clip_name: "Walk".into(),
                    speed: 1.0,
                    looping: Some(true),
                }],
                transitions: vec![],
                initial_params: BTreeMap::new(),
            }),
            ..Default::default()
        };

        // Trigger upper-body masked Attack_Swing layer while Walk runs underneath!
        player
            .play_layer(
                "upper",
                "Attack_Swing",
                Some(BoneMask::from_roots(["RightArm"])),
                Some(LayerBlendMode::Override),
                0.0,
                0.05,
                false,
            )
            .unwrap();

        let mut tags_fired = Vec::new();
        for _ in 0..12 {
            // 12 * 0.05s = 0.60s (wraps Walk once at 0.50s and finishes Attack_Swing at 0.40s!)
            let out = player.evaluate_tick(&mut skel, Mat4::IDENTITY, 0.05);
            for n in out.fired_notifies {
                tags_fired.push(n.tag);
            }
        }
        assert_eq!(
            tags_fired.iter().filter(|t| t.as_str() == "Cue.Footstep.L").count(),
            2,
            "t=0.0 Footstep.L must fire at start AND once on loop wrap: {tags_fired:?}"
        );
        assert_eq!(
            tags_fired.iter().filter(|t| t.as_str() == "Cue.Footstep.R").count(),
            1
        );
        assert_eq!(
            tags_fired.iter().filter(|t| t.as_str() == "Notify.Melee.Hit").count(),
            1
        );
        // Socket resolution must succeed cleanly
        assert!(
            skel.rig
                .resolve_bone_or_socket_world("WeaponSocket", &skel.world_bones)
                .is_some()
        );
    }

    #[test]
    fn two_bone_ik_reaches_target_and_handles_degenerate_overextension_without_nan() {
        let rig = sample_humanoid_rig();
        let mut poses = rig.rest_poses();
        let target = Vec3::new(0.45, 1.05, 0.35);
        let ik = TwoBoneIkTarget {
            name: "RightHandReach".into(),
            root_bone: "RightArm".into(),
            mid_bone: "RightForearm".into(),
            end_bone: "RightHand".into(),
            target_world: target.to_array(),
            pole_world: Some([0.4, 1.1, -0.5]),
            weight: 1.0,
            enabled: true,
        };
        solve_two_bone_ik(&rig, &mut poses, Mat4::IDENTITY, &ik);
        let models = rig.compute_model_matrices(&poses);
        let hand_pos = models[4].transform_point3(Vec3::ZERO);
        assert!(
            hand_pos.distance(target) < 0.05,
            "Two-bone IK hand must reach target closely: hand={hand_pos:?}, target={target:?}"
        );

        // Extreme over-extension + NaN pole must remain finite
        let far_ik = TwoBoneIkTarget {
            target_world: [100.0, 200.0, -50.0],
            pole_world: Some([f32::NAN, 0.0, 0.0]),
            ..ik
        };
        solve_two_bone_ik(&rig, &mut poses, Mat4::IDENTITY, &far_ik);
        for p in &poses {
            assert!(p.pos.is_finite() && p.rot.is_finite() && p.scale.is_finite());
        }
    }

    #[test]
    fn spring_bone_and_weight_zones_and_serde_strip_runtime_state() {
        let rig = sample_humanoid_rig();
        // Verify WeightZone normalization
        let (idx, w) = rig.compute_skin_weights_for_point(Vec3::new(0.0, 0.95, 0.0));
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "Skin weights must sum to 1.0, got {sum} ({idx:?}, {w:?})");
        assert!(w[0] > 0.1 && w[1] > 0.1, "Overlap between Pelvis & Torso zones should blend cleanly");

        // Verify second-order spring remains stable even under sudden teleport + large dt = 0.1s
        let mut skel = SkeletonComp {
            rig,
            ..Default::default()
        };
        let mut player = AnimPlayerComp::default();
        player.trigger_squash_stretch(0.65, 0.25);
        for step in 0..10 {
            let root = Mat4::from_translation(Vec3::new(step as f32 * 0.4, 0.0, 0.0));
            player.evaluate_tick(&mut skel, root, 0.1);
        }
        for m in &skel.world_bones {
            assert!(m.is_finite(), "World bone matrix must stay finite under large dt spring");
        }

        // Verify serde strips transient runtime fields
        let json = serde_json::to_string(&skel).unwrap();
        let restored: SkeletonComp = serde_json::from_str(&json).unwrap();
        assert!(!restored.runtime_initialized);
        assert!(restored.world_bones.is_empty());
    }

    #[test]
    fn adversarial_spring_ik_nan_and_sheared_transforms_never_panic_or_produce_nan() {
        let rig = sample_humanoid_rig();

        // 1. SpringBone under sheared, zero-scale, and negative-determinant root transforms
        let bad_roots = [
            Mat4::from_cols_array(&[
                1.0, 0.5, 0.0, 0.0, // sheared
                0.3, 1.0, 0.2, 0.0,
                0.0, 0.0, 1.0, 0.0,
                1.0, 2.0, 3.0, 1.0,
            ]),
            Mat4::from_scale(Vec3::ZERO),              // singular / zero-det
            Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)), // reflection / negative-det
        ];
        for root in bad_roots {
            let mut skel = SkeletonComp {
                rig: rig.clone(),
                ..Default::default()
            };
            skel.rig.bones[5].spring = Some(SpringBoneParams {
                stiffness: f32::NAN,
                damping: -50.0,
                gravity_weight: f32::INFINITY,
                max_angle_deg: f32::NAN,
                tip_length: -1.0,
            });
            let mut player = AnimPlayerComp::default();
            for _ in 0..5 {
                player.evaluate_tick(&mut skel, root, 0.1);
                for m in &skel.world_bones {
                    assert!(m.is_finite(), "SpringBone produced non-finite matrix for root={root:?}");
                }
            }
        }

        // 2. TwoBoneIk: asymmetric lengths, non-parented chain, NaN target, partial weight
        let mut poses = rig.rest_poses();
        let non_parented_ik = TwoBoneIkTarget {
            name: "BadChain".into(),
            root_bone: "Pelvis".into(),
            mid_bone: "Cape".into(),
            end_bone: "RightHand".into(), // RightHand is NOT a descendant of Cape
            target_world: [0.5, 1.0, 0.2],
            pole_world: None,
            weight: 1.0,
            enabled: true,
        };
        let before_poses = poses.clone();
        solve_two_bone_ik(&rig, &mut poses, Mat4::IDENTITY, &non_parented_ik);
        assert_eq!(poses[0].rot, before_poses[0].rot, "Invalid chain must early-return untouched");

        let nan_ik = TwoBoneIkTarget {
            name: "NanTarget".into(),
            root_bone: "RightArm".into(),
            mid_bone: "RightForearm".into(),
            end_bone: "RightHand".into(),
            target_world: [f32::NAN, 1.0, 0.0],
            pole_world: None,
            weight: 1.0,
            enabled: true,
        };
        solve_two_bone_ik(&rig, &mut poses, Mat4::IDENTITY, &nan_ik);
        assert_eq!(poses[2].rot, before_poses[2].rot, "NaN target must early-return untouched");

        // Asymmetric short chain (l1=0.05, l2=0.50 -> |l1-l2| = 0.45, no panic on min_reach/max_reach!)
        let asym_rig = SkeletonRig {
            name: "Asym".into(),
            bones: vec![
                BoneDef { name: "R".into(), parent: None, rest_pos: [0.0; 3], ..Default::default() },
                BoneDef { name: "M".into(), parent: Some(0), rest_pos: [0.0, 0.05, 0.0], ..Default::default() },
                BoneDef { name: "E".into(), parent: Some(1), rest_pos: [0.0, 0.50, 0.0], ..Default::default() },
            ],
            ..Default::default()
        };
        let mut ap = asym_rig.rest_poses();
        let asym_ik = TwoBoneIkTarget {
            name: "AsymReach".into(),
            root_bone: "R".into(),
            mid_bone: "M".into(),
            end_bone: "E".into(),
            target_world: [0.0, 0.0, 0.0],
            pole_world: Some([0.0, 0.0, 1.0]),
            weight: 0.5,
            enabled: true,
        };
        solve_two_bone_ik(&asym_rig, &mut ap, Mat4::IDENTITY, &asym_ik);
        for p in &ap {
            assert!(p.pos.is_finite() && p.rot.is_finite() && p.scale.is_finite());
        }
    }

    #[test]
    fn adversarial_looping_exit_time_paused_notifies_wrap_order_and_layer_auto_stop() {
        let rig = sample_humanoid_rig();
        let mut skel = SkeletonComp {
            rig: rig.clone(),
            ..Default::default()
        };
        let clip_a = AnimClip {
            name: "LoopA".into(),
            duration: 0.5,
            looping: true,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "Pelvis".into(),
                keyframes: vec![
                    Keyframe::pos(
                        0.0,
                        [0.0, 0.8, 0.0],
                        Easing::CubicBezier {
                            x1: f32::NAN,
                            y1: 0.0,
                            x2: 0.5,
                            y2: 1.0,
                        },
                    ),
                    Keyframe::pos(0.5, [1.0, 0.8, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![
                AnimNotifyEvent { time: 0.0, tag: "Start".into(), kind: AnimNotifyKind::GameplayEvent, magnitude: 1.0, payload: serde_json::Value::Null },
                AnimNotifyEvent { time: 0.45, tag: "Tail".into(), kind: AnimNotifyKind::GameplayEvent, magnitude: 1.0, payload: serde_json::Value::Null },
                AnimNotifyEvent { time: 0.05, tag: "Head".into(), kind: AnimNotifyKind::GameplayEvent, magnitude: 1.0, payload: serde_json::Value::Null },
            ],
        };
        let clip_b = AnimClip {
            name: "StateB".into(),
            duration: 0.4,
            looping: false,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "RightArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, 0.0], Easing::Linear),
                    Keyframe::rot(0.4, [90.0, 0.0, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![],
        };

        // 1. Chronological notify order across wrap + just_started && wrapped
        let ordered = clip_a.collect_notifies(0.4, 0.1, true, false);
        let tags: Vec<&str> = ordered.iter().map(|n| n.tag.as_str()).collect();
        assert_eq!(tags, vec!["Tail", "Start", "Head"], "Pre-wrap tail must fire before post-wrap head");

        let single_wrap = clip_a.collect_notifies(0.0, 0.1, true, true);
        let sw_tags: Vec<&str> = single_wrap.iter().map(|n| n.tag.as_str()).collect();
        assert!(sw_tags.contains(&"Start") && sw_tags.contains(&"Tail") && sw_tags.contains(&"Head"));

        // 2. Paused player must NOT fire notifies or transition states or unpause itself
        let mut player = AnimPlayerComp {
            playing: false,
            quantize_fps: None,
            clips: vec![clip_a.clone(), clip_b.clone()],
            state_machine: Some(AnimStateMachine {
                entry_state: "A".into(),
                states: vec![
                    AnimState { name: "A".into(), clip_name: "LoopA".into(), speed: 1.0, looping: Some(true) },
                    AnimState { name: "B".into(), clip_name: "StateB".into(), speed: 1.0, looping: Some(false) },
                ],
                transitions: vec![AnimTransition {
                    from_state: "A".into(),
                    to_state: "B".into(),
                    crossfade_duration: 0.0,
                    priority: 1,
                    conditions: vec![TransitionCondition::ExitTime { normalized: 0.95 }],
                }],
                initial_params: BTreeMap::new(),
            }),
            ..Default::default()
        };
        let paused_out = player.evaluate_tick(&mut skel, Mat4::IDENTITY, 0.6);
        assert!(paused_out.fired_notifies.is_empty(), "Paused player must not emit notifies");
        assert!(!player.playing, "Paused player must stay paused");
        assert_eq!(player.current_state, "A");

        // 3. Resume playing -> looping state A wraps at 0.5s and ExitTime(0.95) fires transition to B!
        player.playing = true;
        for _ in 0..6 {
            player.evaluate_tick(&mut skel, Mat4::IDENTITY, 0.1);
        }
        assert_eq!(player.current_state, "B", "ExitTime must trigger on looping clip completion");

        // 4. MotionLayer with blend_out >= dur must NOT self-destruct on frame 1;
        //    and blend_out == 0.0 must preserve terminal t == dur pose for 1 frame!
        player
            .play_layer("huge_bo", "StateB", None, None, 0.0, 2.0, false)
            .unwrap();
        player.evaluate_tick(&mut skel, Mat4::IDENTITY, 0.05);
        assert!(
            player.runtime_layers.iter().any(|l| l.name == "huge_bo" && l.active && l.weight > 0.5),
            "Layer with blend_out >= dur must remain active on frame 1"
        );

        player
            .play_layer("zero_bo", "StateB", Some(BoneMask::from_roots(["RightArm"])), None, 0.0, 0.0, false)
            .unwrap();
        for _ in 0..4 {
            // 4 * 0.1 = 0.4s (lands exactly on dur = 0.4)
            player.evaluate_tick(&mut skel, Mat4::IDENTITY, 0.1);
        }
        assert!(
            player.runtime_layers.iter().any(|l| l.name == "zero_bo" && l.active),
            "Layer with blend_out == 0 must stay active on the exact frame it hits t == dur"
        );
        player.evaluate_tick(&mut skel, Mat4::IDENTITY, 0.1);
        assert!(
            player.runtime_layers.iter().any(|l| l.name == "zero_bo" && !l.active),
            "Layer with blend_out == 0 must deactivate on the tick AFTER hitting t == dur"
        );

        // 5. State looping=Some(false) overrides looping=true clip
        let mut p_clamp = AnimPlayerComp {
            quantize_fps: None,
            clips: vec![clip_a],
            state_machine: Some(AnimStateMachine {
                entry_state: "Once".into(),
                states: vec![AnimState {
                    name: "Once".into(),
                    clip_name: "LoopA".into(),
                    speed: 1.0,
                    looping: Some(false),
                }],
                transitions: vec![],
                initial_params: BTreeMap::new(),
            }),
            ..Default::default()
        };
        p_clamp.evaluate_tick(&mut skel, Mat4::IDENTITY, 0.5);
        assert!(
            (skel.local_poses[0].pos.x - 1.0).abs() < 1e-4,
            "State looping=false must clamp clip at end (x=1.0), not wrap to 0.0; got {}",
            skel.local_poses[0].pos.x
        );

        // 6. Additive blend with zero rest scale must stay finite & not collapse
        let mut zero_rig = rig.clone();
        zero_rig.bones[0].rest_scale = [0.0, 1.0, 1.0];
        let base = zero_rig.rest_poses();
        let mut ov = base.clone();
        ov[0].scale = Vec3::new(0.5, 2.0, 1.0);
        let blended = blend_poses(&base, &ov, &zero_rig, &[true; 6], LayerBlendMode::Additive, 1.0);
        assert!(blended[0].scale.is_finite());
    }

    #[test]
    fn procedural_pipeline_without_player_runs_overrides_squash_ik_aim_and_spring() {
        let rig = sample_humanoid_rig();
        let mut skel = SkeletonComp::new_skinned_dqs(rig);
        assert_eq!(skel.skin_mode, SkinMode::Dqs);
        skel.ik_targets.push(TwoBoneIkTarget {
            name: "HandIK".into(),
            root_bone: "RightArm".into(),
            mid_bone: "RightForearm".into(),
            end_bone: "RightHand".into(),
            target_world: [0.55, 1.35, 0.25],
            pole_world: Some([0.4, 1.2, -0.5]),
            weight: 1.0,
            enabled: true,
        });
        skel.aim_constraints.push(AimConstraint {
            name: "TorsoAim".into(),
            bone_name: "Torso".into(),
            target_world: [1.0, 1.2, 2.0],
            aim_axis: [0.0, 0.0, 1.0],
            up_axis: [0.0, 1.0, 0.0],
            weight: 0.5,
            max_angle_deg: 60.0,
            enabled: true,
        });

        // Procedural Replace on Pelvis + Additive rotation on Torso + SquashStretch
        assert!(skel.set_bone_pose_override_by_name(
            "Pelvis",
            BonePoseOverride {
                pos: Some(Vec3::new(0.0, 1.0, 0.0)),
                rot: None,
                scale: None,
                mode: PoseOverrideMode::Replace,
                weight: 1.0,
            }
        ));
        skel.trigger_squash_stretch(0.7, 0.4);

        // Advance several ticks moving root to build up Cape spring deflection
        for i in 0..8 {
            let root = Mat4::from_translation(Vec3::new(i as f32 * 0.25, 0.0, 0.0));
            skel.evaluate_procedural_pose(root, 1.0 / 60.0, true);
        }
        let cape_idx = skel.resolve_bone_index("Cape").unwrap();
        let cape_rot_after_move = skel.local_poses[cape_idx].rot;
        let squash_scale_after_move = skel.local_poses[0].scale;
        assert!(
            cape_rot_after_move.angle_between(glam::Quat::IDENTITY) > 0.02,
            "Spring cape must deflect under procedural root motion without AnimPlayerComp"
        );
        assert!(
            (squash_scale_after_move.y - 1.0).abs() > 0.01,
            "SquashStretch must apply on procedural rig without AnimPlayerComp"
        );

        // Re-evaluate at dt = 0.0 after editing another bone (Pelvis): MUST preserve Cape spring & Squash!
        let last_root = Mat4::from_translation(Vec3::new(7.0 * 0.25, 0.0, 0.0));
        skel.set_bone_pose_override_by_name(
            "Pelvis",
            BonePoseOverride {
                pos: Some(Vec3::new(0.0, 1.05, 0.0)),
                ..Default::default()
            },
        );
        skel.evaluate_procedural_pose(last_root, 0.0, true);
        assert!(
            skel.local_poses[cape_idx]
                .rot
                .angle_between(glam::Quat::IDENTITY)
                > 0.02,
            "dt = 0.0 procedural re-evaluation must preserve active spring deflection"
        );
        assert!(
            (skel.local_poses[0].scale.y - squash_scale_after_move.y).abs() < 1e-4,
            "dt = 0.0 procedural re-evaluation must preserve active squash scale without advancing timer"
        );
    }

    #[test]
    fn paused_and_zero_dt_replay_preserves_spring_squash_and_avoids_duplicate_notifies() {
        let rig = sample_humanoid_rig();
        let mut skel = SkeletonComp {
            rig: rig.clone(),
            ..Default::default()
        };
        let clip = AnimClip {
            name: "Walk".into(),
            duration: 1.0,
            looping: true,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "Pelvis".into(),
                keyframes: vec![
                    Keyframe::pos(0.0, [0.0, 0.8, 0.0], Easing::Linear),
                    Keyframe::pos(1.0, [2.0, 0.8, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![AnimNotifyEvent {
                time: 0.05,
                tag: "Footstep".into(),
                kind: AnimNotifyKind::GameplayEvent,
                magnitude: 1.0,
                payload: serde_json::Value::Null,
            }],
        };
        let mut player = AnimPlayerComp {
            clips: vec![clip],
            default_clip: Some("Walk".into()),
            quantize_fps: None,
            ..Default::default()
        };
        player.trigger_squash_stretch(0.75, 0.5);

        let mut total_notifies = 0usize;
        for i in 0..6 {
            let root = Mat4::from_translation(Vec3::new(i as f32 * 0.3, 0.0, 0.0));
            let out = player.evaluate_tick(&mut skel, root, 1.0 / 60.0);
            total_notifies += out.fired_notifies.len();
        }
        assert_eq!(total_notifies, 1, "Footstep notify should fire once at t=0.05");
        let cape_idx = skel.resolve_bone_index("Cape").unwrap();
        let cape_rot_moving = skel.local_poses[cape_idx].rot;
        let squash_y_moving = skel.local_poses[0].scale.y;
        assert!(cape_rot_moving.angle_between(glam::Quat::IDENTITY) > 0.02);

        // Pause player and evaluate with dt > 0 AND with dt == 0 + parent move
        player.playing = false;
        let out_paused = player.evaluate_tick(
            &mut skel,
            Mat4::from_translation(Vec3::new(1.5, 0.0, 0.0)),
            1.0 / 60.0,
        );
        assert!(out_paused.fired_notifies.is_empty());
        assert!(skel.local_poses[cape_idx].rot.angle_between(glam::Quat::IDENTITY) > 0.02);
        assert!((skel.local_poses[0].scale.y - squash_y_moving).abs() < 1e-4);

        let out_zero = player.evaluate_tick(
            &mut skel,
            Mat4::from_translation(Vec3::new(1.5, 0.0, 0.0)),
            0.0,
        );
        assert!(out_zero.fired_notifies.is_empty());
        assert!(skel.local_poses[cape_idx].rot.angle_between(glam::Quat::IDENTITY) > 0.02);
        assert!((skel.local_poses[0].scale.y - squash_y_moving).abs() < 1e-4);
    }

    #[test]
    fn skin_mode_legacy_ron_defaults_to_lbs_and_dqs_roundtrips() {
        let legacy_json = r#"{"rig":{"name":"Legacy","bones":[]},"skinned":true}"#;
        let legacy: SkeletonComp = serde_json::from_str(legacy_json).expect("legacy SkeletonComp");
        assert_eq!(legacy.skin_mode, SkinMode::Lbs);
        let reser = serde_json::to_string(&legacy).expect("serialize legacy");
        assert!(
            !reser.contains("skin_mode"),
            "Default LBS skin_mode should be omitted from serialized output"
        );

        let dqs = SkeletonComp::new_skinned_dqs(sample_humanoid_rig());
        let dqs_json = serde_json::to_string(&dqs).expect("serialize dqs");
        assert!(dqs_json.contains("\"skin_mode\":\"dqs\""));
        let back: SkeletonComp = serde_json::from_str(&dqs_json).expect("deserialize dqs");
        assert_eq!(back.skin_mode, SkinMode::Dqs);
    }
}
