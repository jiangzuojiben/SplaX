//! `engine-input` — Headless L1 Enhanced Input System for SplaX.
//!
//! Combines Unreal Engine Enhanced Input (Actions, Mapping Context priority stack with
//! consumption, Modifier pipeline, 5-state Trigger state machine, ChordedAction, Combo)
//! with Unity Input System (2D/3D Composites, Control Schemes & dynamic glyph prompts,
//! multi-player `PlayerInputUser`, runtime rebinding overrides, and deterministic replay).
//!
//! Hard architectural invariant: ZERO `wgpu`, ZERO `egui`, ZERO `mlua`, ZERO `engine-ecs`.

pub mod asset;
pub mod components;
pub mod device;
pub mod engine;
pub mod keys;
pub mod modifier;
pub mod replay;
pub mod touch;
pub mod trigger;
pub mod value;

pub use asset::{
    ControlScheme, INPUT_ASSET_SCHEMA_VERSION, InputActionDef, InputBindingSource,
    InputConfigAsset, InputMapping, InputMappingContext, InputRebindOverrides,
    RebindOverrideEntry,
};
pub use components::{ContextBindingEntry, PlayerInputComp};
pub use device::{
    GamepadBackend, GamepadState, HapticsScheduler, MAX_GAMEPADS, NullGamepadBackend,
    RawDeviceState, RumbleEvent, create_default_gamepad_backend,
};
pub use engine::{
    ActionEvent, ActionRuntimeState, ActiveContextEntry, EnhancedInputEngine, MAX_LOCAL_PLAYERS,
    PlayerInputUser, RebindListenState,
};
pub use keys::{DeviceKind, GamepadButton, GamepadGlyphStyle, InputKey, KeyCode};
pub use modifier::{DeadZoneKind, InputModifier, ModifierRuntimeState, SwizzleOrder, apply_modifiers};
pub use replay::{InputReplayFrame, InputReplayTrack, REPLAY_SCHEMA_VERSION, ReplayController};
pub use touch::{TouchInputState, TouchPhase, TouchPoint, VirtualStickConfig};
pub use trigger::{
    ComboStep, InputTrigger, ResolvedActionBrief, TriggerEvalResult, TriggerEvent,
    TriggerRuntimeState,
};
pub use value::{InputValue, InputValueType};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn modifiers_deadzone_radial_axial_curve_smooth_and_nan_guards() {
        let mut st = vec![ModifierRuntimeState::default(); 4];
        // Radial deadzone filters stick inside 0.15 radius and remaps 0.55 cleanly
        let mods = vec![InputModifier::DeadZone {
            lower: 0.15,
            upper: 0.95,
            kind: DeadZoneKind::Radial,
        }];
        let inside = apply_modifiers(&mods, InputValue::axis2d(0.1, 0.1), 1.0 / 60.0, &mut st);
        assert_eq!(inside.as_axis2d(), [0.0, 0.0]);
        let mid = apply_modifiers(&mods, InputValue::axis2d(0.55, 0.0), 1.0 / 60.0, &mut st);
        assert!((mid.as_axis2d()[0] - 0.5).abs() < 1e-4);

        // NaN/Inf sanitized safely
        let nan_safe = apply_modifiers(
            &[
                InputModifier::ResponseCurve { exponent: 2.0 },
                InputModifier::Clamp { min: -1.0, max: 1.0 },
            ],
            InputValue::axis2d(f32::NAN, f32::INFINITY),
            1.0 / 60.0,
            &mut st,
        );
        assert_eq!(nan_safe.as_axis2d(), [0.0, 0.0]);

        // Smooth converges monotonically toward 1.0
        let mut sm_st = Vec::new();
        let sm_mods = vec![InputModifier::Smooth { speed: 10.0 }];
        let _ = apply_modifiers(&sm_mods, InputValue::axis1d(0.0), 0.016, &mut sm_st);
        let s1 = apply_modifiers(&sm_mods, InputValue::axis1d(1.0), 0.05, &mut sm_st).as_axis1d();
        let s2 = apply_modifiers(&sm_mods, InputValue::axis1d(1.0), 0.05, &mut sm_st).as_axis1d();
        assert!(s1 > 0.1 && s2 > s1 && s2 < 1.0);
    }

    #[test]
    fn triggers_hold_tap_multitap_pulse_chorded_and_combo() {
        let mut asset = InputConfigAsset::default();
        asset.actions.insert(
            "hold_charge".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                triggers: vec![InputTrigger::Hold {
                    hold_time: 0.25,
                    is_one_shot: true,
                    actuation_threshold: 0.5,
                }],
                ..Default::default()
            },
        );
        asset.actions.insert(
            "quick_tap".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                triggers: vec![InputTrigger::Tap {
                    max_tap_time: 0.2,
                    actuation_threshold: 0.5,
                }],
                ..Default::default()
            },
        );
        asset.actions.insert(
            "double_tap".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                triggers: vec![InputTrigger::MultiTap {
                    tap_count: 2,
                    max_tap_time: 0.2,
                    max_delay_between_taps: 0.3,
                    actuation_threshold: 0.5,
                }],
                ..Default::default()
            },
        );
        asset.actions.insert(
            "rapid_pulse".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                triggers: vec![InputTrigger::Pulse {
                    interval: 0.1,
                    trigger_on_start: true,
                    trigger_limit: 2,
                    actuation_threshold: 0.5,
                }],
                ..Default::default()
            },
        );
        asset.actions.insert(
            "aim".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                triggers: vec![InputTrigger::Down {
                    actuation_threshold: 0.5,
                }],
                ..Default::default()
            },
        );
        asset.actions.insert(
            "aimed_shot".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                triggers: vec![
                    InputTrigger::Pressed {
                        actuation_threshold: 0.5,
                    },
                    InputTrigger::ChordedAction {
                        chord_action: "aim".into(),
                    },
                ],
                ..Default::default()
            },
        );
        asset.actions.insert(
            "super_combo".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                triggers: vec![InputTrigger::Combo {
                    steps: vec![
                        ComboStep {
                            action: "jump".into(),
                            trigger_event: TriggerEvent::Triggered,
                            max_delay_sec: 0.5,
                        },
                        ComboStep {
                            action: "interact".into(),
                            trigger_event: TriggerEvent::Triggered,
                            max_delay_sec: 0.5,
                        },
                    ],
                    cancel_actions: vec!["pause".into()],
                }],
                ..Default::default()
            },
        );

        let imc = asset.contexts.get_mut("IMC_Gameplay").unwrap();
        imc.mappings.push(InputMapping {
            action: "hold_charge".into(),
            source: InputBindingSource::Single(InputKey::Key(KeyCode::F)),
            scheme: Some("KeyboardMouse".into()),
            rebind_id: None,
            modifiers: Vec::new(),
            triggers: Vec::new(),
        });
        imc.mappings.push(InputMapping {
            action: "quick_tap".into(),
            source: InputBindingSource::Single(InputKey::Key(KeyCode::G)),
            scheme: Some("KeyboardMouse".into()),
            rebind_id: None,
            modifiers: Vec::new(),
            triggers: Vec::new(),
        });
        imc.mappings.push(InputMapping {
            action: "double_tap".into(),
            source: InputBindingSource::Single(InputKey::Key(KeyCode::H)),
            scheme: Some("KeyboardMouse".into()),
            rebind_id: None,
            modifiers: Vec::new(),
            triggers: Vec::new(),
        });
        imc.mappings.push(InputMapping {
            action: "rapid_pulse".into(),
            source: InputBindingSource::Single(InputKey::Key(KeyCode::J)),
            scheme: Some("KeyboardMouse".into()),
            rebind_id: None,
            modifiers: Vec::new(),
            triggers: Vec::new(),
        });
        imc.mappings.push(InputMapping {
            action: "aim".into(),
            source: InputBindingSource::Single(InputKey::MouseRight),
            scheme: Some("KeyboardMouse".into()),
            rebind_id: None,
            modifiers: Vec::new(),
            triggers: Vec::new(),
        });
        imc.mappings.push(InputMapping {
            action: "aimed_shot".into(),
            source: InputBindingSource::Single(InputKey::Key(KeyCode::K)),
            scheme: Some("KeyboardMouse".into()),
            rebind_id: None,
            modifiers: Vec::new(),
            triggers: Vec::new(),
        });

        assert!(asset.validate().is_empty());
        let mut eng = EnhancedInputEngine::new_headless(asset);

        // 1. Hold: early release -> Canceled; full hold >= 0.25s -> Triggered once
        eng.raw.press_key(KeyCode::F);
        eng.tick(0.1);
        assert_eq!(eng.player(0).action_state("hold_charge").unwrap().event, TriggerEvent::Started);
        eng.raw.release_key(KeyCode::F);
        eng.tick(0.05);
        assert_eq!(eng.player(0).action_state("hold_charge").unwrap().event, TriggerEvent::Canceled);

        eng.raw.press_key(KeyCode::F);
        eng.tick(0.15);
        assert_eq!(eng.player(0).action_state("hold_charge").unwrap().event, TriggerEvent::Started);
        eng.tick(0.15);
        assert!(eng.player(0).action_state("hold_charge").unwrap().triggered);
        // One-shot does not re-trigger on next tick
        eng.tick(0.1);
        assert!(!eng.player(0).action_state("hold_charge").unwrap().triggered);
        eng.raw.release_key(KeyCode::F);
        eng.tick(0.05);
        assert_eq!(eng.player(0).action_state("hold_charge").unwrap().event, TriggerEvent::Completed);

        // 2. Tap: short release -> Triggered
        eng.raw.press_key(KeyCode::G);
        eng.tick(0.05);
        eng.raw.release_key(KeyCode::G);
        eng.tick(0.05);
        assert!(eng.player(0).action_state("quick_tap").unwrap().triggered);

        // 3. MultiTap: two quick taps -> Triggered
        eng.raw.press_key(KeyCode::H);
        eng.tick(0.05);
        eng.raw.release_key(KeyCode::H);
        eng.tick(0.05);
        assert_eq!(eng.player(0).action_state("double_tap").unwrap().event, TriggerEvent::Ongoing);
        eng.raw.press_key(KeyCode::H);
        eng.tick(0.05);
        eng.raw.release_key(KeyCode::H);
        eng.tick(0.05);
        assert!(eng.player(0).action_state("double_tap").unwrap().triggered);

        // 4. Pulse with limit=2: fires on start + after 0.1s, then stops
        eng.raw.press_key(KeyCode::J);
        eng.tick(0.02);
        assert!(eng.player(0).action_state("rapid_pulse").unwrap().triggered);
        eng.tick(0.05);
        assert!(!eng.player(0).action_state("rapid_pulse").unwrap().triggered);
        eng.tick(0.06);
        assert!(eng.player(0).action_state("rapid_pulse").unwrap().triggered);
        eng.tick(0.15);
        assert!(!eng.player(0).action_state("rapid_pulse").unwrap().triggered);
        eng.raw.release_key(KeyCode::J);
        eng.tick(0.02);

        // 5. ChordedAction: K alone does NOT fire; RMB + K fires!
        eng.raw.press_key(KeyCode::K);
        eng.tick(0.02);
        assert!(!eng.player(0).action_state("aimed_shot").unwrap().triggered);
        eng.raw.release_key(KeyCode::K);
        eng.tick(0.02);

        eng.raw.set_mouse_button(1, true);
        eng.raw.press_key(KeyCode::K);
        eng.tick(0.02);
        assert!(eng.player(0).action_state("aimed_shot").unwrap().triggered);
        eng.raw.release_key(KeyCode::K);
        eng.raw.set_mouse_button(1, false);
        eng.tick(0.02);

        // 6. Combo: Jump (Space) then Interact (E) within 0.5s triggers `super_combo`!
        eng.raw.press_key(KeyCode::Space);
        eng.tick(0.02);
        assert_eq!(eng.player(0).action_state("super_combo").unwrap().event, TriggerEvent::Started);
        eng.raw.release_key(KeyCode::Space);
        eng.tick(0.05);
        eng.raw.press_key(KeyCode::E);
        eng.tick(0.02);
        assert!(eng.player(0).action_state("super_combo").unwrap().triggered);
    }

    #[test]
    fn imc_priority_consumption_input_buffer_and_control_scheme_prompts() {
        let mut asset = InputConfigAsset::default();
        asset.actions.insert(
            "ui_confirm".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                consume_lower_priority: true,
                triggers: vec![InputTrigger::Pressed {
                    actuation_threshold: 0.5,
                }],
                ..Default::default()
            },
        );
        asset.contexts.insert(
            "IMC_Menu".into(),
            InputMappingContext {
                description: "Pause Menu Overlay".into(),
                default_priority: 100,
                active_by_default: false,
                mappings: vec![InputMapping {
                    action: "ui_confirm".into(),
                    source: InputBindingSource::Single(InputKey::Key(KeyCode::Space)),
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: None,
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                }],
            },
        );

        let mut eng = EnhancedInputEngine::new_headless(asset);

        // Push IMC_Menu (priority 100) above IMC_Gameplay (priority 0): Space triggers ui_confirm and CONSUMES jump!
        eng.player_mut(0).add_context("IMC_Menu", 100);
        eng.raw.press_key(KeyCode::Space);
        eng.tick(1.0 / 60.0);
        assert!(eng.player(0).action_state("ui_confirm").unwrap().triggered);
        assert!(
            !eng.player(0).action_state("jump").unwrap().triggered,
            "High-priority IMC_Menu must consume Space and block lower-priority jump!"
        );
        eng.raw.release_key(KeyCode::Space);
        eng.tick(1.0 / 60.0);

        // Remove IMC_Menu -> Space now triggers jump and populates 150ms InputBuffer!
        eng.player_mut(0).remove_context("IMC_Menu");
        eng.raw.press_key(KeyCode::Space);
        eng.tick(1.0 / 60.0);
        assert!(eng.player(0).action_state("jump").unwrap().triggered);
        eng.raw.release_key(KeyCode::Space);
        eng.tick(0.05);
        assert!(eng.player_mut(0).consume_buffered_action("jump"));
        assert!(!eng.player_mut(0).consume_buffered_action("jump"));

        // Scheme auto-switch: KBM -> Gamepad dynamically changes binding prompt
        assert_eq!(eng.player(0).binding_display(&eng.asset, "jump"), "[SPACE]");
        eng.set_virtual_gamepad_button(0, GamepadButton::South, true);
        eng.tick(1.0 / 60.0);
        assert_eq!(eng.player(0).active_scheme, "Gamepad");
        assert_eq!(eng.player(0).binding_display(&eng.asset, "jump"), "[A]");
    }

    #[test]
    fn multiplayer_isolation_interactive_rebind_and_deterministic_replay() {
        let mut eng = EnhancedInputEngine::new_headless(InputConfigAsset::default());

        // Player 1 paired to Gamepad 1 only (ignores Player 0 keyboard W)
        eng.raw.press_key(KeyCode::W);
        eng.set_virtual_gamepad_stick(1, false, 0.8, 0.0);
        eng.tick(1.0 / 60.0);
        assert!(eng.player(0).action_state("move").unwrap().value.as_axis2d()[1] > 0.9);
        assert_eq!(eng.player(1).action_state("move").unwrap().value.as_axis2d()[1], 0.0);
        assert!(eng.player(1).action_state("move").unwrap().value.as_axis2d()[0] > 0.7);
        eng.raw.release_key(KeyCode::W);
        eng.set_virtual_gamepad_stick(1, false, 0.0, 0.0);
        eng.tick(1.0 / 60.0);

        // Interactive rebind: remap jump_kb (mapping index 5) from Space -> C
        let jump_idx = eng.asset.contexts["IMC_Gameplay"]
            .mappings
            .iter()
            .position(|m| m.rebind_id.as_deref() == Some("jump_kb"))
            .unwrap();
        eng.begin_rebind(0, "IMC_Gameplay", "jump", jump_idx, 5.0);
        eng.raw.press_key(KeyCode::C);
        eng.tick(1.0 / 60.0);
        assert!(matches!(eng.rebind_state, RebindListenState::Completed { new_key: InputKey::Key(KeyCode::C), .. }));
        eng.raw.release_key(KeyCode::C);
        eng.tick(1.0 / 60.0);
        // Overrides RON roundtrip
        let ron_text = eng.player(0).overrides.to_ron_pretty().unwrap();
        let parsed = InputRebindOverrides::from_ron_or_json(&ron_text).unwrap();
        assert_eq!(parsed, eng.player(0).overrides);

        // Deterministic recording & playback
        eng.start_recording("TestArena");
        eng.raw.press_key(KeyCode::C);
        eng.tick(1.0 / 60.0);
        let fired_live = eng.player(0).action_state("jump").unwrap().triggered;
        assert!(fired_live);
        eng.raw.release_key(KeyCode::C);
        eng.tick(1.0 / 60.0);
        let track = eng.stop_recording();
        assert_eq!(track.frames.len(), 2);

        let track_json = track.to_json_pretty().unwrap();
        let track_rt = InputReplayTrack::from_json_or_ron(&track_json).unwrap();
        eng.reset_play_state();
        eng.start_replay(track_rt);
        eng.tick(1.0 / 60.0);
        assert!(
            eng.player(0).action_state("jump").unwrap().triggered,
            "Replay must deterministically fire rebound jump action on frame 0"
        );
    }

    #[test]
    fn legacy_action_map_upgrade_and_cyclic_validation_guard() {
        let mut legacy = BTreeMap::new();
        legacy.insert("move_forward".into(), vec!["w".into(), "up".into()]);
        legacy.insert("move_back".into(), vec!["s".into(), "down".into()]);
        legacy.insert("move_left".into(), vec!["a".into(), "left".into()]);
        legacy.insert("move_right".into(), vec!["d".into(), "right".into()]);
        legacy.insert("jump".into(), vec!["space".into()]);
        let asset = InputConfigAsset::from_legacy_action_map(&legacy);
        assert!(asset.validate().is_empty());
        assert!(asset.actions.contains_key("move"));
        assert!(asset.actions.contains_key("jump"));

        // Verify cycle detection catches circular ChordedAction
        let mut bad = InputConfigAsset::default();
        bad.actions.insert(
            "a".into(),
            InputActionDef {
                triggers: vec![InputTrigger::ChordedAction {
                    chord_action: "b".into(),
                }],
                ..Default::default()
            },
        );
        bad.actions.insert(
            "b".into(),
            InputActionDef {
                triggers: vec![InputTrigger::ChordedAction {
                    chord_action: "a".into(),
                }],
                ..Default::default()
            },
        );
        let errs = bad.validate();
        assert!(errs.iter().any(|e| e.contains("Cyclic")));
    }

    #[test]
    fn touch_virtual_stick_deadzone_look_and_buttons_feed_raw_state() {
        let mut touch = TouchInputState::default();
        let mut raw = RawDeviceState::default();

        // Start left stick touch at (0.2, 0.7) and drag right beyond deadzone
        touch.on_touch(1, TouchPhase::Started, 0.2, 0.7);
        touch.on_touch(1, TouchPhase::Moved, 0.34, 0.7);
        // Right-half drag drives look_delta
        touch.on_touch(2, TouchPhase::Started, 0.75, 0.5);
        touch.on_touch(2, TouchPhase::Moved, 0.85, 0.5);
        touch.set_virtual_button(GamepadButton::South, true);

        touch.apply_to_raw_state(&mut raw);
        assert!(raw.gamepads[0].connected);
        assert!(raw.gamepads[0].left_stick[0] > 0.8);
        assert!(raw.gamepads[0].right_stick[0] > 0.1);
        assert!(raw.gamepads[0].buttons.contains(&GamepadButton::South));

        touch.on_touch(1, TouchPhase::Ended, 0.34, 0.7);
        assert_eq!(touch.move_axis, [0.0, 0.0]);
    }
}
