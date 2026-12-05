use crate::asset::{
    InputBindingSource, InputConfigAsset, InputRebindOverrides,
};
use crate::device::{
    GamepadBackend, GamepadState, HapticsScheduler, MAX_GAMEPADS, NullGamepadBackend,
    RawDeviceState, create_default_gamepad_backend,
};
use crate::keys::{DeviceKind, GamepadButton, GamepadGlyphStyle, InputKey, KeyCode};
use crate::modifier::{ModifierRuntimeState, apply_modifiers};
use crate::replay::{InputReplayTrack, ReplayController};
use crate::trigger::{
    InputTrigger, ResolvedActionBrief, TriggerEvent, TriggerRuntimeState,
};
use crate::value::{InputValue, InputValueType, sanitize};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const MAX_LOCAL_PLAYERS: usize = 4;

/// Active `InputMappingContext` slot inside a player's priority stack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ActiveContextEntry {
    pub name: String,
    pub priority: i32,
}

/// Evaluated per-action state for the current tick (exposed to Luau, KCC, GAS, RPC & Studio Debugger).
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ActionRuntimeState {
    pub value: InputValue,
    /// Pre-modifier value (useful for Studio Live Debugger DeadZone visualization).
    pub raw_value: InputValue,
    pub event: TriggerEvent,
    pub triggered: bool,
    pub started: bool,
    pub ongoing: bool,
    pub completed: bool,
    pub canceled: bool,
    pub elapsed_ongoing_sec: f32,
    pub elapsed_triggered_sec: f32,
    pub buffer_remaining_sec: f32,
    pub source_context: Option<String>,
}

/// Discrete event emitted whenever an action transitions or fires (`Started/Triggered/Completed/Canceled`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ActionEvent {
    pub player_index: u8,
    pub action: String,
    pub event: TriggerEvent,
    pub value: InputValue,
    pub elapsed_ongoing_sec: f32,
    pub elapsed_triggered_sec: f32,
}

/// Interactive "press any key/button" rebind listener state.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum RebindListenState {
    #[default]
    Idle,
    Listening {
        player_index: u8,
        context: String,
        action: String,
        mapping_index: usize,
        timeout_sec: f32,
    },
    Completed {
        context: String,
        action: String,
        mapping_index: usize,
        new_key: InputKey,
        conflicts: Vec<(usize, String)>,
    },
    Canceled,
}

/// Per-player Enhanced Input user (`player_index: 0..3`) with isolated IMC stack,
/// paired gamepad slot, rebind overrides, trigger states, and input buffers.
#[derive(Clone, Debug)]
pub struct PlayerInputUser {
    pub player_index: u8,
    pub paired_gamepad: usize,
    pub receives_keyboard_mouse: bool,
    pub active_contexts: Vec<ActiveContextEntry>,
    pub active_scheme: String,
    pub glyph_style: GamepadGlyphStyle,
    pub overrides: InputRebindOverrides,
    pub actions: BTreeMap<String, ActionRuntimeState>,
    mapping_mod_states: HashMap<(String, usize), Vec<ModifierRuntimeState>>,
    action_mod_states: HashMap<String, Vec<ModifierRuntimeState>>,
    action_trig_states: HashMap<String, Vec<TriggerRuntimeState>>,
    /// Tracks keys held during a context switch when `flush_pressed_on_switch` is enabled.
    flushed_keys: HashSet<InputKey>,
}

impl PlayerInputUser {
    pub fn new(player_index: u8, asset: &InputConfigAsset) -> Self {
        let mut user = Self {
            player_index,
            paired_gamepad: (player_index as usize).min(MAX_GAMEPADS - 1),
            receives_keyboard_mouse: player_index == 0,
            active_contexts: Vec::new(),
            active_scheme: "KeyboardMouse".into(),
            glyph_style: GamepadGlyphStyle::Xbox,
            overrides: InputRebindOverrides::default(),
            actions: BTreeMap::new(),
            mapping_mod_states: HashMap::new(),
            action_mod_states: HashMap::new(),
            action_trig_states: HashMap::new(),
            flushed_keys: HashSet::new(),
        };
        user.reset_contexts_to_default(asset);
        user
    }

    pub fn reset_contexts_to_default(&mut self, asset: &InputConfigAsset) {
        self.active_contexts.clear();
        for (name, imc) in &asset.contexts {
            if imc.active_by_default {
                self.active_contexts.push(ActiveContextEntry {
                    name: name.clone(),
                    priority: imc.default_priority,
                });
            }
        }
        self.sort_contexts();
        self.reset_runtime_states();
    }

    pub fn reset_runtime_states(&mut self) {
        self.actions.clear();
        self.mapping_mod_states.clear();
        self.action_mod_states.clear();
        self.action_trig_states.clear();
        self.flushed_keys.clear();
    }

    fn sort_contexts(&mut self) {
        self.active_contexts
            .sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.name.cmp(&b.name)));
    }

    pub fn add_context(&mut self, name: impl Into<String>, priority: i32) {
        let name = name.into();
        if let Some(existing) = self.active_contexts.iter_mut().find(|c| c.name == name) {
            existing.priority = priority;
        } else {
            self.active_contexts.push(ActiveContextEntry { name, priority });
        }
        self.sort_contexts();
    }

    pub fn remove_context(&mut self, name: &str) -> bool {
        let before = self.active_contexts.len();
        self.active_contexts.retain(|c| c.name != name);
        self.active_contexts.len() != before
    }

    pub fn clear_contexts(&mut self) {
        self.active_contexts.clear();
    }

    pub fn has_context(&self, name: &str) -> bool {
        self.active_contexts.iter().any(|c| c.name == name)
    }

    /// Resolve effective binding source applying any user rebind override.
    pub fn effective_source<'a>(
        &'a self,
        ctx_name: &str,
        mapping_idx: usize,
        default_src: &'a InputBindingSource,
    ) -> &'a InputBindingSource {
        self.overrides
            .entries
            .iter()
            .find(|e| e.context == ctx_name && e.mapping_index == mapping_idx)
            .map(|e| &e.new_source)
            .unwrap_or(default_src)
    }

    /// Return a HUD display prompt string (e.g. `"[SPACE]"` or `"[A]"`) matching the player's `active_scheme`.
    pub fn binding_display(&self, asset: &InputConfigAsset, action: &str) -> String {
        for slot in &self.active_contexts {
            let Some(imc) = asset.contexts.get(&slot.name) else {
                continue;
            };
            // First pass: exact active scheme match
            for (idx, m) in imc.mappings.iter().enumerate() {
                if m.action != action {
                    continue;
                }
                let src = self.effective_source(&slot.name, idx, &m.source);
                let scheme_ok = m
                    .scheme
                    .as_deref()
                    .map(|s| s.eq_ignore_ascii_case(&self.active_scheme))
                    .unwrap_or_else(|| {
                        let dk = src.primary_device_kind();
                        if self.active_scheme.eq_ignore_ascii_case("Gamepad") {
                            dk == DeviceKind::Gamepad
                        } else {
                            matches!(dk, DeviceKind::Keyboard | DeviceKind::Mouse)
                        }
                    });
                if scheme_ok {
                    return src.display_prompt(self.glyph_style);
                }
            }
            // Fallback: any binding for this action
            for (idx, m) in imc.mappings.iter().enumerate() {
                if m.action == action {
                    let src = self.effective_source(&slot.name, idx, &m.source);
                    return src.display_prompt(self.glyph_style);
                }
            }
        }
        String::new()
    }

    pub fn action_state(&self, name: &str) -> Option<&ActionRuntimeState> {
        self.actions.get(name)
    }

    /// Consume a buffered action if within its `buffer_window_sec` (returns `true` once and clears the buffer).
    pub fn consume_buffered_action(&mut self, name: &str) -> bool {
        if let Some(st) = self.actions.get_mut(name) {
            if st.buffer_remaining_sec > 0.0 || st.triggered {
                st.buffer_remaining_sec = 0.0;
                return true;
            }
        }
        false
    }
}

/// Complete headless Enhanced Input runtime engine managing up to 4 local players,
/// hardware/virtual gamepads, dual-motor haptics, interactive rebinding, and deterministic replay.
pub struct EnhancedInputEngine {
    pub asset: InputConfigAsset,
    pub raw: RawDeviceState,
    pub players: Vec<PlayerInputUser>,
    pub haptics: HapticsScheduler,
    pub replay: ReplayController,
    pub rebind_state: RebindListenState,
    /// Events emitted during the most recent `tick(dt)`.
    pub frame_events: Vec<ActionEvent>,
    /// True when `engine-ui` captured pointer/click on this tick.
    pub ui_consumed_pointer: bool,
    /// True when a slot is currently driven by virtual/RPC injection (suppresses physical XInput overwrite).
    virtual_gamepad_mask: [bool; MAX_GAMEPADS],
    backend: Box<dyn GamepadBackend>,
}

impl std::fmt::Debug for EnhancedInputEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnhancedInputEngine")
            .field("backend", &self.backend.backend_name())
            .field("players", &self.players.len())
            .field("actions", &self.asset.actions.len())
            .field("contexts", &self.asset.contexts.len())
            .finish()
    }
}

impl EnhancedInputEngine {
    /// Construct with the platform's default hardware backend (Windows XInput via `libloading`, else Null).
    pub fn new(asset: InputConfigAsset) -> Self {
        Self::with_backend(asset, create_default_gamepad_backend())
    }

    /// Construct with `NullGamepadBackend` (ideal for deterministic unit tests & headless CLI).
    pub fn new_headless(asset: InputConfigAsset) -> Self {
        Self::with_backend(asset, Box::new(NullGamepadBackend))
    }

    pub fn with_backend(asset: InputConfigAsset, backend: Box<dyn GamepadBackend>) -> Self {
        let players = (0..MAX_LOCAL_PLAYERS as u8)
            .map(|idx| PlayerInputUser::new(idx, &asset))
            .collect();
        Self {
            asset,
            raw: RawDeviceState::default(),
            players,
            haptics: HapticsScheduler::default(),
            replay: ReplayController::default(),
            rebind_state: RebindListenState::Idle,
            frame_events: Vec::new(),
            ui_consumed_pointer: false,
            virtual_gamepad_mask: [false; MAX_GAMEPADS],
            backend,
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.backend_name()
    }

    pub fn player(&self, idx: u8) -> &PlayerInputUser {
        let i = (idx as usize).min(self.players.len().saturating_sub(1));
        &self.players[i]
    }

    pub fn player_mut(&mut self, idx: u8) -> &mut PlayerInputUser {
        let i = (idx as usize).min(self.players.len().saturating_sub(1));
        &mut self.players[i]
    }

    /// Replace the active `InputConfigAsset` (e.g. when loading a project or `.input.ron`)
    /// while preserving existing per-player `InputRebindOverrides`.
    pub fn load_asset(&mut self, asset: InputConfigAsset) {
        self.asset = asset;
        for p in &mut self.players {
            p.reset_contexts_to_default(&self.asset);
        }
    }

    /// Reset transient Play state (IMC stacks, trigger timers, buffers, haptics) on Play Stop.
    pub fn reset_play_state(&mut self) {
        self.frame_events.clear();
        self.ui_consumed_pointer = false;
        self.rebind_state = RebindListenState::Idle;
        self.haptics.stop_all();
        self.haptics.tick(0.0, self.backend.as_mut());
        for p in &mut self.players {
            p.reset_contexts_to_default(&self.asset);
        }
    }

    /// Synchronize legacy `engine_core::input::InputState` into `self.raw` (for zero-regression compatibility).
    pub fn sync_from_legacy(&mut self, legacy: &engine_core::input::InputState) {
        // Reconcile pressed/released keyboard keys
        let mut target_keys: HashSet<KeyCode> = HashSet::new();
        for tok in &legacy.pressed {
            if let Some(kc) = KeyCode::parse(tok) {
                target_keys.insert(kc);
            }
        }
        // Catch sub-frame taps that appear in `just_pressed` even if already released
        for tok in &legacy.just_pressed {
            if let Some(kc) = KeyCode::parse(tok) {
                if self.raw.keys_down.insert(kc) {
                    self.raw.keys_just_pressed.insert(kc);
                } else if !target_keys.contains(&kc) {
                    self.raw.keys_just_pressed.insert(kc);
                }
                self.raw.last_active_device = DeviceKind::Keyboard;
            }
        }
        let currently_down: Vec<KeyCode> = self.raw.keys_down.iter().copied().collect();
        for kc in currently_down {
            if !target_keys.contains(&kc) {
                self.raw.release_key(kc);
            }
        }
        for kc in target_keys {
            if !self.raw.keys_down.contains(&kc) {
                self.raw.press_key(kc);
            }
        }
        // Mouse buttons 0..3
        for i in 0..3 {
            if legacy.mouse_pressed[i] != self.raw.mouse_buttons[i] {
                self.raw.set_mouse_button(i, legacy.mouse_pressed[i]);
            }
            if legacy.mouse_just_pressed[i] {
                self.raw.mouse_just_pressed[i] = true;
                self.raw.last_active_device = DeviceKind::Mouse;
            }
            if legacy.mouse_just_released[i] {
                self.raw.mouse_just_released[i] = true;
            }
        }
        self.raw.mouse_pos = legacy.mouse_pos;
        if legacy.mouse_delta[0].abs() > 1e-4 || legacy.mouse_delta[1].abs() > 1e-4 {
            self.raw.mouse_delta = legacy.mouse_delta;
            self.raw.last_active_device = DeviceKind::Mouse;
        }
        if legacy.mouse_wheel.abs() > 1e-4 {
            self.raw.mouse_wheel = legacy.mouse_wheel;
            self.raw.last_active_device = DeviceKind::Mouse;
        }
        self.raw.cursor_locked = legacy.cursor_locked;
    }

    // ── Virtual / RPC Gamepad & Key Injection ──

    pub fn set_virtual_gamepad_connected(&mut self, slot: usize, connected: bool, name: Option<&str>) {
        if slot >= MAX_GAMEPADS {
            return;
        }
        self.virtual_gamepad_mask[slot] = connected;
        self.raw.gamepads[slot].connected = connected;
        if connected {
            self.raw.gamepads[slot].name = name
                .unwrap_or("Virtual Gamepad")
                .to_string();
            self.raw.last_active_device = DeviceKind::Gamepad;
        } else {
            self.raw.gamepads[slot] = GamepadState::default();
        }
    }

    pub fn set_virtual_gamepad_button(&mut self, slot: usize, button: GamepadButton, down: bool) {
        if slot >= MAX_GAMEPADS {
            return;
        }
        self.virtual_gamepad_mask[slot] = true;
        let gp = &mut self.raw.gamepads[slot];
        gp.connected = true;
        if gp.name.is_empty() {
            gp.name = format!("Virtual Gamepad #{}", slot + 1);
        }
        if down {
            gp.buttons.insert(button);
            self.raw.last_active_device = DeviceKind::Gamepad;
        } else {
            gp.buttons.remove(&button);
        }
    }

    pub fn set_virtual_gamepad_stick(&mut self, slot: usize, right: bool, x: f32, y: f32) {
        if slot >= MAX_GAMEPADS {
            return;
        }
        self.virtual_gamepad_mask[slot] = true;
        let gp = &mut self.raw.gamepads[slot];
        gp.connected = true;
        if gp.name.is_empty() {
            gp.name = format!("Virtual Gamepad #{}", slot + 1);
        }
        let v = [sanitize(x).clamp(-1.0, 1.0), sanitize(y).clamp(-1.0, 1.0)];
        if right {
            gp.right_stick = v;
        } else {
            gp.left_stick = v;
        }
        if v[0].abs() > 0.1 || v[1].abs() > 0.1 {
            self.raw.last_active_device = DeviceKind::Gamepad;
        }
    }

    pub fn set_virtual_gamepad_trigger(&mut self, slot: usize, right: bool, value: f32) {
        if slot >= MAX_GAMEPADS {
            return;
        }
        self.virtual_gamepad_mask[slot] = true;
        let gp = &mut self.raw.gamepads[slot];
        gp.connected = true;
        if gp.name.is_empty() {
            gp.name = format!("Virtual Gamepad #{}", slot + 1);
        }
        let v = sanitize(value).clamp(0.0, 1.0);
        if right {
            gp.right_trigger = v;
            if v >= 0.5 {
                gp.buttons.insert(GamepadButton::RightTrigger);
            } else {
                gp.buttons.remove(&GamepadButton::RightTrigger);
            }
        } else {
            gp.left_trigger = v;
            if v >= 0.5 {
                gp.buttons.insert(GamepadButton::LeftTrigger);
            } else {
                gp.buttons.remove(&GamepadButton::LeftTrigger);
            }
        }
        if v > 0.1 {
            self.raw.last_active_device = DeviceKind::Gamepad;
        }
    }

    pub fn set_virtual_channel(&mut self, name: impl Into<String>, value: [f32; 3]) {
        self.raw.virtual_channels.insert(
            name.into(),
            [sanitize(value[0]), sanitize(value[1]), sanitize(value[2])],
        );
    }

    // ── Interactive Rebinding ──

    pub fn begin_rebind(
        &mut self,
        player_index: u8,
        context: impl Into<String>,
        action: impl Into<String>,
        mapping_index: usize,
        timeout_sec: f32,
    ) {
        // Clear any stale edge triggers so keys pressed prior to entering rebind mode are never captured
        self.raw.clear_per_tick_edges();
        self.rebind_state = RebindListenState::Listening {
            player_index,
            context: context.into(),
            action: action.into(),
            mapping_index,
            timeout_sec: sanitize(timeout_sec).clamp(0.5, 60.0),
        };
    }

    pub fn cancel_rebind(&mut self) {
        self.rebind_state = RebindListenState::Canceled;
    }

    // ── Rumble / Haptics ──

    pub fn play_rumble(&mut self, player_index: u8, low_freq: f32, high_freq: f32, duration_sec: f32) {
        let slot = self.player(player_index).paired_gamepad;
        self.haptics.play(slot, low_freq, high_freq, duration_sec);
    }

    pub fn stop_rumble(&mut self, player_index: u8) {
        let slot = self.player(player_index).paired_gamepad;
        self.haptics.stop_slot(slot);
    }

    // ── Replay ──

    pub fn start_recording(&mut self, scene_name: impl Into<String>) {
        self.replay.start_recording(scene_name);
    }

    pub fn stop_recording(&mut self) -> InputReplayTrack {
        self.replay.stop_recording()
    }

    pub fn start_replay(&mut self, track: InputReplayTrack) {
        self.replay.start_playback(track);
    }

    pub fn stop_replay(&mut self) {
        self.replay.stop_playback();
    }

    // ── Core Tick Evaluation Pipeline ──

    /// Advance the Enhanced Input pipeline by `dt` seconds:
    /// 1. Poll hardware gamepads (or apply replay frame if playing).
    /// 2. Record raw frame if recording.
    /// 3. Handle interactive rebind listening (suppresses gameplay evaluation while capturing).
    /// 4. Auto-switch active `ControlScheme` per player based on active device.
    /// 5. Evaluate each player's IMC priority stack (Composites -> Modifiers -> Triggers -> Buffer -> Consume).
    /// 6. Step `HapticsScheduler` dual-motor rumble.
    pub fn tick(&mut self, dt: f32) {
        let dt = sanitize(dt).clamp(0.0, 0.25);
        self.frame_events.clear();

        // 1. Replay injection OR hardware gamepad polling
        let replay_active = self.replay.pre_tick(&mut self.raw);
        if !replay_active {
            self.backend
                .poll(&mut self.raw.gamepads, self.virtual_gamepad_mask);
        }

        // Detect gamepad activity for automatic ControlScheme switching
        for gp in &self.raw.gamepads {
            if gp.has_any_activity() {
                self.raw.last_active_device = DeviceKind::Gamepad;
                break;
            }
        }

        // 2. Record raw frame if recording
        self.replay.post_poll_record(dt, &self.raw);

        // 3. Interactive Rebinding listener
        if let RebindListenState::Listening {
            player_index,
            context,
            action,
            mapping_index,
            timeout_sec,
        } = self.rebind_state.clone()
        {
            let gp_slot = self.player(player_index).paired_gamepad;
            if self.raw.keys_just_pressed.contains(&KeyCode::Escape) {
                self.rebind_state = RebindListenState::Canceled;
            } else if let Some(captured) = self.raw.first_newly_pressed_key(gp_slot) {
                let new_src = InputBindingSource::Single(captured.clone());
                let pi = (player_index as usize).min(self.players.len().saturating_sub(1));
                let p = &mut self.players[pi];
                let conflicts = p.overrides.detect_conflicts(
                    &self.asset,
                    &context,
                    &new_src,
                    Some(mapping_index),
                );
                p.overrides
                    .set_override(context.clone(), action.clone(), mapping_index, new_src);
                self.rebind_state = RebindListenState::Completed {
                    context,
                    action,
                    mapping_index,
                    new_key: captured,
                    conflicts,
                };
            } else if timeout_sec - dt <= 0.0 {
                self.rebind_state = RebindListenState::Canceled;
            } else {
                self.rebind_state = RebindListenState::Listening {
                    player_index,
                    context,
                    action,
                    mapping_index,
                    timeout_sec: timeout_sec - dt,
                };
            }
            self.haptics.tick(dt, self.backend.as_mut());
            return;
        }

        // 4 & 5. Evaluate every player's IMC stack
        let asset = &self.asset;
        let raw = &self.raw;
        let ui_blocked = self.ui_consumed_pointer;

        for player in &mut self.players {
            // Update ControlScheme automatically from active device
            let player_gp_active = raw
                .gamepads
                .get(player.paired_gamepad)
                .map(GamepadState::has_any_activity)
                .unwrap_or(false);
            let active_dev = if player_gp_active {
                DeviceKind::Gamepad
            } else if player.receives_keyboard_mouse {
                raw.last_active_device
            } else {
                DeviceKind::Gamepad
            };
            if let Some(scheme) = asset
                .control_schemes
                .iter()
                .find(|s| s.devices.contains(&active_dev))
            {
                player.active_scheme = scheme.name.clone();
                player.glyph_style = scheme.glyph_style;
            }

            // Release any flushed keys once physically released
            player.flushed_keys.retain(|k| {
                let s = raw.sample_key(k, player.paired_gamepad);
                (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt() > 0.1
            });

            // Collect raw & mapping-modified values per action respecting IMC priority & key consumption
            let mut consumed_keys: HashSet<InputKey> = HashSet::new();
            let mut acc_values: HashMap<String, (InputValue, InputValue, Option<String>)> =
                HashMap::new();
            // Actions that have mapping-level triggers override or augment action-level triggers
            let mut mapping_triggers: HashMap<String, Vec<InputTrigger>> = HashMap::new();

            let active_ctxs = player.active_contexts.clone();
            let mut idx_slot = 0usize;
            while idx_slot < active_ctxs.len() {
                let cur_priority = active_ctxs[idx_slot].priority;
                let mut layer_consumed_keys: HashSet<InputKey> = HashSet::new();
                while idx_slot < active_ctxs.len() && active_ctxs[idx_slot].priority == cur_priority {
                    let slot = &active_ctxs[idx_slot];
                    idx_slot += 1;
                    let Some(imc) = asset.contexts.get(&slot.name) else {
                        continue;
                    };
                    for (m_idx, mapping) in imc.mappings.iter().enumerate() {
                        let Some(act_def) = asset.actions.get(&mapping.action) else {
                            continue;
                        };
                        let src = player
                            .effective_source(&slot.name, m_idx, &mapping.source)
                            .clone();

                        // Multi-player KBM isolation: non-KBM players ignore Keyboard/Mouse sources
                        if !player.receives_keyboard_mouse
                            && matches!(
                                src.primary_device_kind(),
                                DeviceKind::Keyboard | DeviceKind::Mouse
                            )
                        {
                            continue;
                        }

                        // UI pointer capture suppresses mouse button mappings
                        if ui_blocked
                            && matches!(
                                src,
                                InputBindingSource::Single(
                                    InputKey::MouseLeft | InputKey::MouseRight | InputKey::MouseMiddle
                                )
                            )
                        {
                            continue;
                        }

                        // Skip if any referenced key was already consumed by a STRICTLY higher-priority IMC or flushed
                        let ref_keys = src.referenced_keys();
                        if ref_keys
                            .iter()
                            .any(|k| consumed_keys.contains(*k) || player.flushed_keys.contains(*k))
                        {
                            continue;
                        }

                        let raw_val = sample_binding_source(&src, raw, player.paired_gamepad, act_def.value_type);
                        let m_states = player
                            .mapping_mod_states
                            .entry((slot.name.clone(), m_idx))
                            .or_default();
                        let mod_val = apply_modifiers(&mapping.modifiers, raw_val, dt, m_states)
                            .coerce(act_def.value_type);

                        let active_now = mod_val.magnitude() > 1e-4;
                        if active_now && act_def.consume_lower_priority {
                            for k in ref_keys {
                                layer_consumed_keys.insert(k.clone());
                            }
                        }

                        if !mapping.triggers.is_empty() {
                            mapping_triggers
                                .entry(mapping.action.clone())
                                .or_default()
                                .extend(mapping.triggers.iter().cloned());
                        }

                        acc_values
                            .entry(mapping.action.clone())
                            .and_modify(|(cur_mod, cur_raw, cur_ctx)| {
                                *cur_mod = cur_mod.combine_add(mod_val);
                                *cur_raw = cur_raw.combine_add(raw_val);
                                if active_now && cur_ctx.is_none() {
                                    *cur_ctx = Some(slot.name.clone());
                                }
                            })
                            .or_insert((
                                mod_val,
                                raw_val,
                                if active_now {
                                    Some(slot.name.clone())
                                } else {
                                    None
                                },
                            ));
                    }
                }
                consumed_keys.extend(layer_consumed_keys);
            }

            // Partition actions into Pass 1 (base actions) and Pass 2 (ChordedAction / Combo dependent actions)
            let mut pass1_actions = Vec::new();
            let mut pass2_actions = Vec::new();
            for (act_name, act_def) in &asset.actions {
                let extra_trigs = mapping_triggers.get(act_name);
                let is_dependent = act_def.triggers.iter().any(|t| {
                    matches!(
                        t,
                        InputTrigger::ChordedAction { .. } | InputTrigger::Combo { .. }
                    )
                }) || extra_trigs
                    .map(|v| {
                        v.iter().any(|t| {
                            matches!(
                                t,
                                InputTrigger::ChordedAction { .. } | InputTrigger::Combo { .. }
                            )
                        })
                    })
                    .unwrap_or(false);
                if is_dependent {
                    pass2_actions.push(act_name.clone());
                } else {
                    pass1_actions.push(act_name.clone());
                }
            }

            let mut resolved_briefs: HashMap<String, ResolvedActionBrief> = HashMap::new();

            for pass in [&pass1_actions, &pass2_actions] {
                for act_name in pass {
                    let Some(act_def) = asset.actions.get(act_name) else {
                        continue;
                    };
                    let (pre_action_val, raw_val, src_ctx) = acc_values
                        .get(act_name)
                        .cloned()
                        .unwrap_or((
                            InputValue::zero(act_def.value_type),
                            InputValue::zero(act_def.value_type),
                            None,
                        ));

                    // Apply Action-level modifiers
                    let a_mod_states = player.action_mod_states.entry(act_name.clone()).or_default();
                    let final_val = apply_modifiers(&act_def.modifiers, pre_action_val, dt, a_mod_states)
                        .coerce(act_def.value_type);

                    // Build effective trigger list (action triggers + mapping triggers; default Down)
                    let mut triggers: Vec<InputTrigger> = Vec::new();
                    if let Some(mt) = mapping_triggers.get(act_name) {
                        triggers.extend(mt.iter().cloned());
                    }
                    triggers.extend(act_def.triggers.iter().cloned());
                    if triggers.is_empty() {
                        triggers.push(InputTrigger::default());
                    }

                    let t_states = player.action_trig_states.entry(act_name.clone()).or_default();
                    if t_states.len() < triggers.len() {
                        t_states.resize_with(triggers.len(), TriggerRuntimeState::default);
                    }

                    // Separate blockers (ChordedAction) from primary triggers
                    let mut blocker_ok = true;
                    let mut has_primary = false;
                    let mut best_event = TriggerEvent::None;
                    let mut started_any = false;
                    let mut max_ongoing_time = 0.0f32;

                    for (ti, trig) in triggers.iter().enumerate() {
                        let res = trig.evaluate(final_val, dt, &mut t_states[ti], &resolved_briefs);
                        if trig.is_blocker() {
                            if res.event != TriggerEvent::Triggered {
                                blocker_ok = false;
                            }
                        } else {
                            has_primary = true;
                            started_any |= res.started_this_tick;
                            max_ongoing_time = max_ongoing_time.max(res.ongoing_time);
                            best_event = combine_trigger_events(best_event, res.event);
                        }
                    }

                    if !has_primary {
                        // Only ChordedAction present -> evaluate default Down gated by blocker
                        let act = final_val.is_actuated(0.5);
                        best_event = if act && blocker_ok {
                            TriggerEvent::Triggered
                        } else {
                            TriggerEvent::None
                        };
                    } else if !blocker_ok {
                        // Blocker prevents Triggered/Started/Ongoing
                        if matches!(
                            best_event,
                            TriggerEvent::Triggered | TriggerEvent::Started | TriggerEvent::Ongoing
                        ) {
                            best_event = TriggerEvent::None;
                            started_any = false;
                        }
                    }

                    let prev = player.actions.get(act_name).cloned().unwrap_or_default();
                    let triggered = best_event == TriggerEvent::Triggered;
                    let started = best_event == TriggerEvent::Started || started_any;
                    let ongoing = best_event == TriggerEvent::Ongoing;
                    let completed = best_event == TriggerEvent::Completed;
                    let canceled = best_event == TriggerEvent::Canceled;

                    let elapsed_triggered_sec = if triggered {
                        prev.elapsed_triggered_sec + dt
                    } else {
                        0.0
                    };
                    let mut buffer_remaining_sec = (prev.buffer_remaining_sec - dt).max(0.0);
                    if triggered && act_def.buffer_window_sec > 0.0 {
                        buffer_remaining_sec = act_def.buffer_window_sec;
                    }

                    let state = ActionRuntimeState {
                        value: final_val,
                        raw_value: raw_val,
                        event: best_event,
                        triggered,
                        started,
                        ongoing,
                        completed,
                        canceled,
                        elapsed_ongoing_sec: max_ongoing_time,
                        elapsed_triggered_sec,
                        buffer_remaining_sec,
                        source_context: src_ctx,
                    };

                    resolved_briefs.insert(
                        act_name.clone(),
                        ResolvedActionBrief {
                            event: best_event,
                            triggered,
                            started,
                            completed,
                        },
                    );

                    if best_event != TriggerEvent::None {
                        self.frame_events.push(ActionEvent {
                            player_index: player.player_index,
                            action: act_name.clone(),
                            event: best_event,
                            value: final_val,
                            elapsed_ongoing_sec: max_ongoing_time,
                            elapsed_triggered_sec,
                        });
                    }

                    player.actions.insert(act_name.clone(), state);
                }
            }
        }

        // 6. Step dual-motor haptics
        self.haptics.tick(dt, self.backend.as_mut());
        // Reset per-tick UI consumption flag after evaluation
        self.ui_consumed_pointer = false;
    }

    /// Clear per-tick edge triggers (`just_pressed`, `mouse_delta`, `mouse_wheel`) after consumers read them.
    pub fn clear_edge_triggers(&mut self) {
        self.raw.clear_per_tick_edges();
    }

    /// Build a JSON inspection snapshot for `engine.input_inspect` / `splax input inspect`.
    pub fn inspect_json(&self, player_index: Option<u8>) -> serde_json::Value {
        let players_json: Vec<serde_json::Value> = self
            .players
            .iter()
            .filter(|p| player_index.map(|i| i == p.player_index).unwrap_or(p.player_index == 0))
            .map(|p| {
                let actions_map: serde_json::Map<String, serde_json::Value> = p
                    .actions
                    .iter()
                    .map(|(k, st)| {
                        (
                            k.clone(),
                            serde_json::json!({
                                "value": st.value.raw,
                                "value_type": st.value.value_type,
                                "event": st.event.as_str(),
                                "triggered": st.triggered,
                                "started": st.started,
                                "ongoing": st.ongoing,
                                "completed": st.completed,
                                "canceled": st.canceled,
                                "elapsed_ongoing_sec": st.elapsed_ongoing_sec,
                                "elapsed_triggered_sec": st.elapsed_triggered_sec,
                                "buffer_remaining_sec": st.buffer_remaining_sec,
                                "prompt": p.binding_display(&self.asset, k),
                                "source_context": st.source_context,
                            }),
                        )
                    })
                    .collect();
                serde_json::json!({
                    "player_index": p.player_index,
                    "paired_gamepad": p.paired_gamepad,
                    "active_scheme": p.active_scheme,
                    "active_contexts": p.active_contexts,
                    "overrides_count": p.overrides.entries.len(),
                    "actions": actions_map,
                })
            })
            .collect();

        let gamepads_json: Vec<serde_json::Value> = self
            .raw
            .gamepads
            .iter()
            .enumerate()
            .map(|(slot, gp)| {
                serde_json::json!({
                    "slot": slot,
                    "connected": gp.connected,
                    "name": gp.name,
                    "left_stick": gp.left_stick,
                    "right_stick": gp.right_stick,
                    "left_trigger": gp.left_trigger,
                    "right_trigger": gp.right_trigger,
                    "buttons_down": gp.buttons.len(),
                })
            })
            .collect();

        serde_json::json!({
            "backend": self.backend.backend_name(),
            "schema_version": self.asset.schema_version,
            "action_count": self.asset.actions.len(),
            "context_count": self.asset.contexts.len(),
            "rebind_state": self.rebind_state,
            "replay": {
                "recording": self.replay.recording,
                "recorded_frames": self.replay.recorded.frames.len(),
                "playing": self.replay.is_playing(),
                "play_cursor": self.replay.play_cursor,
            },
            "gamepads": gamepads_json,
            "players": players_json,
        })
    }
}

fn combine_trigger_events(a: TriggerEvent, b: TriggerEvent) -> TriggerEvent {
    let rank = |e: TriggerEvent| -> u8 {
        match e {
            TriggerEvent::None => 0,
            TriggerEvent::Canceled => 1,
            TriggerEvent::Completed => 2,
            TriggerEvent::Ongoing => 3,
            TriggerEvent::Started => 4,
            TriggerEvent::Triggered => 5,
        }
    };
    if rank(b) > rank(a) { b } else { a }
}

fn sample_binding_source(
    src: &InputBindingSource,
    raw: &RawDeviceState,
    gp_slot: usize,
    target_type: InputValueType,
) -> InputValue {
    match src {
        InputBindingSource::Single(key) => {
            let v = raw.sample_key(key, gp_slot);
            InputValue {
                value_type: target_type,
                raw: v,
            }
            .coerce(target_type)
        }
        InputBindingSource::Axis1DComposite { negative, positive } => {
            let n = raw.sample_key(negative, gp_slot)[0];
            let p = raw.sample_key(positive, gp_slot)[0];
            InputValue::axis1d(p - n).coerce(target_type)
        }
        InputBindingSource::Vector2DComposite {
            up,
            down,
            left,
            right,
            normalize,
        } => {
            let mut x = raw.sample_key(right, gp_slot)[0] - raw.sample_key(left, gp_slot)[0];
            let mut y = raw.sample_key(up, gp_slot)[0] - raw.sample_key(down, gp_slot)[0];
            if *normalize {
                let len = (x * x + y * y).sqrt();
                if len > 1.0 {
                    x /= len;
                    y /= len;
                }
            }
            InputValue::axis2d(x, y).coerce(target_type)
        }
        InputBindingSource::Vector3DComposite {
            up,
            down,
            left,
            right,
            forward,
            backward,
            normalize,
        } => {
            let mut x = raw.sample_key(right, gp_slot)[0] - raw.sample_key(left, gp_slot)[0];
            let mut y = raw.sample_key(up, gp_slot)[0] - raw.sample_key(down, gp_slot)[0];
            let mut z = raw.sample_key(forward, gp_slot)[0] - raw.sample_key(backward, gp_slot)[0];
            if *normalize {
                let len = (x * x + y * y + z * z).sqrt();
                if len > 1.0 {
                    x /= len;
                    y /= len;
                    z /= len;
                }
            }
            InputValue::axis3d(x, y, z).coerce(target_type)
        }
        InputBindingSource::ButtonWithModifiers { button, modifiers } => {
            let all_mods = modifiers
                .iter()
                .all(|m| raw.sample_key(m, gp_slot)[0] >= 0.5);
            if !all_mods {
                return InputValue::zero(target_type);
            }
            let v = raw.sample_key(button, gp_slot);
            InputValue {
                value_type: target_type,
                raw: v,
            }
            .coerce(target_type)
        }
    }
}
