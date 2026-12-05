use crate::device::{GamepadState, MAX_GAMEPADS, RawDeviceState};
use crate::keys::KeyCode;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const REPLAY_SCHEMA_VERSION: u32 = 1;

/// One deterministic fixed-tick input frame for recording & bit-exact playback (`.splaxreplay`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputReplayFrame {
    pub tick: u64,
    pub dt: f32,
    #[serde(default)]
    pub keys_down: Vec<KeyCode>,
    #[serde(default)]
    pub mouse_buttons: [bool; 5],
    #[serde(default)]
    pub mouse_pos: [f32; 2],
    #[serde(default)]
    pub mouse_delta: [f32; 2],
    #[serde(default)]
    pub mouse_wheel: f32,
    #[serde(default)]
    pub gamepads: Vec<(usize, GamepadState)>,
    #[serde(default)]
    pub virtual_channels: BTreeMap<String, [f32; 3]>,
}

/// Complete deterministic input replay track (`.splaxreplay`, JSON or RON).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputReplayTrack {
    #[serde(default = "default_replay_ver")]
    pub schema_version: u32,
    #[serde(default)]
    pub scene_name: String,
    #[serde(default)]
    pub frames: Vec<InputReplayFrame>,
}

fn default_replay_ver() -> u32 {
    REPLAY_SCHEMA_VERSION
}

impl InputReplayTrack {
    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize InputReplayTrack: {e}"))
    }

    pub fn from_json_or_ron(text: &str) -> Result<Self, String> {
        serde_json::from_str::<Self>(text)
            .or_else(|j| ron::from_str::<Self>(text).map_err(|r| format!("JSON: {j}; RON: {r}")))
    }

    pub fn capture_frame(tick: u64, dt: f32, raw: &RawDeviceState) -> InputReplayFrame {
        let mut keys_down: Vec<KeyCode> = raw.keys_down.iter().copied().collect();
        keys_down.sort();
        let mut gamepads = Vec::new();
        for (slot, gp) in raw.gamepads.iter().enumerate() {
            if gp.connected {
                gamepads.push((slot, gp.clone()));
            }
        }
        let virtual_channels: BTreeMap<String, [f32; 3]> = raw
            .virtual_channels
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        InputReplayFrame {
            tick,
            dt,
            keys_down,
            mouse_buttons: raw.mouse_buttons,
            mouse_pos: raw.mouse_pos,
            mouse_delta: raw.mouse_delta,
            mouse_wheel: raw.mouse_wheel,
            gamepads,
            virtual_channels,
        }
    }

    pub fn apply_frame(frame: &InputReplayFrame, raw: &mut RawDeviceState) {
        let prev_keys = raw.keys_down.clone();
        let prev_mouse = raw.mouse_buttons;
        raw.keys_down.clear();
        raw.keys_just_pressed.clear();
        raw.keys_just_released.clear();
        for &kc in &frame.keys_down {
            raw.keys_down.insert(kc);
            if !prev_keys.contains(&kc) {
                raw.keys_just_pressed.insert(kc);
            }
        }
        for kc in prev_keys {
            if !raw.keys_down.contains(&kc) {
                raw.keys_just_released.insert(kc);
            }
        }
        for i in 0..5 {
            raw.mouse_just_pressed[i] = frame.mouse_buttons[i] && !prev_mouse[i];
            raw.mouse_just_released[i] = !frame.mouse_buttons[i] && prev_mouse[i];
            raw.mouse_buttons[i] = frame.mouse_buttons[i];
        }
        raw.mouse_pos = frame.mouse_pos;
        raw.mouse_delta = frame.mouse_delta;
        raw.mouse_wheel = frame.mouse_wheel;
        for slot in 0..MAX_GAMEPADS {
            raw.gamepads[slot] = GamepadState::default();
        }
        for (slot, gp) in &frame.gamepads {
            if *slot < MAX_GAMEPADS {
                raw.gamepads[*slot] = gp.clone();
            }
        }
        raw.virtual_channels.clear();
        for (k, v) in &frame.virtual_channels {
            raw.virtual_channels.insert(k.clone(), *v);
        }
    }
}

/// Active recorder/replayer state embedded in `EnhancedInputEngine`.
#[derive(Clone, Debug, Default)]
pub struct ReplayController {
    pub recording: bool,
    pub recorded: InputReplayTrack,
    pub playing: Option<InputReplayTrack>,
    pub play_cursor: usize,
    pub tick_counter: u64,
}

impl ReplayController {
    pub fn start_recording(&mut self, scene_name: impl Into<String>) {
        self.playing = None;
        self.play_cursor = 0;
        self.tick_counter = 0;
        self.recording = true;
        self.recorded = InputReplayTrack {
            schema_version: REPLAY_SCHEMA_VERSION,
            scene_name: scene_name.into(),
            frames: Vec::new(),
        };
    }

    pub fn stop_recording(&mut self) -> InputReplayTrack {
        self.recording = false;
        self.recorded.clone()
    }

    pub fn start_playback(&mut self, track: InputReplayTrack) {
        self.recording = false;
        self.play_cursor = 0;
        self.playing = Some(track);
    }

    pub fn stop_playback(&mut self) {
        self.playing = None;
        self.play_cursor = 0;
    }

    pub fn is_playing(&self) -> bool {
        self.playing.is_some()
    }

    /// Inject next replay frame if playing; returns `true` when replay drove this tick.
    pub fn pre_tick(&mut self, raw: &mut RawDeviceState) -> bool {
        if let Some(ref track) = self.playing {
            if self.play_cursor < track.frames.len() {
                InputReplayTrack::apply_frame(&track.frames[self.play_cursor], raw);
                self.play_cursor += 1;
                return true;
            } else {
                self.playing = None;
                self.play_cursor = 0;
            }
        }
        false
    }

    /// Record raw frame after polling if recording is enabled.
    pub fn post_poll_record(&mut self, dt: f32, raw: &RawDeviceState) {
        if self.recording {
            let f = InputReplayTrack::capture_frame(self.tick_counter, dt, raw);
            self.recorded.frames.push(f);
            self.tick_counter += 1;
        }
    }
}
