//! Portable multi-touch & virtual twin-stick / button overlay state for Web Mobile, Android, and iOS.
//!
//! Converts raw touch events (`Start` / `Move` / `End` / `Cancel`) into normalized virtual gamepad
//! axes & buttons that feed directly into `EnhancedInputEngine` (`RawDeviceState`), so gameplay
//! scripts work identically across Keyboard/Mouse, Gamepad, and Touchscreens with zero glue code.

use crate::device::RawDeviceState;
use crate::keys::GamepadButton;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TouchPhase {
    Started,
    Moved,
    Ended,
    Cancelled,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TouchPoint {
    pub id: u64,
    /// Normalized viewport position in `[0.0, 1.0]`.
    pub pos_norm: [f32; 2],
    pub start_norm: [f32; 2],
    pub delta_norm: [f32; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VirtualStickConfig {
    /// Horizontal viewport split dividing left movement stick from right look area (default 0.5).
    pub split_x: f32,
    /// Maximum stick drag radius in normalized viewport height units (default 0.14).
    pub max_radius: f32,
    /// Radial deadzone in `[0, 1]` (default 0.12).
    pub deadzone: f32,
    /// Right-side look sensitivity multiplier.
    pub look_sensitivity: f32,
}

impl Default for VirtualStickConfig {
    fn default() -> Self {
        Self {
            split_x: 0.45,
            max_radius: 0.14,
            deadzone: 0.12,
            look_sensitivity: 2.5,
        }
    }
}

/// Unified virtual touch controller feeding directly into `RawDeviceState` gamepad slot 0.
#[derive(Clone, Debug, Default)]
pub struct TouchInputState {
    pub config: VirtualStickConfig,
    touches: BTreeMap<u64, TouchPoint>,
    left_stick_touch: Option<u64>,
    right_look_touch: Option<u64>,
    pub move_axis: [f32; 2],
    pub look_delta: [f32; 2],
    virtual_buttons: BTreeMap<GamepadButton, bool>,
}

impl TouchInputState {
    pub fn new(config: VirtualStickConfig) -> Self {
        Self {
            config,
            ..Default::default()
        }
    }

    pub fn on_touch(&mut self, id: u64, phase: TouchPhase, x_norm: f32, y_norm: f32) {
        let x = x_norm.clamp(0.0, 1.0);
        let y = y_norm.clamp(0.0, 1.0);
        match phase {
            TouchPhase::Started => {
                let pt = TouchPoint {
                    id,
                    pos_norm: [x, y],
                    start_norm: [x, y],
                    delta_norm: [0.0, 0.0],
                };
                self.touches.insert(id, pt);
                if x <= self.config.split_x && self.left_stick_touch.is_none() {
                    self.left_stick_touch = Some(id);
                } else if x > self.config.split_x && self.right_look_touch.is_none() {
                    self.right_look_touch = Some(id);
                }
            }
            TouchPhase::Moved => {
                if let Some(pt) = self.touches.get_mut(&id) {
                    let dx = x - pt.pos_norm[0];
                    let dy = y - pt.pos_norm[1];
                    pt.pos_norm = [x, y];
                    pt.delta_norm = [dx, dy];
                    if self.right_look_touch == Some(id) {
                        self.look_delta[0] += dx * self.config.look_sensitivity;
                        self.look_delta[1] += dy * self.config.look_sensitivity;
                    }
                }
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                self.touches.remove(&id);
                if self.left_stick_touch == Some(id) {
                    self.left_stick_touch = None;
                    self.move_axis = [0.0, 0.0];
                }
                if self.right_look_touch == Some(id) {
                    self.right_look_touch = None;
                }
            }
        }
        self.recompute_left_stick();
    }

    pub fn set_virtual_button(&mut self, button: GamepadButton, pressed: bool) {
        if pressed {
            self.virtual_buttons.insert(button, true);
        } else {
            self.virtual_buttons.remove(&button);
        }
    }

    pub fn active_touch_count(&self) -> usize {
        self.touches.len()
    }

    fn recompute_left_stick(&mut self) {
        let Some(id) = self.left_stick_touch else {
            self.move_axis = [0.0, 0.0];
            return;
        };
        let Some(pt) = self.touches.get(&id) else {
            self.move_axis = [0.0, 0.0];
            return;
        };
        let radius = self.config.max_radius.max(0.02);
        let raw_x = (pt.pos_norm[0] - pt.start_norm[0]) / radius;
        // Screen Y grows downward; stick Y grows upward
        let raw_y = -(pt.pos_norm[1] - pt.start_norm[1]) / radius;
        let len = (raw_x * raw_x + raw_y * raw_y).sqrt();
        if len <= self.config.deadzone {
            self.move_axis = [0.0, 0.0];
        } else {
            let clamped = len.min(1.0);
            let norm = (clamped - self.config.deadzone) / (1.0 - self.config.deadzone).max(0.01);
            self.move_axis = [(raw_x / len) * norm, (raw_y / len) * norm];
        }
    }

    /// Apply current virtual touch stick & buttons onto `RawDeviceState` (gamepad 0) and consume per-frame look delta.
    pub fn apply_to_raw_state(&mut self, raw: &mut RawDeviceState) {
        let has_touch_activity = self.left_stick_touch.is_some()
            || self.right_look_touch.is_some()
            || !self.virtual_buttons.is_empty()
            || self.look_delta[0].abs() > 1e-5
            || self.look_delta[1].abs() > 1e-5;
        if !has_touch_activity {
            return;
        }
        let gp = &mut raw.gamepads[0];
        gp.connected = true;
        if self.left_stick_touch.is_some() {
            gp.left_stick = self.move_axis;
        }
        if self.look_delta[0].abs() > 1e-5 || self.look_delta[1].abs() > 1e-5 {
            gp.right_stick = [
                self.look_delta[0].clamp(-1.0, 1.0),
                (-self.look_delta[1]).clamp(-1.0, 1.0),
            ];
            self.look_delta = [0.0, 0.0];
        }
        for (&btn, &pressed) in &self.virtual_buttons {
            if pressed {
                gp.buttons.insert(btn);
            }
        }
    }
}
