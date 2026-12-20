use std::collections::HashSet;

/// Lightweight normalized keyboard & mouse input state shared across Studio, Player, CLI, and headless Luau scripts.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    pub pressed: HashSet<String>,
    pub just_pressed: HashSet<String>,
    pub just_released: HashSet<String>,
    /// Per-render-frame edge triggers consumed by high-FPS `on_frame` without stealing fixed-tick edges.
    pub frame_just_pressed: HashSet<String>,
    pub frame_just_released: HashSet<String>,
    /// Current mouse cursor position in viewport logical pixels `[x, y]`.
    pub mouse_pos: [f32; 2],
    /// Accumulated mouse movement delta since previous fixed tick `[dx, dy]`.
    pub mouse_delta: [f32; 2],
    /// Accumulated mouse movement delta for the current render frame `[dx, dy]`.
    pub frame_mouse_delta: [f32; 2],
    /// Accumulated mouse scroll wheel delta since previous fixed tick (positive = up).
    pub mouse_wheel: f32,
    /// Accumulated mouse scroll wheel delta for the current render frame (positive = up).
    pub frame_mouse_wheel: f32,
    /// Mouse button states `[left, right, middle]`.
    pub mouse_pressed: [bool; 3],
    /// Per-tick mouse button press edge triggers `[left, right, middle]`.
    pub mouse_just_pressed: [bool; 3],
    /// Per-tick mouse button release edge triggers `[left, right, middle]`.
    pub mouse_just_released: [bool; 3],
    /// Per-render-frame mouse button edge triggers `[left, right, middle]`.
    pub frame_mouse_just_pressed: [bool; 3],
    pub frame_mouse_just_released: [bool; 3],
    /// Logic-layer requested cursor lock state (written by `ctx.input.set_cursor_locked(bool)`).
    pub cursor_lock_requested: bool,
    /// One-shot logic-layer intent to capture/lock cursor on the next user click gesture (Desktop & Web).
    pub cursor_relock_on_next_click: bool,
    /// Effective OS/browser cursor lock state (written ONLY by the host window/canvas; read-only to scripts).
    pub cursor_locked: bool,
    /// One-shot edge flag emitted when a host click gesture was consumed to capture/re-lock the cursor (fixed-tick channel).
    pub cursor_capture_clicked: bool,
    /// One-shot edge flag emitted when a host click gesture was consumed to capture/re-lock the cursor (per-frame channel).
    pub frame_cursor_capture_clicked: bool,
}

impl InputState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn press_key(&mut self, key: &str) {
        let norm = key.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return;
        }
        if self.pressed.insert(norm.clone()) {
            self.just_pressed.insert(norm.clone());
            self.frame_just_pressed.insert(norm.clone());
        }
        match norm.as_str() {
            "mouse_left" => {
                if !self.mouse_pressed[0] {
                    self.mouse_just_pressed[0] = true;
                    self.frame_mouse_just_pressed[0] = true;
                }
                self.mouse_pressed[0] = true;
            }
            "mouse_right" => {
                if !self.mouse_pressed[1] {
                    self.mouse_just_pressed[1] = true;
                    self.frame_mouse_just_pressed[1] = true;
                }
                self.mouse_pressed[1] = true;
            }
            "mouse_middle" => {
                if !self.mouse_pressed[2] {
                    self.mouse_just_pressed[2] = true;
                    self.frame_mouse_just_pressed[2] = true;
                }
                self.mouse_pressed[2] = true;
            }
            _ => {}
        }
    }

    pub fn release_key(&mut self, key: &str) {
        let norm = key.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return;
        }
        if self.pressed.remove(&norm) {
            self.just_released.insert(norm.clone());
            self.frame_just_released.insert(norm.clone());
        }
        match norm.as_str() {
            "mouse_left" => {
                if self.mouse_pressed[0] {
                    self.mouse_just_released[0] = true;
                    self.frame_mouse_just_released[0] = true;
                }
                self.mouse_pressed[0] = false;
            }
            "mouse_right" => {
                if self.mouse_pressed[1] {
                    self.mouse_just_released[1] = true;
                    self.frame_mouse_just_released[1] = true;
                }
                self.mouse_pressed[1] = false;
            }
            "mouse_middle" => {
                if self.mouse_pressed[2] {
                    self.mouse_just_released[2] = true;
                    self.frame_mouse_just_released[2] = true;
                }
                self.mouse_pressed[2] = false;
            }
            _ => {}
        }
    }

    pub fn set_mouse_pos(&mut self, x: f32, y: f32) {
        if x.is_finite() && y.is_finite() {
            let dx = x - self.mouse_pos[0];
            let dy = y - self.mouse_pos[1];
            self.mouse_pos = [x, y];
            self.mouse_delta[0] += dx;
            self.mouse_delta[1] += dy;
            self.frame_mouse_delta[0] += dx;
            self.frame_mouse_delta[1] += dy;
        }
    }

    /// Update absolute cursor position baseline WITHOUT accumulating movement deltas
    /// (used when centering cursor during lock or on the first absolute `CursorMoved` after unlocking).
    pub fn set_mouse_pos_silent(&mut self, x: f32, y: f32) {
        if x.is_finite() && y.is_finite() {
            self.mouse_pos = [x, y];
        }
    }

    pub fn add_mouse_delta(&mut self, dx: f32, dy: f32) {
        if dx.is_finite() && dy.is_finite() {
            self.mouse_delta[0] += dx;
            self.mouse_delta[1] += dy;
            self.frame_mouse_delta[0] += dx;
            self.frame_mouse_delta[1] += dy;
        }
    }

    pub fn add_mouse_wheel(&mut self, delta: f32) {
        if delta.is_finite() {
            self.mouse_wheel += delta;
            self.frame_mouse_wheel += delta;
        }
    }

    /// Emit a one-shot cursor capture click notification to both per-frame and fixed-tick channels.
    pub fn record_cursor_capture_click(&mut self) {
        self.cursor_capture_clicked = true;
        self.frame_cursor_capture_clicked = true;
    }

    pub fn set_mouse_button(&mut self, button_idx: usize, down: bool) {
        if button_idx >= 3 {
            return;
        }
        let key_name = match button_idx {
            0 => "mouse_left",
            1 => "mouse_right",
            _ => "mouse_middle",
        };
        if down {
            self.press_key(key_name);
        } else {
            self.release_key(key_name);
        }
    }

    pub fn is_pressed(&self, key: &str) -> bool {
        self.pressed.contains(&key.trim().to_ascii_lowercase())
    }

    pub fn is_just_pressed(&self, key: &str) -> bool {
        self.just_pressed.contains(&key.trim().to_ascii_lowercase())
    }

    pub fn is_just_released(&self, key: &str) -> bool {
        self.just_released.contains(&key.trim().to_ascii_lowercase())
    }

    /// Clear ONLY per-render-frame deltas & edge triggers after `on_frame` consumes them
    /// (leaves fixed-tick edges and deltas intact for `on_tick` / KCC).
    pub fn clear_frame_edges(&mut self) {
        self.frame_just_pressed.clear();
        self.frame_just_released.clear();
        self.frame_mouse_delta = [0.0, 0.0];
        self.frame_mouse_wheel = 0.0;
        self.frame_mouse_just_pressed = [false; 3];
        self.frame_mouse_just_released = [false; 3];
        self.frame_cursor_capture_clicked = false;
    }

    /// Clear per-tick edge triggers (`just_pressed` / `just_released` / mouse delta & wheel) after consumption.
    pub fn clear_edge_triggers(&mut self) {
        self.just_pressed.clear();
        self.just_released.clear();
        self.mouse_delta = [0.0, 0.0];
        self.mouse_wheel = 0.0;
        self.mouse_just_pressed = [false; 3];
        self.mouse_just_released = [false; 3];
        self.cursor_capture_clicked = false;
    }

    /// Clear transient held keys, buttons, deltas, and effective lock state while preserving
    /// logic-layer `cursor_lock_requested` (used when Studio UI temporarily takes keyboard focus).
    pub fn clear_transient_input(&mut self) {
        self.pressed.clear();
        self.just_pressed.clear();
        self.just_released.clear();
        self.frame_just_pressed.clear();
        self.frame_just_released.clear();
        self.mouse_delta = [0.0, 0.0];
        self.frame_mouse_delta = [0.0, 0.0];
        self.mouse_wheel = 0.0;
        self.frame_mouse_wheel = 0.0;
        self.mouse_pressed = [false; 3];
        self.mouse_just_pressed = [false; 3];
        self.mouse_just_released = [false; 3];
        self.frame_mouse_just_pressed = [false; 3];
        self.frame_mouse_just_released = [false; 3];
        self.cursor_capture_clicked = false;
        self.frame_cursor_capture_clicked = false;
        self.cursor_locked = false;
    }

    pub fn clear_all(&mut self) {
        self.clear_transient_input();
        self.cursor_lock_requested = false;
        self.cursor_relock_on_next_click = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_state_dual_channel_edges_silent_mouse_and_clear_transient() {
        let mut inp = InputState::new();
        // Fast press + release within a single zero-tick frame
        inp.press_key("KeyE");
        inp.release_key("KeyE");
        inp.add_mouse_delta(12.0, -4.0);
        inp.add_mouse_wheel(1.5);
        inp.record_cursor_capture_click();

        // Frame phase observes all edges & deltas
        assert!(inp.frame_just_pressed.contains("keye"));
        assert!(inp.frame_just_released.contains("keye"));
        assert_eq!(inp.frame_mouse_delta, [12.0, -4.0]);
        assert_eq!(inp.frame_mouse_wheel, 1.5);
        assert!(inp.frame_cursor_capture_clicked);

        // Clearing frame edges after zero-tick frame does NOT lose fixed-tick edges!
        inp.clear_frame_edges();
        assert!(inp.frame_just_pressed.is_empty());
        assert_eq!(inp.frame_mouse_delta, [0.0, 0.0]);
        assert!(!inp.frame_cursor_capture_clicked);

        // Two more zero-tick frames: frame channel stays clean, fixed channel still retains events
        for _ in 0..2 {
            assert!(inp.frame_just_pressed.is_empty());
            inp.clear_frame_edges();
        }
        assert!(inp.just_pressed.contains("keye"));
        assert!(inp.just_released.contains("keye"));
        assert_eq!(inp.mouse_delta, [12.0, -4.0]);
        assert!(inp.cursor_capture_clicked);

        // Fixed tick 1 consumes fixed edges; tick 2 sees clean edges
        inp.clear_edge_triggers();
        assert!(inp.just_pressed.is_empty());
        assert_eq!(inp.mouse_delta, [0.0, 0.0]);
        assert!(!inp.cursor_capture_clicked);

        // Silent mouse reset produces zero delta spike
        inp.set_mouse_pos_silent(400.0, 300.0);
        assert_eq!(inp.mouse_pos, [400.0, 300.0]);
        assert_eq!(inp.mouse_delta, [0.0, 0.0]);
        assert_eq!(inp.frame_mouse_delta, [0.0, 0.0]);
        // Subsequent cursor move computes delta from silent baseline
        inp.set_mouse_pos(410.0, 295.0);
        assert_eq!(inp.frame_mouse_delta, [10.0, -5.0]);

        // clear_transient_input preserves logic request while resetting effective lock
        inp.cursor_lock_requested = true;
        inp.cursor_relock_on_next_click = true;
        inp.cursor_locked = true;
        inp.clear_transient_input();
        assert!(inp.cursor_lock_requested);
        assert!(inp.cursor_relock_on_next_click);
        assert!(!inp.cursor_locked);
    }
}
