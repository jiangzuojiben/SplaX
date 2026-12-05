use std::collections::HashSet;

/// Lightweight normalized keyboard & mouse input state shared across Studio, Player, CLI, and headless Luau scripts.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    pub pressed: HashSet<String>,
    pub just_pressed: HashSet<String>,
    pub just_released: HashSet<String>,
    /// Current mouse cursor position in viewport logical pixels `[x, y]`.
    pub mouse_pos: [f32; 2],
    /// Accumulated mouse movement delta since previous tick `[dx, dy]`.
    pub mouse_delta: [f32; 2],
    /// Accumulated mouse scroll wheel delta since previous tick (positive = up).
    pub mouse_wheel: f32,
    /// Mouse button states `[left, right, middle]`.
    pub mouse_pressed: [bool; 3],
    /// Per-tick mouse button press edge triggers `[left, right, middle]`.
    pub mouse_just_pressed: [bool; 3],
    /// Per-tick mouse button release edge triggers `[left, right, middle]`.
    pub mouse_just_released: [bool; 3],
    /// Requested cursor lock state (honored by `splax-player` / `splax-studio` Play Viewport).
    pub cursor_locked: bool,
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
        }
        match norm.as_str() {
            "mouse_left" => {
                if !self.mouse_pressed[0] {
                    self.mouse_just_pressed[0] = true;
                }
                self.mouse_pressed[0] = true;
            }
            "mouse_right" => {
                if !self.mouse_pressed[1] {
                    self.mouse_just_pressed[1] = true;
                }
                self.mouse_pressed[1] = true;
            }
            "mouse_middle" => {
                if !self.mouse_pressed[2] {
                    self.mouse_just_pressed[2] = true;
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
        }
        match norm.as_str() {
            "mouse_left" => {
                if self.mouse_pressed[0] {
                    self.mouse_just_released[0] = true;
                }
                self.mouse_pressed[0] = false;
            }
            "mouse_right" => {
                if self.mouse_pressed[1] {
                    self.mouse_just_released[1] = true;
                }
                self.mouse_pressed[1] = false;
            }
            "mouse_middle" => {
                if self.mouse_pressed[2] {
                    self.mouse_just_released[2] = true;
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
        }
    }

    pub fn add_mouse_delta(&mut self, dx: f32, dy: f32) {
        if dx.is_finite() && dy.is_finite() {
            self.mouse_delta[0] += dx;
            self.mouse_delta[1] += dy;
        }
    }

    pub fn add_mouse_wheel(&mut self, delta: f32) {
        if delta.is_finite() {
            self.mouse_wheel += delta;
        }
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

    /// Clear per-tick edge triggers (`just_pressed` / `just_released` / mouse delta & wheel) after consumption.
    pub fn clear_edge_triggers(&mut self) {
        self.just_pressed.clear();
        self.just_released.clear();
        self.mouse_delta = [0.0, 0.0];
        self.mouse_wheel = 0.0;
        self.mouse_just_pressed = [false; 3];
        self.mouse_just_released = [false; 3];
    }

    pub fn clear_all(&mut self) {
        self.pressed.clear();
        self.just_pressed.clear();
        self.just_released.clear();
        self.mouse_delta = [0.0, 0.0];
        self.mouse_wheel = 0.0;
        self.mouse_pressed = [false; 3];
        self.mouse_just_pressed = [false; 3];
        self.mouse_just_released = [false; 3];
        self.cursor_locked = false;
    }
}
