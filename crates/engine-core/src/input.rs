use std::collections::HashSet;

/// Lightweight normalized keyboard input state shared across Studio, Player, and headless Luau scripts.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    pub pressed: HashSet<String>,
    pub just_pressed: HashSet<String>,
    pub just_released: HashSet<String>,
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
            self.just_pressed.insert(norm);
        }
    }

    pub fn release_key(&mut self, key: &str) {
        let norm = key.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return;
        }
        if self.pressed.remove(&norm) {
            self.just_released.insert(norm);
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

    /// Clear per-tick edge triggers (`just_pressed` / `just_released`) after consumption.
    pub fn clear_edge_triggers(&mut self) {
        self.just_pressed.clear();
        self.just_released.clear();
    }

    pub fn clear_all(&mut self) {
        self.pressed.clear();
        self.just_pressed.clear();
        self.just_released.clear();
    }
}
