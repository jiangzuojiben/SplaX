use crate::keys::{DeviceKind, GamepadButton, InputKey, KeyCode};
use crate::value::sanitize;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub const MAX_GAMEPADS: usize = 4;

/// Normalized state of one physical or virtual gamepad slot (0..3).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GamepadState {
    pub connected: bool,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub buttons: HashSet<GamepadButton>,
    #[serde(default)]
    pub left_stick: [f32; 2],
    #[serde(default)]
    pub right_stick: [f32; 2],
    #[serde(default)]
    pub left_trigger: f32,
    #[serde(default)]
    pub right_trigger: f32,
}

impl GamepadState {
    pub fn has_any_activity(&self) -> bool {
        if !self.connected {
            return false;
        }
        !self.buttons.is_empty()
            || self.left_stick[0].abs() > 0.2
            || self.left_stick[1].abs() > 0.2
            || self.right_stick[0].abs() > 0.2
            || self.right_stick[1].abs() > 0.2
            || self.left_trigger > 0.15
            || self.right_trigger > 0.15
    }
}

/// Complete raw physical & virtual device snapshot fed into `EnhancedInputEngine` each tick.
#[derive(Clone, Debug, Default)]
pub struct RawDeviceState {
    pub keys_down: HashSet<KeyCode>,
    pub keys_just_pressed: HashSet<KeyCode>,
    pub keys_just_released: HashSet<KeyCode>,
    /// Mouse buttons `[Left, Right, Middle, Back, Forward]`.
    pub mouse_buttons: [bool; 5],
    pub mouse_just_pressed: [bool; 5],
    pub mouse_just_released: [bool; 5],
    pub mouse_pos: [f32; 2],
    pub mouse_delta: [f32; 2],
    pub mouse_wheel: f32,
    pub cursor_locked: bool,
    /// Up to 4 physical or virtual gamepads.
    pub gamepads: [GamepadState; MAX_GAMEPADS],
    /// Virtual analog/digital channels (touch sticks, CLI scripts, custom peripherals).
    pub virtual_channels: HashMap<String, [f32; 3]>,
    /// Most recent active physical device kind observed for automatic ControlScheme switching.
    pub last_active_device: DeviceKind,
}

impl RawDeviceState {
    pub fn press_key(&mut self, key: KeyCode) {
        if self.keys_down.insert(key) {
            self.keys_just_pressed.insert(key);
        }
        self.last_active_device = DeviceKind::Keyboard;
    }

    pub fn release_key(&mut self, key: KeyCode) {
        if self.keys_down.remove(&key) {
            self.keys_just_released.insert(key);
        }
    }

    pub fn set_mouse_button(&mut self, idx: usize, down: bool) {
        if idx >= 5 {
            return;
        }
        if down {
            if !self.mouse_buttons[idx] {
                self.mouse_just_pressed[idx] = true;
            }
            self.mouse_buttons[idx] = true;
            self.last_active_device = DeviceKind::Mouse;
        } else {
            if self.mouse_buttons[idx] {
                self.mouse_just_released[idx] = true;
            }
            self.mouse_buttons[idx] = false;
        }
    }

    pub fn set_mouse_pos(&mut self, x: f32, y: f32) {
        let x = sanitize(x);
        let y = sanitize(y);
        let dx = x - self.mouse_pos[0];
        let dy = y - self.mouse_pos[1];
        self.mouse_pos = [x, y];
        self.mouse_delta[0] += dx;
        self.mouse_delta[1] += dy;
        if dx.abs() > 0.5 || dy.abs() > 0.5 {
            self.last_active_device = DeviceKind::Mouse;
        }
    }

    pub fn add_mouse_delta(&mut self, dx: f32, dy: f32) {
        let dx = sanitize(dx);
        let dy = sanitize(dy);
        self.mouse_delta[0] += dx;
        self.mouse_delta[1] += dy;
        if dx.abs() > 0.5 || dy.abs() > 0.5 {
            self.last_active_device = DeviceKind::Mouse;
        }
    }

    pub fn add_mouse_wheel(&mut self, delta: f32) {
        let d = sanitize(delta);
        self.mouse_wheel += d;
        if d.abs() > 1e-4 {
            self.last_active_device = DeviceKind::Mouse;
        }
    }

    pub fn clear_per_tick_edges(&mut self) {
        self.keys_just_pressed.clear();
        self.keys_just_released.clear();
        self.mouse_just_pressed = [false; 5];
        self.mouse_just_released = [false; 5];
        self.mouse_delta = [0.0; 2];
        self.mouse_wheel = 0.0;
    }

    pub fn clear_all(&mut self) {
        self.keys_down.clear();
        self.keys_just_pressed.clear();
        self.keys_just_released.clear();
        self.mouse_buttons = [false; 5];
        self.mouse_just_pressed = [false; 5];
        self.mouse_just_released = [false; 5];
        self.mouse_delta = [0.0; 2];
        self.mouse_wheel = 0.0;
        self.cursor_locked = false;
        self.virtual_channels.clear();
    }

    /// Detect the first newly pressed key/mouse/gamepad button this tick (for interactive Rebinding).
    pub fn first_newly_pressed_key(&self, gamepad_slot: usize) -> Option<InputKey> {
        if let Some(&kc) = self.keys_just_pressed.iter().next() {
            return Some(InputKey::Key(kc));
        }
        let mouse_keys = [
            InputKey::MouseLeft,
            InputKey::MouseRight,
            InputKey::MouseMiddle,
            InputKey::MouseBack,
            InputKey::MouseForward,
        ];
        for (i, &jp) in self.mouse_just_pressed.iter().enumerate() {
            if jp {
                return Some(mouse_keys[i].clone());
            }
        }
        if let Some(gp) = self.gamepads.get(gamepad_slot) {
            if gp.connected {
                if let Some(&btn) = gp.buttons.iter().next() {
                    return Some(InputKey::GamepadButton(btn));
                }
            }
        }
        None
    }

    /// Sample any `InputKey` for a specific gamepad slot into `[x, y, z]`.
    pub fn sample_key(&self, key: &InputKey, gamepad_slot: usize) -> [f32; 3] {
        match key {
            InputKey::Key(kc) => [if self.keys_down.contains(kc) { 1.0 } else { 0.0 }, 0.0, 0.0],
            InputKey::MouseLeft => [if self.mouse_buttons[0] { 1.0 } else { 0.0 }, 0.0, 0.0],
            InputKey::MouseRight => [if self.mouse_buttons[1] { 1.0 } else { 0.0 }, 0.0, 0.0],
            InputKey::MouseMiddle => [if self.mouse_buttons[2] { 1.0 } else { 0.0 }, 0.0, 0.0],
            InputKey::MouseBack => [if self.mouse_buttons[3] { 1.0 } else { 0.0 }, 0.0, 0.0],
            InputKey::MouseForward => [if self.mouse_buttons[4] { 1.0 } else { 0.0 }, 0.0, 0.0],
            InputKey::MouseDeltaX => [self.mouse_delta[0], 0.0, 0.0],
            InputKey::MouseDeltaY => [self.mouse_delta[1], 0.0, 0.0],
            InputKey::MouseDelta2D => [self.mouse_delta[0], self.mouse_delta[1], 0.0],
            InputKey::MouseWheelUp => [if self.mouse_wheel > 0.0 { self.mouse_wheel } else { 0.0 }, 0.0, 0.0],
            InputKey::MouseWheelDown => [if self.mouse_wheel < 0.0 { -self.mouse_wheel } else { 0.0 }, 0.0, 0.0],
            InputKey::MouseWheelAxis => [self.mouse_wheel, 0.0, 0.0],
            InputKey::GamepadButton(btn) => {
                let down = self
                    .gamepads
                    .get(gamepad_slot)
                    .map(|g| g.connected && g.buttons.contains(btn))
                    .unwrap_or(false);
                [if down { 1.0 } else { 0.0 }, 0.0, 0.0]
            }
            InputKey::GamepadLeftStickX => {
                let v = self
                    .gamepads
                    .get(gamepad_slot)
                    .filter(|g| g.connected)
                    .map(|g| g.left_stick[0])
                    .unwrap_or(0.0);
                [v, 0.0, 0.0]
            }
            InputKey::GamepadLeftStickY => {
                let v = self
                    .gamepads
                    .get(gamepad_slot)
                    .filter(|g| g.connected)
                    .map(|g| g.left_stick[1])
                    .unwrap_or(0.0);
                [v, 0.0, 0.0]
            }
            InputKey::GamepadLeftStick2D => {
                let v = self
                    .gamepads
                    .get(gamepad_slot)
                    .filter(|g| g.connected)
                    .map(|g| g.left_stick)
                    .unwrap_or([0.0, 0.0]);
                [v[0], v[1], 0.0]
            }
            InputKey::GamepadRightStickX => {
                let v = self
                    .gamepads
                    .get(gamepad_slot)
                    .filter(|g| g.connected)
                    .map(|g| g.right_stick[0])
                    .unwrap_or(0.0);
                [v, 0.0, 0.0]
            }
            InputKey::GamepadRightStickY => {
                let v = self
                    .gamepads
                    .get(gamepad_slot)
                    .filter(|g| g.connected)
                    .map(|g| g.right_stick[1])
                    .unwrap_or(0.0);
                [v, 0.0, 0.0]
            }
            InputKey::GamepadRightStick2D => {
                let v = self
                    .gamepads
                    .get(gamepad_slot)
                    .filter(|g| g.connected)
                    .map(|g| g.right_stick)
                    .unwrap_or([0.0, 0.0]);
                [v[0], v[1], 0.0]
            }
            InputKey::GamepadLeftTrigger => {
                let v = self
                    .gamepads
                    .get(gamepad_slot)
                    .filter(|g| g.connected)
                    .map(|g| g.left_trigger)
                    .unwrap_or(0.0);
                [v, 0.0, 0.0]
            }
            InputKey::GamepadRightTrigger => {
                let v = self
                    .gamepads
                    .get(gamepad_slot)
                    .filter(|g| g.connected)
                    .map(|g| g.right_trigger)
                    .unwrap_or(0.0);
                [v, 0.0, 0.0]
            }
            InputKey::VirtualAxis(ch) => self.virtual_channels.get(ch).copied().unwrap_or([0.0; 3]),
        }
    }
}

/// Active dual-motor rumble request managed by `HapticsScheduler`.
#[derive(Clone, Debug)]
pub struct RumbleEvent {
    pub slot: usize,
    pub low_freq: f32,
    pub high_freq: f32,
    pub remaining_sec: f32,
}

/// Timed dual-motor haptic/rumble mixer (supports overlapping blasts/footsteps cleanly).
#[derive(Clone, Debug, Default)]
pub struct HapticsScheduler {
    events: Vec<RumbleEvent>,
    last_sent: [(f32, f32); MAX_GAMEPADS],
}

impl HapticsScheduler {
    pub fn play(&mut self, slot: usize, low_freq: f32, high_freq: f32, duration_sec: f32) {
        if slot >= MAX_GAMEPADS {
            return;
        }
        let dur = sanitize(duration_sec).clamp(0.0, 30.0);
        if dur <= 0.0 {
            return;
        }
        self.events.push(RumbleEvent {
            slot,
            low_freq: sanitize(low_freq).clamp(0.0, 1.0),
            high_freq: sanitize(high_freq).clamp(0.0, 1.0),
            remaining_sec: dur,
        });
    }

    pub fn stop_slot(&mut self, slot: usize) {
        self.events.retain(|e| e.slot != slot);
    }

    pub fn stop_all(&mut self) {
        self.events.clear();
    }

    /// Advance timers by `dt` and push composite `(low, high)` motor levels to `backend`.
    pub fn tick(&mut self, dt: f32, backend: &mut dyn GamepadBackend) -> [(f32, f32); MAX_GAMEPADS] {
        let dt = sanitize(dt).max(0.0);
        let mut levels = [(0.0f32, 0.0f32); MAX_GAMEPADS];
        self.events.retain_mut(|ev| {
            if ev.slot < MAX_GAMEPADS {
                levels[ev.slot].0 = levels[ev.slot].0.max(ev.low_freq);
                levels[ev.slot].1 = levels[ev.slot].1.max(ev.high_freq);
            }
            ev.remaining_sec -= dt;
            ev.remaining_sec > 0.0
        });
        for slot in 0..MAX_GAMEPADS {
            if (levels[slot].0 - self.last_sent[slot].0).abs() > 1e-3
                || (levels[slot].1 - self.last_sent[slot].1).abs() > 1e-3
            {
                backend.set_rumble(slot, levels[slot].0, levels[slot].1);
                self.last_sent[slot] = levels[slot];
            }
        }
        levels
    }

    pub fn current_levels(&self) -> [(f32, f32); MAX_GAMEPADS] {
        self.last_sent
    }
}

/// Abstract hardware gamepad backend (`NullGamepadBackend` for headless/tests, `XInputBackend` on Windows).
pub trait GamepadBackend: Send {
    fn backend_name(&self) -> &'static str;
    /// Poll up to 4 physical controllers; only writes slots where physical hardware is present
    /// (preserving virtual/CLI-injected controllers on unoccupied slots).
    fn poll(&mut self, out: &mut [GamepadState; MAX_GAMEPADS], virtual_override_mask: [bool; MAX_GAMEPADS]);
    fn set_rumble(&mut self, slot: usize, low_freq: f32, high_freq: f32);
}

/// Zero-overhead headless backend for unit tests, CLI offline runs, and non-Windows platforms.
#[derive(Default)]
pub struct NullGamepadBackend;

impl GamepadBackend for NullGamepadBackend {
    fn backend_name(&self) -> &'static str {
        "null"
    }
    fn poll(
        &mut self,
        _out: &mut [GamepadState; MAX_GAMEPADS],
        _virtual_override_mask: [bool; MAX_GAMEPADS],
    ) {
    }
    fn set_rumble(&mut self, _slot: usize, _low_freq: f32, _high_freq: f32) {}
}

/// Create the best available platform gamepad backend (Windows XInput via `libloading`, else `NullGamepadBackend`).
pub fn create_default_gamepad_backend() -> Box<dyn GamepadBackend> {
    #[cfg(windows)]
    {
        if let Some(xinput) = xinput_win::XInputBackend::try_load() {
            return Box::new(xinput);
        }
    }
    Box::new(NullGamepadBackend)
}

#[cfg(windows)]
mod xinput_win {
    use super::{GamepadBackend, GamepadState, MAX_GAMEPADS};
    use crate::keys::GamepadButton;
    use libloading::Library;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct XInputGamepad {
        w_buttons: u16,
        b_left_trigger: u8,
        b_right_trigger: u8,
        s_thumb_lx: i16,
        s_thumb_ly: i16,
        s_thumb_rx: i16,
        s_thumb_ry: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct XInputState {
        dw_packet_number: u32,
        gamepad: XInputGamepad,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct XInputVibration {
        w_left_motor_speed: u16,
        w_right_motor_speed: u16,
    }

    type FnXInputGetState = unsafe extern "system" fn(u32, *mut XInputState) -> u32;
    type FnXInputSetState = unsafe extern "system" fn(u32, *mut XInputVibration) -> u32;

    const ERROR_SUCCESS: u32 = 0;

    pub struct XInputBackend {
        _lib: Library,
        get_state: FnXInputGetState,
        set_state: Option<FnXInputSetState>,
    }

    // SAFETY: XInputGetState / XInputSetState function pointers live inside the loaded system DLL
    // kept alive by `_lib` for the full lifetime of `XInputBackend`.
    unsafe impl Send for XInputBackend {}

    impl XInputBackend {
        pub fn try_load() -> Option<Self> {
            let candidates = ["xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"];
            for dll in candidates {
                // SAFETY: Loading standard Windows XInput runtime DLL with no user-supplied path.
                let lib = match unsafe { Library::new(dll) } {
                    Ok(l) => l,
                    Err(_) => continue,
                };
                // SAFETY: Standard Microsoft XInput C ABI entry points.
                let get_state: FnXInputGetState = match unsafe { lib.get(b"XInputGetState\0") } {
                    Ok(sym) => *sym,
                    Err(_) => continue,
                };
                let set_state: Option<FnXInputSetState> =
                    unsafe { lib.get(b"XInputSetState\0") }.ok().map(|sym| *sym);
                log::info!("EnhancedInput: loaded native Windows gamepad backend ({dll})");
                return Some(Self {
                    _lib: lib,
                    get_state,
                    set_state,
                });
            }
            None
        }
    }

    #[inline]
    fn norm_i16(v: i16) -> f32 {
        if v >= 0 {
            (v as f32 / 32767.0).clamp(0.0, 1.0)
        } else {
            (v as f32 / 32768.0).clamp(-1.0, 0.0)
        }
    }

    impl GamepadBackend for XInputBackend {
        fn backend_name(&self) -> &'static str {
            "xinput"
        }

        fn poll(
            &mut self,
            out: &mut [GamepadState; MAX_GAMEPADS],
            virtual_override_mask: [bool; MAX_GAMEPADS],
        ) {
            for slot in 0..MAX_GAMEPADS {
                if virtual_override_mask[slot] {
                    continue;
                }
                let mut raw = XInputState::default();
                // SAFETY: Calling XInputGetState with valid stack pointer.
                let code = unsafe { (self.get_state)(slot as u32, &mut raw) };
                if code != ERROR_SUCCESS {
                    if out[slot].connected && out[slot].name.starts_with("XInput") {
                        out[slot] = GamepadState::default();
                    }
                    continue;
                }
                let gp = &mut out[slot];
                gp.connected = true;
                gp.name = format!("XInput Controller #{}", slot + 1);
                gp.buttons.clear();
                let b = raw.gamepad.w_buttons;
                if b & 0x0001 != 0 { gp.buttons.insert(GamepadButton::DpadUp); }
                if b & 0x0002 != 0 { gp.buttons.insert(GamepadButton::DpadDown); }
                if b & 0x0004 != 0 { gp.buttons.insert(GamepadButton::DpadLeft); }
                if b & 0x0008 != 0 { gp.buttons.insert(GamepadButton::DpadRight); }
                if b & 0x0010 != 0 { gp.buttons.insert(GamepadButton::Start); }
                if b & 0x0020 != 0 { gp.buttons.insert(GamepadButton::Select); }
                if b & 0x0040 != 0 { gp.buttons.insert(GamepadButton::LeftStick); }
                if b & 0x0080 != 0 { gp.buttons.insert(GamepadButton::RightStick); }
                if b & 0x0100 != 0 { gp.buttons.insert(GamepadButton::LeftShoulder); }
                if b & 0x0200 != 0 { gp.buttons.insert(GamepadButton::RightShoulder); }
                if b & 0x1000 != 0 { gp.buttons.insert(GamepadButton::South); }
                if b & 0x2000 != 0 { gp.buttons.insert(GamepadButton::East); }
                if b & 0x4000 != 0 { gp.buttons.insert(GamepadButton::West); }
                if b & 0x8000 != 0 { gp.buttons.insert(GamepadButton::North); }

                gp.left_trigger = raw.gamepad.b_left_trigger as f32 / 255.0;
                gp.right_trigger = raw.gamepad.b_right_trigger as f32 / 255.0;
                if gp.left_trigger >= 0.5 {
                    gp.buttons.insert(GamepadButton::LeftTrigger);
                }
                if gp.right_trigger >= 0.5 {
                    gp.buttons.insert(GamepadButton::RightTrigger);
                }
                gp.left_stick = [
                    norm_i16(raw.gamepad.s_thumb_lx),
                    norm_i16(raw.gamepad.s_thumb_ly),
                ];
                gp.right_stick = [
                    norm_i16(raw.gamepad.s_thumb_rx),
                    norm_i16(raw.gamepad.s_thumb_ry),
                ];
            }
        }

        fn set_rumble(&mut self, slot: usize, low_freq: f32, high_freq: f32) {
            if slot >= MAX_GAMEPADS {
                return;
            }
            if let Some(set_fn) = self.set_state {
                let mut vib = XInputVibration {
                    w_left_motor_speed: (low_freq.clamp(0.0, 1.0) * 65535.0) as u16,
                    w_right_motor_speed: (high_freq.clamp(0.0, 1.0) * 65535.0) as u16,
                };
                // SAFETY: Valid stack pointer passed to XInputSetState.
                let _ = unsafe { set_fn(slot as u32, &mut vib) };
            }
        }
    }
}
