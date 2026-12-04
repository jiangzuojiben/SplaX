use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Broad physical device category for automatic ControlScheme switching & glyph selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum DeviceKind {
    #[default]
    Keyboard,
    Mouse,
    Gamepad,
    Virtual,
}

/// Gamepad button iconography style for dynamic HUD prompt rendering (`[A]` vs `[Cross]` vs `[B]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum GamepadGlyphStyle {
    #[default]
    Xbox,
    PlayStation,
    Nintendo,
    Generic,
}

/// Complete physical keyboard key set normalized across `winit`, `egui`, CLI, and RON assets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub enum KeyCode {
    // Letters
    A, B, C, D, E, F, G, H, I, J, K, L, M,
    N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    // Top-row digits
    Digit0, Digit1, Digit2, Digit3, Digit4,
    Digit5, Digit6, Digit7, Digit8, Digit9,
    // Function keys
    F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
    // Navigation & Arrows
    Up, Down, Left, Right,
    Home, End, PageUp, PageDown, Insert, Delete,
    // Editing & Whitespace
    Space, Enter, Escape, Tab, Backspace,
    // Modifiers
    ShiftLeft, ShiftRight,
    CtrlLeft, CtrlRight,
    AltLeft, AltRight,
    SuperLeft, SuperRight,
    // Punctuation
    Minus, Equal, BracketLeft, BracketRight, Backslash,
    Semicolon, Quote, Backquote, Comma, Period, Slash,
    // Numpad
    Num0, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9,
    NumAdd, NumSub, NumMul, NumDiv, NumEnter, NumDecimal,
}

impl KeyCode {
    /// Parse a case-insensitive key token from RON, JSON, `winit`, `egui`, or legacy `InputActionMap`.
    pub fn parse(token: &str) -> Option<Self> {
        let t = token.trim().to_ascii_lowercase();
        let t = t.strip_prefix("key:").unwrap_or(&t);
        let t = t.strip_prefix("key").filter(|r| r.len() == 1).unwrap_or(t);
        Some(match t {
            "a" => Self::A, "b" => Self::B, "c" => Self::C, "d" => Self::D,
            "e" => Self::E, "f" => Self::F, "g" => Self::G, "h" => Self::H,
            "i" => Self::I, "j" => Self::J, "k" => Self::K, "l" => Self::L,
            "m" => Self::M, "n" => Self::N, "o" => Self::O, "p" => Self::P,
            "q" => Self::Q, "r" => Self::R, "s" => Self::S, "t" => Self::T,
            "u" => Self::U, "v" => Self::V, "w" => Self::W, "x" => Self::X,
            "y" => Self::Y, "z" => Self::Z,
            "0" | "digit0" | "num_0" => Self::Digit0,
            "1" | "digit1" | "num_1" => Self::Digit1,
            "2" | "digit2" | "num_2" => Self::Digit2,
            "3" | "digit3" | "num_3" => Self::Digit3,
            "4" | "digit4" | "num_4" => Self::Digit4,
            "5" | "digit5" | "num_5" => Self::Digit5,
            "6" | "digit6" | "num_6" => Self::Digit6,
            "7" | "digit7" | "num_7" => Self::Digit7,
            "8" | "digit8" | "num_8" => Self::Digit8,
            "9" | "digit9" | "num_9" => Self::Digit9,
            "f1" => Self::F1, "f2" => Self::F2, "f3" => Self::F3, "f4" => Self::F4,
            "f5" => Self::F5, "f6" => Self::F6, "f7" => Self::F7, "f8" => Self::F8,
            "f9" => Self::F9, "f10" => Self::F10, "f11" => Self::F11, "f12" => Self::F12,
            "up" | "arrowup" => Self::Up,
            "down" | "arrowdown" => Self::Down,
            "left" | "arrowleft" => Self::Left,
            "right" | "arrowright" => Self::Right,
            "home" => Self::Home,
            "end" => Self::End,
            "pageup" | "page_up" => Self::PageUp,
            "pagedown" | "page_down" => Self::PageDown,
            "insert" => Self::Insert,
            "delete" | "del" => Self::Delete,
            "space" | " " => Self::Space,
            "enter" | "return" => Self::Enter,
            "escape" | "esc" => Self::Escape,
            "tab" => Self::Tab,
            "backspace" => Self::Backspace,
            "shift" | "shiftleft" | "lshift" | "leftshift" | "left_shift" => Self::ShiftLeft,
            "shiftright" | "rshift" | "rightshift" | "right_shift" => Self::ShiftRight,
            "ctrl" | "control" | "ctrlleft" | "controlleft" | "lctrl" | "left_ctrl" => Self::CtrlLeft,
            "ctrlright" | "controlright" | "rctrl" | "right_ctrl" => Self::CtrlRight,
            "alt" | "altleft" | "lalt" | "left_alt" => Self::AltLeft,
            "altright" | "ralt" | "right_alt" => Self::AltRight,
            "super" | "superleft" | "meta" | "win" => Self::SuperLeft,
            "superright" => Self::SuperRight,
            "minus" | "-" => Self::Minus,
            "equal" | "equals" | "=" => Self::Equal,
            "bracketleft" | "[" => Self::BracketLeft,
            "bracketright" | "]" => Self::BracketRight,
            "backslash" | "\\" => Self::Backslash,
            "semicolon" | ";" => Self::Semicolon,
            "quote" | "'" => Self::Quote,
            "backquote" | "`" => Self::Backquote,
            "comma" | "," => Self::Comma,
            "period" | "." => Self::Period,
            "slash" | "/" => Self::Slash,
            "numpad0" | "num0" => Self::Num0,
            "numpad1" | "num1" => Self::Num1,
            "numpad2" | "num2" => Self::Num2,
            "numpad3" | "num3" => Self::Num3,
            "numpad4" | "num4" => Self::Num4,
            "numpad5" | "num5" => Self::Num5,
            "numpad6" | "num6" => Self::Num6,
            "numpad7" | "num7" => Self::Num7,
            "numpad8" | "num8" => Self::Num8,
            "numpad9" | "num9" => Self::Num9,
            "numpadadd" | "numadd" => Self::NumAdd,
            "numpadsubtract" | "numsub" => Self::NumSub,
            "numpadmultiply" | "nummul" => Self::NumMul,
            "numpaddivide" | "numdiv" => Self::NumDiv,
            "numpadenter" | "numenter" => Self::NumEnter,
            "numpaddecimal" | "numdecimal" => Self::NumDecimal,
            _ => return None,
        })
    }

    /// Canonical lowercase token matching legacy `InputState` string keys.
    pub fn legacy_token(self) -> &'static str {
        match self {
            Self::A => "a", Self::B => "b", Self::C => "c", Self::D => "d",
            Self::E => "e", Self::F => "f", Self::G => "g", Self::H => "h",
            Self::I => "i", Self::J => "j", Self::K => "k", Self::L => "l",
            Self::M => "m", Self::N => "n", Self::O => "o", Self::P => "p",
            Self::Q => "q", Self::R => "r", Self::S => "s", Self::T => "t",
            Self::U => "u", Self::V => "v", Self::W => "w", Self::X => "x",
            Self::Y => "y", Self::Z => "z",
            Self::Digit0 => "0", Self::Digit1 => "1", Self::Digit2 => "2", Self::Digit3 => "3",
            Self::Digit4 => "4", Self::Digit5 => "5", Self::Digit6 => "6", Self::Digit7 => "7",
            Self::Digit8 => "8", Self::Digit9 => "9",
            Self::F1 => "f1", Self::F2 => "f2", Self::F3 => "f3", Self::F4 => "f4",
            Self::F5 => "f5", Self::F6 => "f6", Self::F7 => "f7", Self::F8 => "f8",
            Self::F9 => "f9", Self::F10 => "f10", Self::F11 => "f11", Self::F12 => "f12",
            Self::Up => "up", Self::Down => "down", Self::Left => "left", Self::Right => "right",
            Self::Home => "home", Self::End => "end", Self::PageUp => "pageup",
            Self::PageDown => "pagedown", Self::Insert => "insert", Self::Delete => "delete",
            Self::Space => "space", Self::Enter => "enter", Self::Escape => "escape",
            Self::Tab => "tab", Self::Backspace => "backspace",
            Self::ShiftLeft => "shift", Self::ShiftRight => "shiftright",
            Self::CtrlLeft => "ctrl", Self::CtrlRight => "ctrlright",
            Self::AltLeft => "alt", Self::AltRight => "altright",
            Self::SuperLeft => "super", Self::SuperRight => "superright",
            Self::Minus => "minus", Self::Equal => "equal",
            Self::BracketLeft => "bracketleft", Self::BracketRight => "bracketright",
            Self::Backslash => "backslash", Self::Semicolon => "semicolon",
            Self::Quote => "quote", Self::Backquote => "backquote",
            Self::Comma => "comma", Self::Period => "period", Self::Slash => "slash",
            Self::Num0 => "num0", Self::Num1 => "num1", Self::Num2 => "num2", Self::Num3 => "num3",
            Self::Num4 => "num4", Self::Num5 => "num5", Self::Num6 => "num6", Self::Num7 => "num7",
            Self::Num8 => "num8", Self::Num9 => "num9",
            Self::NumAdd => "numadd", Self::NumSub => "numsub", Self::NumMul => "nummul",
            Self::NumDiv => "numdiv", Self::NumEnter => "numenter", Self::NumDecimal => "numdecimal",
        }
    }

    /// Human-readable HUD prompt label (e.g. `"SPACE"`, `"L-SHIFT"`, `"E"`).
    pub fn display_label(self) -> &'static str {
        match self {
            Self::A => "A", Self::B => "B", Self::C => "C", Self::D => "D",
            Self::E => "E", Self::F => "F", Self::G => "G", Self::H => "H",
            Self::I => "I", Self::J => "J", Self::K => "K", Self::L => "L",
            Self::M => "M", Self::N => "N", Self::O => "O", Self::P => "P",
            Self::Q => "Q", Self::R => "R", Self::S => "S", Self::T => "T",
            Self::U => "U", Self::V => "V", Self::W => "W", Self::X => "X",
            Self::Y => "Y", Self::Z => "Z",
            Self::Digit0 => "0", Self::Digit1 => "1", Self::Digit2 => "2", Self::Digit3 => "3",
            Self::Digit4 => "4", Self::Digit5 => "5", Self::Digit6 => "6", Self::Digit7 => "7",
            Self::Digit8 => "8", Self::Digit9 => "9",
            Self::F1 => "F1", Self::F2 => "F2", Self::F3 => "F3", Self::F4 => "F4",
            Self::F5 => "F5", Self::F6 => "F6", Self::F7 => "F7", Self::F8 => "F8",
            Self::F9 => "F9", Self::F10 => "F10", Self::F11 => "F11", Self::F12 => "F12",
            Self::Up => "UP", Self::Down => "DOWN", Self::Left => "LEFT", Self::Right => "RIGHT",
            Self::Home => "HOME", Self::End => "END", Self::PageUp => "PGUP",
            Self::PageDown => "PGDN", Self::Insert => "INS", Self::Delete => "DEL",
            Self::Space => "SPACE", Self::Enter => "ENTER", Self::Escape => "ESC",
            Self::Tab => "TAB", Self::Backspace => "BKSP",
            Self::ShiftLeft => "L-SHIFT", Self::ShiftRight => "R-SHIFT",
            Self::CtrlLeft => "L-CTRL", Self::CtrlRight => "R-CTRL",
            Self::AltLeft => "L-ALT", Self::AltRight => "R-ALT",
            Self::SuperLeft => "L-SUPER", Self::SuperRight => "R-SUPER",
            Self::Minus => "-", Self::Equal => "=", Self::BracketLeft => "[",
            Self::BracketRight => "]", Self::Backslash => "\\", Self::Semicolon => ";",
            Self::Quote => "'", Self::Backquote => "`", Self::Comma => ",",
            Self::Period => ".", Self::Slash => "/",
            Self::Num0 => "NUM0", Self::Num1 => "NUM1", Self::Num2 => "NUM2",
            Self::Num3 => "NUM3", Self::Num4 => "NUM4", Self::Num5 => "NUM5",
            Self::Num6 => "NUM6", Self::Num7 => "NUM7", Self::Num8 => "NUM8",
            Self::Num9 => "NUM9", Self::NumAdd => "NUM+", Self::NumSub => "NUM-",
            Self::NumMul => "NUM*", Self::NumDiv => "NUM/", Self::NumEnter => "NUM-ENT",
            Self::NumDecimal => "NUM.",
        }
    }
}

/// Standard digital gamepad buttons following SDL / W3C / Unity layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub enum GamepadButton {
    South,        // Xbox A / PS Cross / Switch B
    East,         // Xbox B / PS Circle / Switch A
    West,         // Xbox X / PS Square / Switch Y
    North,        // Xbox Y / PS Triangle / Switch X
    LeftShoulder, // LB / L1
    RightShoulder,// RB / R1
    LeftTrigger,  // LT / L2 (digital threshold)
    RightTrigger, // RT / R2 (digital threshold)
    Select,       // Back / View / Share
    Start,        // Start / Menu / Options
    LeftStick,    // L3
    RightStick,   // R3
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
}

impl GamepadButton {
    pub const ALL: [GamepadButton; 16] = [
        Self::South, Self::East, Self::West, Self::North,
        Self::LeftShoulder, Self::RightShoulder, Self::LeftTrigger, Self::RightTrigger,
        Self::Select, Self::Start, Self::LeftStick, Self::RightStick,
        Self::DpadUp, Self::DpadDown, Self::DpadLeft, Self::DpadRight,
    ];

    pub fn parse(token: &str) -> Option<Self> {
        let t = token.trim().to_ascii_lowercase();
        let t = t
            .strip_prefix("gamepad:")
            .or_else(|| t.strip_prefix("gamepad_"))
            .or_else(|| t.strip_prefix("gp:"))
            .or_else(|| t.strip_prefix("gp_"))
            .unwrap_or(&t);
        Some(match t {
            "south" | "a" | "cross" => Self::South,
            "east" | "b" | "circle" => Self::East,
            "west" | "x" | "square" => Self::West,
            "north" | "y" | "triangle" => Self::North,
            "leftshoulder" | "left_shoulder" | "lb" | "l1" => Self::LeftShoulder,
            "rightshoulder" | "right_shoulder" | "rb" | "r1" => Self::RightShoulder,
            "lefttriggerbutton" | "left_trigger_button" | "lt_btn" | "l2_btn" => Self::LeftTrigger,
            "righttriggerbutton" | "right_trigger_button" | "rt_btn" | "r2_btn" => Self::RightTrigger,
            "select" | "back" | "view" | "share" => Self::Select,
            "start" | "menu" | "options" => Self::Start,
            "leftstickpress" | "left_stick_press" | "l3" | "ls" => Self::LeftStick,
            "rightstickpress" | "right_stick_press" | "r3" | "rs" => Self::RightStick,
            "dpadup" | "dpad_up" => Self::DpadUp,
            "dpaddown" | "dpad_down" => Self::DpadDown,
            "dpadleft" | "dpad_left" => Self::DpadLeft,
            "dpadright" | "dpad_right" => Self::DpadRight,
            _ => return None,
        })
    }

    pub fn display_label(self, style: GamepadGlyphStyle) -> &'static str {
        match (self, style) {
            (Self::South, GamepadGlyphStyle::Xbox | GamepadGlyphStyle::Generic) => "A",
            (Self::South, GamepadGlyphStyle::PlayStation) => "CROSS",
            (Self::South, GamepadGlyphStyle::Nintendo) => "B",
            (Self::East, GamepadGlyphStyle::Xbox | GamepadGlyphStyle::Generic) => "B",
            (Self::East, GamepadGlyphStyle::PlayStation) => "CIRCLE",
            (Self::East, GamepadGlyphStyle::Nintendo) => "A",
            (Self::West, GamepadGlyphStyle::Xbox | GamepadGlyphStyle::Generic) => "X",
            (Self::West, GamepadGlyphStyle::PlayStation) => "SQUARE",
            (Self::West, GamepadGlyphStyle::Nintendo) => "Y",
            (Self::North, GamepadGlyphStyle::Xbox | GamepadGlyphStyle::Generic) => "Y",
            (Self::North, GamepadGlyphStyle::PlayStation) => "TRIANGLE",
            (Self::North, GamepadGlyphStyle::Nintendo) => "X",
            (Self::LeftShoulder, GamepadGlyphStyle::PlayStation) => "L1",
            (Self::LeftShoulder, _) => "LB",
            (Self::RightShoulder, GamepadGlyphStyle::PlayStation) => "R1",
            (Self::RightShoulder, _) => "RB",
            (Self::LeftTrigger, GamepadGlyphStyle::PlayStation) => "L2",
            (Self::LeftTrigger, _) => "LT",
            (Self::RightTrigger, GamepadGlyphStyle::PlayStation) => "R2",
            (Self::RightTrigger, _) => "RT",
            (Self::Select, GamepadGlyphStyle::PlayStation) => "SHARE",
            (Self::Select, _) => "VIEW",
            (Self::Start, GamepadGlyphStyle::PlayStation) => "OPTIONS",
            (Self::Start, _) => "MENU",
            (Self::LeftStick, _) => "L3",
            (Self::RightStick, _) => "R3",
            (Self::DpadUp, _) => "DPAD-UP",
            (Self::DpadDown, _) => "DPAD-DN",
            (Self::DpadLeft, _) => "DPAD-L",
            (Self::DpadRight, _) => "DPAD-R",
        }
    }
}

/// Unified cross-device physical input key/axis token.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub enum InputKey {
    Key(KeyCode),
    MouseLeft,
    MouseRight,
    MouseMiddle,
    MouseBack,
    MouseForward,
    MouseDeltaX,
    MouseDeltaY,
    MouseDelta2D,
    MouseWheelUp,
    MouseWheelDown,
    MouseWheelAxis,
    GamepadButton(GamepadButton),
    GamepadLeftStickX,
    GamepadLeftStickY,
    GamepadLeftStick2D,
    GamepadRightStickX,
    GamepadRightStickY,
    GamepadRightStick2D,
    GamepadLeftTrigger,
    GamepadRightTrigger,
    /// Named virtual channel for touch joysticks, CLI injection, or custom peripherals.
    VirtualAxis(String),
}

impl InputKey {
    pub fn device_kind(&self) -> DeviceKind {
        match self {
            Self::Key(_) => DeviceKind::Keyboard,
            Self::MouseLeft
            | Self::MouseRight
            | Self::MouseMiddle
            | Self::MouseBack
            | Self::MouseForward
            | Self::MouseDeltaX
            | Self::MouseDeltaY
            | Self::MouseDelta2D
            | Self::MouseWheelUp
            | Self::MouseWheelDown
            | Self::MouseWheelAxis => DeviceKind::Mouse,
            Self::GamepadButton(_)
            | Self::GamepadLeftStickX
            | Self::GamepadLeftStickY
            | Self::GamepadLeftStick2D
            | Self::GamepadRightStickX
            | Self::GamepadRightStickY
            | Self::GamepadRightStick2D
            | Self::GamepadLeftTrigger
            | Self::GamepadRightTrigger => DeviceKind::Gamepad,
            Self::VirtualAxis(_) => DeviceKind::Virtual,
        }
    }

    pub fn is_analog(&self) -> bool {
        matches!(
            self,
            Self::MouseDeltaX
                | Self::MouseDeltaY
                | Self::MouseDelta2D
                | Self::MouseWheelAxis
                | Self::GamepadLeftStickX
                | Self::GamepadLeftStickY
                | Self::GamepadLeftStick2D
                | Self::GamepadRightStickX
                | Self::GamepadRightStickY
                | Self::GamepadRightStick2D
                | Self::GamepadLeftTrigger
                | Self::GamepadRightTrigger
                | Self::VirtualAxis(_)
        )
    }

    /// Parse human-friendly tokens like `"Key:W"`, `"space"`, `"Mouse:Left"`, `"Gamepad:LeftStick2D"`, `"Gamepad:South"`, `"Virtual:TouchStick"`.
    pub fn parse(token: &str) -> Option<Self> {
        let raw = token.trim();
        if raw.is_empty() {
            return None;
        }
        let lower = raw.to_ascii_lowercase();
        if let Some(rest) = raw
            .strip_prefix("Virtual:")
            .or_else(|| raw.strip_prefix("virtual:"))
        {
            if !rest.trim().is_empty() {
                return Some(Self::VirtualAxis(rest.trim().to_string()));
            }
        }
        match lower.as_str() {
            "mouse_left" | "mouse:left" | "lmb" => return Some(Self::MouseLeft),
            "mouse_right" | "mouse:right" | "rmb" => return Some(Self::MouseRight),
            "mouse_middle" | "mouse:middle" | "mmb" => return Some(Self::MouseMiddle),
            "mouse_back" | "mouse:back" | "mouse_x1" => return Some(Self::MouseBack),
            "mouse_forward" | "mouse:forward" | "mouse_x2" => return Some(Self::MouseForward),
            "mouse_delta_x" | "mouse:deltax" => return Some(Self::MouseDeltaX),
            "mouse_delta_y" | "mouse:deltay" => return Some(Self::MouseDeltaY),
            "mouse_delta" | "mouse:delta" | "mouse:delta2d" | "mouse_delta_2d" => {
                return Some(Self::MouseDelta2D);
            }
            "mouse_wheel_up" | "mouse:wheelup" => return Some(Self::MouseWheelUp),
            "mouse_wheel_down" | "mouse:wheeldown" => return Some(Self::MouseWheelDown),
            "mouse_wheel" | "mouse:wheel" | "mouse:wheelaxis" => return Some(Self::MouseWheelAxis),
            "gamepad:leftstickx" | "gamepad_left_stick_x" => return Some(Self::GamepadLeftStickX),
            "gamepad:leftsticky" | "gamepad_left_stick_y" => return Some(Self::GamepadLeftStickY),
            "gamepad:leftstick" | "gamepad:leftstick2d" | "gamepad_left_stick" | "left_stick" => {
                return Some(Self::GamepadLeftStick2D);
            }
            "gamepad:rightstickx" | "gamepad_right_stick_x" => {
                return Some(Self::GamepadRightStickX);
            }
            "gamepad:rightsticky" | "gamepad_right_stick_y" => {
                return Some(Self::GamepadRightStickY);
            }
            "gamepad:rightstick" | "gamepad:rightstick2d" | "gamepad_right_stick"
            | "right_stick" => return Some(Self::GamepadRightStick2D),
            "gamepad:lefttrigger" | "gamepad_left_trigger" | "gamepad:lt" | "gamepad:l2" => {
                return Some(Self::GamepadLeftTrigger);
            }
            "gamepad:righttrigger" | "gamepad_right_trigger" | "gamepad:rt" | "gamepad:r2" => {
                return Some(Self::GamepadRightTrigger);
            }
            _ => {}
        }
        if lower.starts_with("gamepad:")
            || lower.starts_with("gamepad_")
            || lower.starts_with("gp:")
            || lower.starts_with("gp_")
        {
            if let Some(btn) = GamepadButton::parse(&lower) {
                return Some(Self::GamepadButton(btn));
            }
        }
        if let Some(kc) = KeyCode::parse(&lower) {
            return Some(Self::Key(kc));
        }
        None
    }

    pub fn display_label(&self, glyph: GamepadGlyphStyle) -> String {
        match self {
            Self::Key(k) => k.display_label().to_string(),
            Self::MouseLeft => "LMB".into(),
            Self::MouseRight => "RMB".into(),
            Self::MouseMiddle => "MMB".into(),
            Self::MouseBack => "MB4".into(),
            Self::MouseForward => "MB5".into(),
            Self::MouseDeltaX => "MOUSE-X".into(),
            Self::MouseDeltaY => "MOUSE-Y".into(),
            Self::MouseDelta2D => "MOUSE".into(),
            Self::MouseWheelUp => "WHEEL-UP".into(),
            Self::MouseWheelDown => "WHEEL-DN".into(),
            Self::MouseWheelAxis => "WHEEL".into(),
            Self::GamepadButton(b) => b.display_label(glyph).to_string(),
            Self::GamepadLeftStickX => "LS-X".into(),
            Self::GamepadLeftStickY => "LS-Y".into(),
            Self::GamepadLeftStick2D => "L-STICK".into(),
            Self::GamepadRightStickX => "RS-X".into(),
            Self::GamepadRightStickY => "RS-Y".into(),
            Self::GamepadRightStick2D => "R-STICK".into(),
            Self::GamepadLeftTrigger => match glyph {
                GamepadGlyphStyle::PlayStation => "L2".into(),
                _ => "LT".into(),
            },
            Self::GamepadRightTrigger => match glyph {
                GamepadGlyphStyle::PlayStation => "R2".into(),
                _ => "RT".into(),
            },
            Self::VirtualAxis(name) => name.to_ascii_uppercase(),
        }
    }
}

impl fmt::Display for InputKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display_label(GamepadGlyphStyle::Xbox))
    }
}
