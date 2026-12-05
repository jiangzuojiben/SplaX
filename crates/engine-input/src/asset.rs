use crate::keys::{DeviceKind, GamepadButton, GamepadGlyphStyle, InputKey, KeyCode};
use crate::modifier::{DeadZoneKind, InputModifier};
use crate::trigger::InputTrigger;
use crate::value::InputValueType;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

pub const INPUT_ASSET_SCHEMA_VERSION: u32 = 1;

fn default_schema_version() -> u32 {
    INPUT_ASSET_SCHEMA_VERSION
}
fn default_true() -> bool {
    true
}

/// Unity-style composite or single physical input source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum InputBindingSource {
    /// Single physical key, mouse button/axis, gamepad button/stick/trigger, or virtual channel.
    Single(InputKey),
    /// 1D negative/positive pair (e.g. `Q` / `E` -> `-1..+1`).
    Axis1DComposite {
        negative: InputKey,
        positive: InputKey,
    },
    /// 2D four-way directional composite (e.g. `W/S/A/D` or D-Pad -> normalized `[x, y]`).
    Vector2DComposite {
        up: InputKey,
        down: InputKey,
        left: InputKey,
        right: InputKey,
        #[serde(default = "default_true")]
        normalize: bool,
    },
    /// 3D six-way directional composite (e.g. free-fly camera `WASD + Q/E`).
    Vector3DComposite {
        up: InputKey,
        down: InputKey,
        left: InputKey,
        right: InputKey,
        forward: InputKey,
        backward: InputKey,
        #[serde(default = "default_true")]
        normalize: bool,
    },
    /// Button requiring one or more modifier keys held simultaneously (e.g. `Ctrl + Shift + Z`).
    ButtonWithModifiers {
        button: InputKey,
        modifiers: Vec<InputKey>,
    },
}

impl InputBindingSource {
    /// Return all physical keys referenced by this binding (for conflict detection & consumption).
    pub fn referenced_keys(&self) -> Vec<&InputKey> {
        match self {
            Self::Single(k) => vec![k],
            Self::Axis1DComposite { negative, positive } => vec![negative, positive],
            Self::Vector2DComposite {
                up,
                down,
                left,
                right,
                ..
            } => vec![up, down, left, right],
            Self::Vector3DComposite {
                up,
                down,
                left,
                right,
                forward,
                backward,
                ..
            } => vec![up, down, left, right, forward, backward],
            Self::ButtonWithModifiers { button, modifiers } => {
                let mut v = Vec::with_capacity(1 + modifiers.len());
                v.push(button);
                for m in modifiers {
                    v.push(m);
                }
                v
            }
        }
    }

    pub fn primary_device_kind(&self) -> DeviceKind {
        self.referenced_keys()
            .first()
            .map(|k| k.device_kind())
            .unwrap_or(DeviceKind::Keyboard)
    }

    /// Format a compact HUD prompt label such as `"[SPACE]"`, `"[W/A/S/D]"`, `"[L-CTRL+S]"`, `"[A]"`.
    pub fn display_prompt(&self, glyph: GamepadGlyphStyle) -> String {
        match self {
            Self::Single(k) => format!("[{}]", k.display_label(glyph)),
            Self::Axis1DComposite { negative, positive } => format!(
                "[{}/{}]",
                negative.display_label(glyph),
                positive.display_label(glyph)
            ),
            Self::Vector2DComposite {
                up,
                down,
                left,
                right,
                ..
            } => format!(
                "[{}/{}/{}/{}]",
                up.display_label(glyph),
                left.display_label(glyph),
                down.display_label(glyph),
                right.display_label(glyph)
            ),
            Self::Vector3DComposite {
                up,
                left,
                down,
                right,
                ..
            } => format!(
                "[{}/{}/{}/{}]",
                up.display_label(glyph),
                left.display_label(glyph),
                down.display_label(glyph),
                right.display_label(glyph)
            ),
            Self::ButtonWithModifiers { button, modifiers } => {
                let mut parts: Vec<String> =
                    modifiers.iter().map(|m| m.display_label(glyph)).collect();
                parts.push(button.display_label(glyph));
                format!("[{}]", parts.join("+"))
            }
        }
    }
}

/// Unreal `UInputAction` equivalent: declares value type, action-wide modifiers/triggers, and input buffer window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputActionDef {
    #[serde(default)]
    pub value_type: InputValueType,
    #[serde(default)]
    pub description: String,
    /// Consume lower-priority mappings sharing the same physical keys when active.
    #[serde(default = "default_true")]
    pub consume_lower_priority: bool,
    /// Optional input buffer window in seconds (e.g. `0.15` for jump/attack coyote-buffering).
    #[serde(default)]
    pub buffer_window_sec: f32,
    /// Action-wide modifiers applied after mapping-specific modifiers and value aggregation.
    #[serde(default)]
    pub modifiers: Vec<InputModifier>,
    /// Action-wide triggers (if empty and mapping has no triggers, defaults to `InputTrigger::Down`).
    #[serde(default)]
    pub triggers: Vec<InputTrigger>,
}

impl Default for InputActionDef {
    fn default() -> Self {
        Self {
            value_type: InputValueType::Digital,
            description: String::new(),
            consume_lower_priority: true,
            buffer_window_sec: 0.0,
            modifiers: Vec::new(),
            triggers: Vec::new(),
        }
    }
}

/// One physical-to-action binding inside an `InputMappingContext`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputMapping {
    /// Target logical action name (must exist in `InputConfigAsset::actions`).
    pub action: String,
    /// Physical source (single key/axis or composite).
    pub source: InputBindingSource,
    /// Optional ControlScheme filter (e.g. `Some("KeyboardMouse")` or `Some("Gamepad")`).
    #[serde(default)]
    pub scheme: Option<String>,
    /// Optional stable rebind slot ID (e.g. `"jump_kb"`, `"jump_gp"`).
    #[serde(default)]
    pub rebind_id: Option<String>,
    /// Mapping-specific modifiers (executed before aggregation & action-wide modifiers).
    #[serde(default)]
    pub modifiers: Vec<InputModifier>,
    /// Mapping-specific triggers (if non-empty, evaluated for this mapping before action-wide triggers).
    #[serde(default)]
    pub triggers: Vec<InputTrigger>,
}

/// Unreal `UInputMappingContext` (IMC) equivalent: named layer of bindings pushed/popped by priority.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputMappingContext {
    #[serde(default)]
    pub description: String,
    /// Default priority when activated without an explicit override (higher = evaluated first).
    #[serde(default)]
    pub default_priority: i32,
    /// Whether this context is active automatically when a player initializes.
    #[serde(default)]
    pub active_by_default: bool,
    #[serde(default)]
    pub mappings: Vec<InputMapping>,
}

/// Unity-style Control Scheme grouping devices (e.g. `KeyboardMouse`, `Gamepad`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ControlScheme {
    pub name: String,
    pub devices: Vec<DeviceKind>,
    #[serde(default)]
    pub glyph_style: GamepadGlyphStyle,
}

/// Standalone Enhanced Input configuration asset (`res://input/*.input.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputConfigAsset {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub actions: BTreeMap<String, InputActionDef>,
    #[serde(default)]
    pub contexts: BTreeMap<String, InputMappingContext>,
    #[serde(default)]
    pub control_schemes: Vec<ControlScheme>,
}

impl Default for InputConfigAsset {
    fn default() -> Self {
        Self::standard_gameplay_preset()
    }
}

impl InputConfigAsset {
    /// Production-ready default Enhanced Input asset supporting KBM + Gamepad with deadzone,
    /// 2D movement composite, buffered jump, sprint, interact, primary/secondary fire, charge attack, and pause menu.
    pub fn standard_gameplay_preset() -> Self {
        let mut actions = BTreeMap::new();
        actions.insert(
            "move".into(),
            InputActionDef {
                value_type: InputValueType::Axis2D,
                description: "2D movement vector (WASD / Arrows / Left Stick)".into(),
                consume_lower_priority: true,
                buffer_window_sec: 0.0,
                modifiers: vec![InputModifier::Clamp { min: -1.0, max: 1.0 }],
                triggers: vec![InputTrigger::Down {
                    actuation_threshold: 0.05,
                }],
            },
        );
        actions.insert(
            "look".into(),
            InputActionDef {
                value_type: InputValueType::Axis2D,
                description: "Camera look delta (Mouse Delta / Right Stick)".into(),
                consume_lower_priority: false,
                buffer_window_sec: 0.0,
                modifiers: Vec::new(),
                triggers: vec![InputTrigger::Down {
                    actuation_threshold: 0.01,
                }],
            },
        );
        actions.insert(
            "jump".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                description: "Jump with 150ms input buffer".into(),
                consume_lower_priority: true,
                buffer_window_sec: 0.15,
                modifiers: Vec::new(),
                triggers: vec![InputTrigger::Pressed {
                    actuation_threshold: 0.5,
                }],
            },
        );
        actions.insert(
            "sprint".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                description: "Hold to sprint".into(),
                consume_lower_priority: true,
                buffer_window_sec: 0.0,
                modifiers: Vec::new(),
                triggers: vec![InputTrigger::Down {
                    actuation_threshold: 0.5,
                }],
            },
        );
        actions.insert(
            "interact".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                description: "Interact / Use".into(),
                consume_lower_priority: true,
                buffer_window_sec: 0.10,
                modifiers: Vec::new(),
                triggers: vec![InputTrigger::Pressed {
                    actuation_threshold: 0.5,
                }],
            },
        );
        actions.insert(
            "primary_fire".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                description: "Primary attack / fire".into(),
                consume_lower_priority: true,
                buffer_window_sec: 0.12,
                modifiers: Vec::new(),
                triggers: vec![InputTrigger::Pressed {
                    actuation_threshold: 0.5,
                }],
            },
        );
        actions.insert(
            "secondary_fire".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                description: "Secondary action / aim".into(),
                consume_lower_priority: true,
                buffer_window_sec: 0.0,
                modifiers: Vec::new(),
                triggers: vec![InputTrigger::Down {
                    actuation_threshold: 0.5,
                }],
            },
        );
        actions.insert(
            "pause".into(),
            InputActionDef {
                value_type: InputValueType::Digital,
                description: "Toggle pause menu".into(),
                consume_lower_priority: true,
                buffer_window_sec: 0.0,
                modifiers: Vec::new(),
                triggers: vec![InputTrigger::Pressed {
                    actuation_threshold: 0.5,
                }],
            },
        );

        let gameplay_ctx = InputMappingContext {
            description: "Default on-foot gameplay controls (KBM + Gamepad)".into(),
            default_priority: 0,
            active_by_default: true,
            mappings: vec![
                InputMapping {
                    action: "move".into(),
                    source: InputBindingSource::Vector2DComposite {
                        up: InputKey::Key(KeyCode::W),
                        down: InputKey::Key(KeyCode::S),
                        left: InputKey::Key(KeyCode::A),
                        right: InputKey::Key(KeyCode::D),
                        normalize: true,
                    },
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: Some("move_wasd".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "move".into(),
                    source: InputBindingSource::Vector2DComposite {
                        up: InputKey::Key(KeyCode::Up),
                        down: InputKey::Key(KeyCode::Down),
                        left: InputKey::Key(KeyCode::Left),
                        right: InputKey::Key(KeyCode::Right),
                        normalize: true,
                    },
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: Some("move_arrows".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "move".into(),
                    source: InputBindingSource::Single(InputKey::GamepadLeftStick2D),
                    scheme: Some("Gamepad".into()),
                    rebind_id: Some("move_stick".into()),
                    modifiers: vec![InputModifier::DeadZone {
                        lower: 0.15,
                        upper: 0.95,
                        kind: DeadZoneKind::Radial,
                    }],
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "look".into(),
                    source: InputBindingSource::Single(InputKey::MouseDelta2D),
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: None,
                    modifiers: vec![InputModifier::Scale {
                        factor: [0.15, 0.15, 1.0],
                    }],
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "look".into(),
                    source: InputBindingSource::Single(InputKey::GamepadRightStick2D),
                    scheme: Some("Gamepad".into()),
                    rebind_id: None,
                    modifiers: vec![
                        InputModifier::DeadZone {
                            lower: 0.15,
                            upper: 0.95,
                            kind: DeadZoneKind::Radial,
                        },
                        InputModifier::ResponseCurve { exponent: 1.8 },
                    ],
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "jump".into(),
                    source: InputBindingSource::Single(InputKey::Key(KeyCode::Space)),
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: Some("jump_kb".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "jump".into(),
                    source: InputBindingSource::Single(InputKey::GamepadButton(
                        GamepadButton::South,
                    )),
                    scheme: Some("Gamepad".into()),
                    rebind_id: Some("jump_gp".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "sprint".into(),
                    source: InputBindingSource::Single(InputKey::Key(KeyCode::ShiftLeft)),
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: Some("sprint_kb".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "sprint".into(),
                    source: InputBindingSource::Single(InputKey::GamepadButton(
                        GamepadButton::LeftShoulder,
                    )),
                    scheme: Some("Gamepad".into()),
                    rebind_id: Some("sprint_gp".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "interact".into(),
                    source: InputBindingSource::Single(InputKey::Key(KeyCode::E)),
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: Some("interact_kb".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "interact".into(),
                    source: InputBindingSource::Single(InputKey::GamepadButton(
                        GamepadButton::West,
                    )),
                    scheme: Some("Gamepad".into()),
                    rebind_id: Some("interact_gp".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "primary_fire".into(),
                    source: InputBindingSource::Single(InputKey::MouseLeft),
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: Some("fire_kb".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "primary_fire".into(),
                    source: InputBindingSource::Single(InputKey::GamepadRightTrigger),
                    scheme: Some("Gamepad".into()),
                    rebind_id: Some("fire_gp".into()),
                    modifiers: vec![InputModifier::DeadZone {
                        lower: 0.2,
                        upper: 0.9,
                        kind: DeadZoneKind::Axial,
                    }],
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "secondary_fire".into(),
                    source: InputBindingSource::Single(InputKey::MouseRight),
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: Some("alt_fire_kb".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "secondary_fire".into(),
                    source: InputBindingSource::Single(InputKey::GamepadLeftTrigger),
                    scheme: Some("Gamepad".into()),
                    rebind_id: Some("alt_fire_gp".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "pause".into(),
                    source: InputBindingSource::Single(InputKey::Key(KeyCode::Escape)),
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: Some("pause_kb".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "pause".into(),
                    source: InputBindingSource::Single(InputKey::GamepadButton(
                        GamepadButton::Start,
                    )),
                    scheme: Some("Gamepad".into()),
                    rebind_id: Some("pause_gp".into()),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
            ],
        };

        let mut contexts = BTreeMap::new();
        contexts.insert("IMC_Gameplay".into(), gameplay_ctx);

        Self {
            schema_version: INPUT_ASSET_SCHEMA_VERSION,
            actions,
            contexts,
            control_schemes: vec![
                ControlScheme {
                    name: "KeyboardMouse".into(),
                    devices: vec![DeviceKind::Keyboard, DeviceKind::Mouse],
                    glyph_style: GamepadGlyphStyle::Xbox,
                },
                ControlScheme {
                    name: "Gamepad".into(),
                    devices: vec![DeviceKind::Gamepad],
                    glyph_style: GamepadGlyphStyle::Xbox,
                },
            ],
        }
    }

    /// Zero-breaking-change upgrade bridge from legacy `splax.project.ron` `InputActionMap`
    /// (`BTreeMap<String, Vec<String>>`) into a full `InputConfigAsset` (including synthesized `"move"` 2D composite!).
    pub fn from_legacy_action_map(legacy: &BTreeMap<String, Vec<String>>) -> Self {
        let mut asset = Self::standard_gameplay_preset();
        if legacy.is_empty() {
            return asset;
        }
        let mut ctx = InputMappingContext {
            description: "Synthesized from legacy splax.project.ron input_actions".into(),
            default_priority: 0,
            active_by_default: true,
            mappings: Vec::new(),
        };

        // Keep standard Gamepad bindings so controllers work out-of-the-box even on legacy projects
        if let Some(default_gp) = asset.contexts.get("IMC_Gameplay") {
            for m in &default_gp.mappings {
                if m.scheme.as_deref() == Some("Gamepad") || m.action == "look" {
                    ctx.mappings.push(m.clone());
                }
            }
        }

        // Convert every legacy action -> digital action + Single mappings
        for (act_name, keys) in legacy {
            asset
                .actions
                .entry(act_name.clone())
                .or_insert_with(|| InputActionDef {
                    value_type: InputValueType::Digital,
                    description: format!("Legacy action '{act_name}'"),
                    consume_lower_priority: true,
                    buffer_window_sec: if act_name == "jump" { 0.15 } else { 0.0 },
                    modifiers: Vec::new(),
                    triggers: vec![InputTrigger::Down {
                        actuation_threshold: 0.5,
                    }],
                });
            // Keep jump/interact/sprint/primary_fire/pause as Down when coming from legacy so both is_action_pressed & action_just_pressed behave identically!
            if let Some(def) = asset.actions.get_mut(act_name) {
                if def.value_type == InputValueType::Digital {
                    def.triggers = vec![InputTrigger::Down {
                        actuation_threshold: 0.5,
                    }];
                }
            }
            for ktok in keys {
                if let Some(key) = InputKey::parse(ktok) {
                    let scheme = match key.device_kind() {
                        DeviceKind::Gamepad => Some("Gamepad".into()),
                        DeviceKind::Keyboard | DeviceKind::Mouse => Some("KeyboardMouse".into()),
                        DeviceKind::Virtual => None,
                    };
                    ctx.mappings.push(InputMapping {
                        action: act_name.clone(),
                        source: InputBindingSource::Single(key),
                        scheme,
                        rebind_id: None,
                        modifiers: Vec::new(),
                        triggers: Vec::new(),
                    });
                }
            }
        }

        // Auto-synthesize `"move"` Axis2D composites from legacy move_forward/back/left/right pairs!
        let fwd = legacy.get("move_forward").map(Vec::as_slice).unwrap_or(&[]);
        let back = legacy.get("move_back").map(Vec::as_slice).unwrap_or(&[]);
        let left = legacy.get("move_left").map(Vec::as_slice).unwrap_or(&[]);
        let right = legacy.get("move_right").map(Vec::as_slice).unwrap_or(&[]);
        let pairs = fwd.len().min(back.len()).min(left.len()).min(right.len());
        for i in 0..pairs {
            if let (Some(u), Some(d), Some(l), Some(r)) = (
                InputKey::parse(&fwd[i]),
                InputKey::parse(&back[i]),
                InputKey::parse(&left[i]),
                InputKey::parse(&right[i]),
            ) {
                ctx.mappings.push(InputMapping {
                    action: "move".into(),
                    source: InputBindingSource::Vector2DComposite {
                        up: u,
                        down: d,
                        left: l,
                        right: r,
                        normalize: true,
                    },
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: Some(format!("move_legacy_{i}")),
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                });
            }
        }

        asset.contexts.insert("IMC_Gameplay".into(), ctx);
        asset
    }

    /// Parse a `.input.ron` (or JSON) string into an `InputConfigAsset`.
    pub fn from_ron_or_json(text: &str) -> Result<Self, String> {
        ron::from_str::<Self>(text)
            .or_else(|ron_err| {
                serde_json::from_str::<Self>(text)
                    .map_err(|json_err| format!("RON error: {ron_err}; JSON error: {json_err}"))
            })
    }

    /// Serialize cleanly to pretty RON for saving `res://input/*.input.ron`.
    pub fn to_ron_pretty(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed to serialize InputConfigAsset to RON: {e}"))
    }

    /// Offline validation: checks dangling action refs, invalid deadzones, negative durations, and Chord/Combo cycles!
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if self.schema_version == 0 || self.schema_version > INPUT_ASSET_SCHEMA_VERSION {
            errors.push(format!(
                "Unsupported input asset schema_version {}",
                self.schema_version
            ));
        }

        // Validate actions & build dependency graph for ChordedAction/Combo cycle detection
        let mut deps: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (name, def) in &self.actions {
            if name.trim().is_empty() {
                errors.push("Action name must not be empty".into());
            }
            if !def.buffer_window_sec.is_finite() || def.buffer_window_sec < 0.0 {
                errors.push(format!(
                    "Action '{name}' has invalid buffer_window_sec {}",
                    def.buffer_window_sec
                ));
            }
            validate_modifiers(&format!("Action '{name}'"), &def.modifiers, &mut errors);
            for trig in &def.triggers {
                validate_trigger(&format!("Action '{name}'"), trig, &self.actions, &mut errors);
                match trig {
                    InputTrigger::ChordedAction { chord_action } => {
                        deps.entry(name.as_str())
                            .or_default()
                            .push(chord_action.as_str());
                    }
                    InputTrigger::Combo { steps, .. } => {
                        for st in steps {
                            deps.entry(name.as_str())
                                .or_default()
                                .push(st.action.as_str());
                        }
                    }
                    _ => {}
                }
            }
        }

        // Validate contexts & mappings
        for (ctx_name, ctx) in &self.contexts {
            for (idx, m) in ctx.mappings.iter().enumerate() {
                if !self.actions.contains_key(&m.action) {
                    errors.push(format!(
                        "Context '{ctx_name}' mapping #{idx} references unknown action '{}'",
                        m.action
                    ));
                }
                validate_modifiers(
                    &format!("Context '{ctx_name}' mapping #{idx}"),
                    &m.modifiers,
                    &mut errors,
                );
                for trig in &m.triggers {
                    validate_trigger(
                        &format!("Context '{ctx_name}' mapping #{idx}"),
                        trig,
                        &self.actions,
                        &mut errors,
                    );
                    if let InputTrigger::ChordedAction { chord_action } = trig {
                        deps.entry(m.action.as_str())
                            .or_default()
                            .push(chord_action.as_str());
                    }
                }
            }
        }

        // DFS cycle check across ChordedAction / Combo action references
        let mut visiting = HashSet::new();
        let mut visited = HashSet::new();
        for &node in deps.keys() {
            if has_cycle(node, &deps, &mut visiting, &mut visited) {
                errors.push(format!(
                    "Cyclic ChordedAction/Combo dependency detected involving action '{node}'"
                ));
            }
        }

        errors
    }
}

fn validate_modifiers(scope: &str, mods: &[InputModifier], errors: &mut Vec<String>) {
    for m in mods {
        match m {
            InputModifier::DeadZone { lower, upper, .. } => {
                if !lower.is_finite() || !upper.is_finite() || *lower < 0.0 || *upper > 1.0 || lower >= upper {
                    errors.push(format!(
                        "{scope}: DeadZone requires 0.0 <= lower ({lower}) < upper ({upper}) <= 1.0"
                    ));
                }
            }
            InputModifier::ResponseCurve { exponent } => {
                if !exponent.is_finite() || *exponent <= 0.0 {
                    errors.push(format!("{scope}: ResponseCurve exponent must be > 0 ({exponent})"));
                }
            }
            InputModifier::Smooth { speed } => {
                if !speed.is_finite() || *speed < 0.0 {
                    errors.push(format!("{scope}: Smooth speed must be >= 0 ({speed})"));
                }
            }
            InputModifier::Clamp { min, max } => {
                if !min.is_finite() || !max.is_finite() || min > max {
                    errors.push(format!("{scope}: Clamp requires min ({min}) <= max ({max})"));
                }
            }
            _ => {}
        }
    }
}

fn validate_trigger(
    scope: &str,
    trig: &InputTrigger,
    actions: &BTreeMap<String, InputActionDef>,
    errors: &mut Vec<String>,
) {
    match trig {
        InputTrigger::Hold { hold_time, .. } | InputTrigger::HoldAndRelease { hold_time, .. } => {
            if !hold_time.is_finite() || *hold_time <= 0.0 {
                errors.push(format!("{scope}: Hold time must be > 0 ({hold_time})"));
            }
        }
        InputTrigger::Tap { max_tap_time, .. } => {
            if !max_tap_time.is_finite() || *max_tap_time <= 0.0 {
                errors.push(format!("{scope}: Tap max_tap_time must be > 0 ({max_tap_time})"));
            }
        }
        InputTrigger::MultiTap {
            tap_count,
            max_tap_time,
            max_delay_between_taps,
            ..
        } => {
            if *tap_count < 2 {
                errors.push(format!("{scope}: MultiTap tap_count must be >= 2"));
            }
            if !max_tap_time.is_finite() || *max_tap_time <= 0.0 || !max_delay_between_taps.is_finite() || *max_delay_between_taps <= 0.0 {
                errors.push(format!("{scope}: MultiTap timings must be > 0"));
            }
        }
        InputTrigger::Pulse { interval, .. } => {
            if !interval.is_finite() || *interval <= 0.0 {
                errors.push(format!("{scope}: Pulse interval must be > 0 ({interval})"));
            }
        }
        InputTrigger::ChordedAction { chord_action } => {
            if !actions.contains_key(chord_action) {
                errors.push(format!(
                    "{scope}: ChordedAction references unknown action '{chord_action}'"
                ));
            }
        }
        InputTrigger::Combo {
            steps,
            cancel_actions,
        } => {
            if steps.is_empty() {
                errors.push(format!("{scope}: Combo must contain at least 1 step"));
            }
            for st in steps {
                if !actions.contains_key(&st.action) {
                    errors.push(format!(
                        "{scope}: Combo step references unknown action '{}'",
                        st.action
                    ));
                }
            }
            for ca in cancel_actions {
                if !actions.contains_key(ca) {
                    errors.push(format!(
                        "{scope}: Combo cancel_action references unknown action '{ca}'"
                    ));
                }
            }
        }
        _ => {}
    }
}

fn has_cycle<'a>(
    node: &'a str,
    deps: &BTreeMap<&'a str, Vec<&'a str>>,
    visiting: &mut HashSet<&'a str>,
    visited: &mut HashSet<&'a str>,
) -> bool {
    if visited.contains(node) {
        return false;
    }
    if !visiting.insert(node) {
        return true;
    }
    if let Some(nexts) = deps.get(node) {
        for &nx in nexts {
            if has_cycle(nx, deps, visiting, visited) {
                return true;
            }
        }
    }
    visiting.remove(node);
    visited.insert(node);
    false
}

/// Incremental per-user rebinding override persisted to `user://input_overrides.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RebindOverrideEntry {
    pub context: String,
    pub action: String,
    pub mapping_index: usize,
    pub new_source: InputBindingSource,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputRebindOverrides {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub entries: Vec<RebindOverrideEntry>,
}

impl InputRebindOverrides {
    pub fn set_override(
        &mut self,
        context: impl Into<String>,
        action: impl Into<String>,
        mapping_index: usize,
        new_source: InputBindingSource,
    ) {
        let ctx = context.into();
        let act = action.into();
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.context == ctx && e.action == act && e.mapping_index == mapping_index)
        {
            existing.new_source = new_source;
        } else {
            self.entries.push(RebindOverrideEntry {
                context: ctx,
                action: act,
                mapping_index,
                new_source,
            });
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Detect conflicting bindings inside the same context that share any physical key.
    pub fn detect_conflicts(
        &self,
        asset: &InputConfigAsset,
        context: &str,
        candidate: &InputBindingSource,
        ignore_mapping_index: Option<usize>,
    ) -> Vec<(usize, String)> {
        let Some(imc) = asset.contexts.get(context) else {
            return Vec::new();
        };
        let cand_keys: HashSet<&InputKey> = candidate.referenced_keys().into_iter().collect();
        let mut conflicts = Vec::new();
        for (idx, m) in imc.mappings.iter().enumerate() {
            if ignore_mapping_index == Some(idx) {
                continue;
            }
            let effective_src = self
                .entries
                .iter()
                .find(|e| e.context == context && e.mapping_index == idx)
                .map(|e| &e.new_source)
                .unwrap_or(&m.source);
            if effective_src
                .referenced_keys()
                .iter()
                .any(|k| cand_keys.contains(k))
            {
                conflicts.push((idx, m.action.clone()));
            }
        }
        conflicts
    }

    pub fn to_ron_pretty(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed to serialize InputRebindOverrides: {e}"))
    }

    pub fn from_ron_or_json(text: &str) -> Result<Self, String> {
        ron::from_str::<Self>(text)
            .or_else(|r| serde_json::from_str::<Self>(text).map_err(|j| format!("RON: {r}; JSON: {j}")))
    }
}
