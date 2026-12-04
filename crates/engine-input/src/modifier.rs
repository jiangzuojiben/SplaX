use crate::value::{InputValue, InputValueType, sanitize};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum DeadZoneKind {
    Axial,
    #[default]
    Radial,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum SwizzleOrder {
    YXZ,
    ZYX,
    XZY,
    YZX,
    ZXY,
}

/// Unreal Enhanced Input / Unity Processor style value modifier executed in pipeline order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum InputModifier {
    /// Filter stick/trigger drift below `lower` and saturate at `upper`, remapping `[lower, upper]` -> `[0, 1]`.
    DeadZone {
        #[serde(default = "default_dz_lower")]
        lower: f32,
        #[serde(default = "default_dz_upper")]
        upper: f32,
        #[serde(default)]
        kind: DeadZoneKind,
    },
    /// Invert selected components (`-x`, `-y`, `-z`).
    Negate {
        #[serde(default = "default_true")]
        x: bool,
        #[serde(default = "default_true")]
        y: bool,
        #[serde(default = "default_true")]
        z: bool,
    },
    /// Reorder `[x, y, z]` components (e.g. map 1D key onto Y axis via `YXZ`).
    Swizzle(SwizzleOrder),
    /// Per-axis sensitivity multiplier `[sx, sy, sz]`.
    Scale { factor: [f32; 3] },
    /// Multiply by frame/tick delta time `dt` for frame-rate independent continuous axes.
    ScaleByDeltaTime,
    /// Non-linear exponential response curve `sign(v) * |v|^exponent` (e.g. `2.0` for fine aim).
    ResponseCurve {
        #[serde(default = "default_curve_exp")]
        exponent: f32,
    },
    /// Exponential smoothing filter `alpha = 1 - exp(-speed * dt)` for buttery keyboard/stick ramps.
    Smooth {
        #[serde(default = "default_smooth_speed")]
        speed: f32,
    },
    /// Clamp each active component to `[min, max]`.
    Clamp { min: f32, max: f32 },
}

fn default_dz_lower() -> f32 {
    0.15
}
fn default_dz_upper() -> f32 {
    0.95
}
fn default_true() -> bool {
    true
}
fn default_curve_exp() -> f32 {
    2.0
}
fn default_smooth_speed() -> f32 {
    12.0
}

/// Persistent per-modifier runtime scratch state (for stateful modifiers like `Smooth`).
#[derive(Clone, Debug, Default)]
pub struct ModifierRuntimeState {
    pub prev_smoothed: [f32; 3],
    pub initialized: bool,
}

impl InputModifier {
    pub fn apply(
        &self,
        mut val: InputValue,
        dt: f32,
        state: &mut ModifierRuntimeState,
    ) -> InputValue {
        let dt = if dt.is_finite() && dt >= 0.0 { dt } else { 0.0 };
        for c in &mut val.raw {
            *c = sanitize(*c);
        }
        match *self {
            InputModifier::DeadZone { lower, upper, kind } => {
                let lo = sanitize(lower).clamp(0.0, 0.99);
                let hi = sanitize(upper).clamp(lo + 1e-4, 1.0);
                let remap = |m: f32| -> f32 {
                    if m <= lo {
                        0.0
                    } else if m >= hi {
                        1.0
                    } else {
                        (m - lo) / (hi - lo)
                    }
                };
                match kind {
                    DeadZoneKind::Axial => {
                        for c in &mut val.raw {
                            let s = c.signum();
                            *c = s * remap(c.abs());
                        }
                    }
                    DeadZoneKind::Radial => {
                        let mag = val.magnitude();
                        if mag <= lo {
                            val.raw = [0.0; 3];
                        } else {
                            let scale = remap(mag) / mag;
                            val.raw[0] *= scale;
                            val.raw[1] *= scale;
                            val.raw[2] *= scale;
                        }
                    }
                }
            }
            InputModifier::Negate { x, y, z } => {
                if x {
                    val.raw[0] = -val.raw[0];
                }
                if y {
                    val.raw[1] = -val.raw[1];
                }
                if z {
                    val.raw[2] = -val.raw[2];
                }
            }
            InputModifier::Swizzle(order) => {
                let [x, y, z] = val.raw;
                val.raw = match order {
                    SwizzleOrder::YXZ => [y, x, z],
                    SwizzleOrder::ZYX => [z, y, x],
                    SwizzleOrder::XZY => [x, z, y],
                    SwizzleOrder::YZX => [y, z, x],
                    SwizzleOrder::ZXY => [z, x, y],
                };
            }
            InputModifier::Scale { factor } => {
                val.raw[0] *= sanitize(factor[0]);
                val.raw[1] *= sanitize(factor[1]);
                val.raw[2] *= sanitize(factor[2]);
            }
            InputModifier::ScaleByDeltaTime => {
                val.raw[0] *= dt;
                val.raw[1] *= dt;
                val.raw[2] *= dt;
            }
            InputModifier::ResponseCurve { exponent } => {
                let exp = sanitize(exponent).clamp(0.05, 10.0);
                for c in &mut val.raw {
                    *c = c.signum() * c.abs().powf(exp);
                }
            }
            InputModifier::Smooth { speed } => {
                let spd = sanitize(speed).max(0.0);
                if !state.initialized {
                    state.prev_smoothed = val.raw;
                    state.initialized = true;
                } else {
                    let alpha = (1.0 - (-spd * dt).exp()).clamp(0.0, 1.0);
                    for i in 0..3 {
                        state.prev_smoothed[i] += (val.raw[i] - state.prev_smoothed[i]) * alpha;
                        if state.prev_smoothed[i].abs() < 1e-5 && val.raw[i] == 0.0 {
                            state.prev_smoothed[i] = 0.0;
                        }
                    }
                    val.raw = state.prev_smoothed;
                }
            }
            InputModifier::Clamp { min, max } => {
                let lo = sanitize(min);
                let hi = sanitize(max).max(lo);
                let active_dims = match val.value_type {
                    InputValueType::Digital | InputValueType::Axis1D => 1,
                    InputValueType::Axis2D => 2,
                    InputValueType::Axis3D => 3,
                };
                for i in 0..active_dims {
                    val.raw[i] = val.raw[i].clamp(lo, hi);
                }
            }
        }
        for c in &mut val.raw {
            *c = sanitize(*c);
        }
        val
    }
}

/// Apply an ordered slice of modifiers with matching persistent states.
pub fn apply_modifiers(
    modifiers: &[InputModifier],
    mut value: InputValue,
    dt: f32,
    states: &mut Vec<ModifierRuntimeState>,
) -> InputValue {
    if states.len() < modifiers.len() {
        states.resize_with(modifiers.len(), ModifierRuntimeState::default);
    }
    for (i, m) in modifiers.iter().enumerate() {
        value = m.apply(value, dt, &mut states[i]);
    }
    value
}
