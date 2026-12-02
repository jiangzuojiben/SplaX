use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_one() -> f32 {
    1.0
}

fn default_crossfade() -> f32 {
    0.15
}

/// Typed animation state-machine parameter (aligned with Unity/Unreal/Ink Studio `K.anim.machine`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum AnimParamValue {
    Float(f32),
    Bool(bool),
    Int(i32),
    Trigger(bool),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    Greater,
    GreaterEq,
    Less,
    LessEq,
    Eq,
    NotEq,
}

impl CompareOp {
    pub fn eval_f32(self, a: f32, b: f32) -> bool {
        if !a.is_finite() || !b.is_finite() {
            return false;
        }
        match self {
            CompareOp::Greater => a > b,
            CompareOp::GreaterEq => a >= b,
            CompareOp::Less => a < b,
            CompareOp::LessEq => a <= b,
            CompareOp::Eq => (a - b).abs() < 1e-4,
            CompareOp::NotEq => (a - b).abs() >= 1e-4,
        }
    }

    pub fn eval_i32(self, a: i32, b: i32) -> bool {
        match self {
            CompareOp::Greater => a > b,
            CompareOp::GreaterEq => a >= b,
            CompareOp::Less => a < b,
            CompareOp::LessEq => a <= b,
            CompareOp::Eq => a == b,
            CompareOp::NotEq => a != b,
        }
    }
}

/// Guard condition on an `AnimTransition` (all conditions on a transition must hold — logical AND).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TransitionCondition {
    Float {
        param: String,
        op: CompareOp,
        value: f32,
    },
    Bool {
        param: String,
        expected: bool,
    },
    Int {
        param: String,
        op: CompareOp,
        value: i32,
    },
    Trigger {
        param: String,
    },
    /// Fires once normalized clip progress (`state_time / duration`) reaches `normalized` in `[0, 1]`.
    ExitTime {
        normalized: f32,
    },
}

impl TransitionCondition {
    pub fn evaluate(&self, params: &BTreeMap<String, AnimParamValue>, normalized_time: f32) -> bool {
        match self {
            TransitionCondition::Float { param, op, value } => match params.get(param) {
                Some(AnimParamValue::Float(v)) => op.eval_f32(*v, *value),
                _ => false,
            },
            TransitionCondition::Bool { param, expected } => match params.get(param) {
                Some(AnimParamValue::Bool(v)) => v == expected,
                _ => false,
            },
            TransitionCondition::Int { param, op, value } => match params.get(param) {
                Some(AnimParamValue::Int(v)) => op.eval_i32(*v, *value),
                _ => false,
            },
            TransitionCondition::Trigger { param } => match params.get(param) {
                Some(AnimParamValue::Trigger(true)) => true,
                _ => false,
            },
            TransitionCondition::ExitTime { normalized } => {
                normalized.is_finite() && normalized_time >= normalized.clamp(0.0, 1.0) - 1e-5
            }
        }
    }
}

/// Directed state transition with crossfade duration and priority ordering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnimTransition {
    /// Source state name, or `"*"` for Any-State transitions (e.g. `HitReact` or `Attack_Slam`).
    pub from_state: String,
    pub to_state: String,
    #[serde(default)]
    pub conditions: Vec<TransitionCondition>,
    #[serde(default = "default_crossfade")]
    pub crossfade_duration: f32,
    /// Higher priority transitions are checked first.
    #[serde(default)]
    pub priority: i32,
}

/// Single node inside an `AnimStateMachine`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnimState {
    pub name: String,
    pub clip_name: String,
    #[serde(default = "default_one")]
    pub speed: f32,
    /// Optional override for the clip's `looping` flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub looping: Option<bool>,
}

/// Data-driven finite animation state machine with crossfade blending & trigger consumption.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnimStateMachine {
    pub entry_state: String,
    #[serde(default)]
    pub states: Vec<AnimState>,
    #[serde(default)]
    pub transitions: Vec<AnimTransition>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub initial_params: BTreeMap<String, AnimParamValue>,
}

impl AnimStateMachine {
    pub fn find_state(&self, name: &str) -> Option<&AnimState> {
        self.states
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(name))
    }

    /// Select the highest-priority satisfied transition leaving `current_state` (or `"*"`).
    pub fn pick_transition(
        &self,
        current_state: &str,
        params: &BTreeMap<String, AnimParamValue>,
        normalized_time: f32,
    ) -> Option<&AnimTransition> {
        let mut best: Option<&AnimTransition> = None;
        for tr in &self.transitions {
            if self.find_state(&tr.to_state).is_none() {
                continue;
            }
            let matches_from =
                tr.from_state == "*" || tr.from_state.eq_ignore_ascii_case(current_state);
            if !matches_from {
                continue;
            }
            // Prevent Any-State from self-looping unconditionally unless a Trigger explicitly re-triggers it
            if tr.from_state == "*"
                && tr.to_state.eq_ignore_ascii_case(current_state)
                && !tr
                    .conditions
                    .iter()
                    .any(|c| matches!(c, TransitionCondition::Trigger { .. }))
            {
                continue;
            }
            if tr.conditions.is_empty() {
                continue;
            }
            if !tr
                .conditions
                .iter()
                .all(|c| c.evaluate(params, normalized_time))
            {
                continue;
            }
            if best.map(|b| tr.priority > b.priority).unwrap_or(true) {
                best = Some(tr);
            }
        }
        best
    }
}

/// Active crossfade blend state tracked at runtime inside `AnimPlayerComp`.
#[derive(Clone, Debug)]
pub struct ActiveCrossfade {
    pub from_clip: String,
    pub from_time: f32,
    pub from_speed: f32,
    pub from_looping: bool,
    pub elapsed: f32,
    pub duration: f32,
}

impl ActiveCrossfade {
    pub fn alpha(&self) -> f32 {
        if self.duration <= 1e-5 {
            1.0
        } else {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        }
    }
}
