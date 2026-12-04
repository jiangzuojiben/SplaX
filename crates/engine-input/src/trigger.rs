use crate::value::InputValue;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Unreal Enhanced Input 5-state trigger lifecycle emitted every tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum TriggerEvent {
    #[default]
    None,
    /// Actuation began this tick, before trigger condition is satisfied (or simultaneous with Triggered).
    Started,
    /// Trigger condition is actively being evaluated (e.g. holding for `Hold`, waiting for next `MultiTap`).
    Ongoing,
    /// Trigger condition succeeded!
    Triggered,
    /// Trigger completed cleanly (e.g. button released after `Down` or one-shot `Hold` finished).
    Completed,
    /// Trigger evaluation was aborted before succeeding (e.g. released early on `Hold`, timed out on `Tap`/`Combo`).
    Canceled,
}

impl TriggerEvent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Started => "Started",
            Self::Ongoing => "Ongoing",
            Self::Triggered => "Triggered",
            Self::Completed => "Completed",
            Self::Canceled => "Canceled",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "idle" => Some(Self::None),
            "started" | "start" => Some(Self::Started),
            "ongoing" | "holding" => Some(Self::Ongoing),
            "triggered" | "trigger" | "performed" => Some(Self::Triggered),
            "completed" | "complete" | "released" => Some(Self::Completed),
            "canceled" | "cancelled" | "cancel" => Some(Self::Canceled),
            _ => None,
        }
    }
}

/// One sequential step in a `Combo` trigger (e.g. Down -> Forward -> Attack).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComboStep {
    /// Action name that must fire to advance this step.
    pub action: String,
    /// Required trigger event on that action (defaults to `Triggered` or `Started`).
    #[serde(default = "default_combo_event")]
    pub trigger_event: TriggerEvent,
    /// Maximum time allowed from the previous step before the combo resets.
    #[serde(default = "default_combo_delay")]
    pub max_delay_sec: f32,
}

fn default_combo_event() -> TriggerEvent {
    TriggerEvent::Triggered
}
fn default_combo_delay() -> f32 {
    0.45
}
fn default_actuation() -> f32 {
    0.5
}
fn default_true() -> bool {
    true
}

/// Unreal Enhanced Input / Unity Interaction trigger definitions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum InputTrigger {
    /// Fires `Triggered` every tick while value magnitude >= `actuation_threshold`.
    Down {
        #[serde(default = "default_actuation")]
        actuation_threshold: f32,
    },
    /// Fires `Triggered` once on the rising edge when actuated.
    Pressed {
        #[serde(default = "default_actuation")]
        actuation_threshold: f32,
    },
    /// Emits `Ongoing` while held, then fires `Triggered` on the falling edge (release).
    Released {
        #[serde(default = "default_actuation")]
        actuation_threshold: f32,
    },
    /// Emits `Ongoing` while held; once held >= `hold_time`, fires `Triggered` (once if `is_one_shot`, else every tick).
    Hold {
        hold_time: f32,
        #[serde(default = "default_true")]
        is_one_shot: bool,
        #[serde(default = "default_actuation")]
        actuation_threshold: f32,
    },
    /// Emits `Ongoing` while held; fires `Triggered` on release ONLY if held >= `hold_time` (otherwise `Canceled`).
    HoldAndRelease {
        hold_time: f32,
        #[serde(default = "default_actuation")]
        actuation_threshold: f32,
    },
    /// Fires `Triggered` on release ONLY if held <= `max_tap_time` (if held longer, emits `Canceled`).
    Tap {
        max_tap_time: f32,
        #[serde(default = "default_actuation")]
        actuation_threshold: f32,
    },
    /// Fires `Triggered` when tapped `tap_count` times with each tap <= `max_tap_time` and gap <= `max_delay_between_taps`.
    MultiTap {
        tap_count: u8,
        max_tap_time: f32,
        max_delay_between_taps: f32,
        #[serde(default = "default_actuation")]
        actuation_threshold: f32,
    },
    /// Periodically fires `Triggered` every `interval` seconds while held (optional `trigger_limit`, 0 = infinite).
    Pulse {
        interval: f32,
        #[serde(default = "default_true")]
        trigger_on_start: bool,
        #[serde(default)]
        trigger_limit: u32,
        #[serde(default = "default_actuation")]
        actuation_threshold: f32,
    },
    /// Implicit blocker: requires another named Action to currently be `Triggered` (e.g. Aim + Shoot).
    ChordedAction { chord_action: String },
    /// Sequential multi-action combo (e.g. `Dash` -> `LightAttack`).
    Combo {
        steps: Vec<ComboStep>,
        #[serde(default)]
        cancel_actions: Vec<String>,
    },
}

impl Default for InputTrigger {
    fn default() -> Self {
        Self::Down {
            actuation_threshold: 0.5,
        }
    }
}

/// Evaluation snapshot of already-resolved actions (used by `ChordedAction` and `Combo`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ResolvedActionBrief {
    pub event: TriggerEvent,
    pub triggered: bool,
    pub started: bool,
    pub completed: bool,
}

/// Persistent per-trigger runtime state.
#[derive(Clone, Debug, Default)]
pub struct TriggerRuntimeState {
    pub was_actuated: bool,
    pub held_time: f32,
    pub triggered_once: bool,
    pub was_triggered: bool,
    pub tap_count_so_far: u8,
    pub gap_timer: f32,
    pub awaiting_next_tap: bool,
    pub tap_exceeded: bool,
    pub pulse_timer: f32,
    pub pulse_count: u32,
    pub combo_index: usize,
    pub combo_timer: f32,
}

impl TriggerRuntimeState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Result of evaluating a single trigger on a tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct TriggerEvalResult {
    pub event: TriggerEvent,
    pub started_this_tick: bool,
    pub ongoing_time: f32,
}

impl InputTrigger {
    pub fn is_blocker(&self) -> bool {
        matches!(self, Self::ChordedAction { .. })
    }

    pub fn evaluate(
        &self,
        value: InputValue,
        dt: f32,
        state: &mut TriggerRuntimeState,
        other_actions: &HashMap<String, ResolvedActionBrief>,
    ) -> TriggerEvalResult {
        let dt = if dt.is_finite() && dt >= 0.0 { dt } else { 0.0 };
        match self {
            InputTrigger::Down {
                actuation_threshold,
            } => {
                let act = value.is_actuated(*actuation_threshold);
                let started = act && !state.was_actuated;
                let event = if act {
                    state.held_time += dt;
                    state.was_triggered = true;
                    TriggerEvent::Triggered
                } else if state.was_actuated {
                    state.held_time = 0.0;
                    state.was_triggered = false;
                    TriggerEvent::Completed
                } else {
                    state.held_time = 0.0;
                    TriggerEvent::None
                };
                state.was_actuated = act;
                TriggerEvalResult {
                    event,
                    started_this_tick: started,
                    ongoing_time: state.held_time,
                }
            }

            InputTrigger::Pressed {
                actuation_threshold,
            } => {
                let act = value.is_actuated(*actuation_threshold);
                let started = act && !state.was_actuated;
                let event = if started {
                    state.was_triggered = true;
                    TriggerEvent::Triggered
                } else if !act && state.was_actuated {
                    state.was_triggered = false;
                    TriggerEvent::Completed
                } else {
                    TriggerEvent::None
                };
                state.was_actuated = act;
                TriggerEvalResult {
                    event,
                    started_this_tick: started,
                    ongoing_time: 0.0,
                }
            }

            InputTrigger::Released {
                actuation_threshold,
            } => {
                let act = value.is_actuated(*actuation_threshold);
                let started = act && !state.was_actuated;
                let event = if act {
                    state.held_time += dt;
                    if started {
                        TriggerEvent::Started
                    } else {
                        TriggerEvent::Ongoing
                    }
                } else if state.was_actuated {
                    let prev_held = state.held_time;
                    state.held_time = 0.0;
                    state.was_actuated = false;
                    return TriggerEvalResult {
                        event: TriggerEvent::Triggered,
                        started_this_tick: false,
                        ongoing_time: prev_held,
                    };
                } else {
                    state.held_time = 0.0;
                    TriggerEvent::None
                };
                state.was_actuated = act;
                TriggerEvalResult {
                    event,
                    started_this_tick: started,
                    ongoing_time: state.held_time,
                }
            }

            InputTrigger::Hold {
                hold_time,
                is_one_shot,
                actuation_threshold,
            } => {
                let target = hold_time.max(0.0);
                let act = value.is_actuated(*actuation_threshold);
                let started = act && !state.was_actuated;
                let event = if act {
                    if started {
                        state.held_time = 0.0;
                        state.triggered_once = false;
                    }
                    state.held_time += dt;
                    if state.held_time >= target {
                        if *is_one_shot {
                            if !state.triggered_once {
                                state.triggered_once = true;
                                state.was_triggered = true;
                                TriggerEvent::Triggered
                            } else {
                                TriggerEvent::None
                            }
                        } else {
                            state.was_triggered = true;
                            TriggerEvent::Triggered
                        }
                    } else if started {
                        TriggerEvent::Started
                    } else {
                        TriggerEvent::Ongoing
                    }
                } else if state.was_actuated {
                    let ev = if state.was_triggered {
                        TriggerEvent::Completed
                    } else {
                        TriggerEvent::Canceled
                    };
                    state.held_time = 0.0;
                    state.triggered_once = false;
                    state.was_triggered = false;
                    ev
                } else {
                    TriggerEvent::None
                };
                state.was_actuated = act;
                TriggerEvalResult {
                    event,
                    started_this_tick: started,
                    ongoing_time: state.held_time,
                }
            }

            InputTrigger::HoldAndRelease {
                hold_time,
                actuation_threshold,
            } => {
                let target = hold_time.max(0.0);
                let act = value.is_actuated(*actuation_threshold);
                let started = act && !state.was_actuated;
                let event = if act {
                    if started {
                        state.held_time = 0.0;
                    }
                    state.held_time += dt;
                    if started {
                        TriggerEvent::Started
                    } else {
                        TriggerEvent::Ongoing
                    }
                } else if state.was_actuated {
                    let held = state.held_time;
                    state.held_time = 0.0;
                    state.was_actuated = false;
                    let ev = if held >= target {
                        TriggerEvent::Triggered
                    } else {
                        TriggerEvent::Canceled
                    };
                    return TriggerEvalResult {
                        event: ev,
                        started_this_tick: false,
                        ongoing_time: held,
                    };
                } else {
                    TriggerEvent::None
                };
                state.was_actuated = act;
                TriggerEvalResult {
                    event,
                    started_this_tick: started,
                    ongoing_time: state.held_time,
                }
            }

            InputTrigger::Tap {
                max_tap_time,
                actuation_threshold,
            } => {
                let limit = max_tap_time.max(1e-3);
                let act = value.is_actuated(*actuation_threshold);
                let started = act && !state.was_actuated;
                let event = if act {
                    if started {
                        state.held_time = 0.0;
                        state.tap_exceeded = false;
                    }
                    state.held_time += dt;
                    if state.held_time > limit {
                        if !state.tap_exceeded {
                            state.tap_exceeded = true;
                            TriggerEvent::Canceled
                        } else {
                            TriggerEvent::None
                        }
                    } else if started {
                        TriggerEvent::Started
                    } else {
                        TriggerEvent::Ongoing
                    }
                } else if state.was_actuated {
                    let ev = if !state.tap_exceeded && state.held_time <= limit {
                        TriggerEvent::Triggered
                    } else {
                        TriggerEvent::None
                    };
                    state.held_time = 0.0;
                    state.tap_exceeded = false;
                    ev
                } else {
                    TriggerEvent::None
                };
                state.was_actuated = act;
                TriggerEvalResult {
                    event,
                    started_this_tick: started,
                    ongoing_time: state.held_time,
                }
            }

            InputTrigger::MultiTap {
                tap_count,
                max_tap_time,
                max_delay_between_taps,
                actuation_threshold,
            } => {
                let req_taps = (*tap_count).max(2);
                let tap_lim = max_tap_time.max(1e-3);
                let gap_lim = max_delay_between_taps.max(1e-3);
                let act = value.is_actuated(*actuation_threshold);
                let started = act && !state.was_actuated;

                let event = if act {
                    if started {
                        state.held_time = 0.0;
                        state.tap_exceeded = false;
                        state.awaiting_next_tap = false;
                        state.gap_timer = 0.0;
                    }
                    state.held_time += dt;
                    if state.held_time > tap_lim {
                        let ev = if !state.tap_exceeded {
                            state.tap_exceeded = true;
                            state.tap_count_so_far = 0;
                            TriggerEvent::Canceled
                        } else {
                            TriggerEvent::None
                        };
                        ev
                    } else if started && state.tap_count_so_far == 0 {
                        TriggerEvent::Started
                    } else {
                        TriggerEvent::Ongoing
                    }
                } else if state.was_actuated {
                    let valid_tap = !state.tap_exceeded && state.held_time <= tap_lim;
                    state.held_time = 0.0;
                    state.tap_exceeded = false;
                    if valid_tap {
                        state.tap_count_so_far = state.tap_count_so_far.saturating_add(1);
                        if state.tap_count_so_far >= req_taps {
                            state.tap_count_so_far = 0;
                            state.awaiting_next_tap = false;
                            state.gap_timer = 0.0;
                            TriggerEvent::Triggered
                        } else {
                            state.awaiting_next_tap = true;
                            state.gap_timer = 0.0;
                            TriggerEvent::Ongoing
                        }
                    } else {
                        state.tap_count_so_far = 0;
                        state.awaiting_next_tap = false;
                        TriggerEvent::None
                    }
                } else if state.awaiting_next_tap {
                    state.gap_timer += dt;
                    if state.gap_timer > gap_lim {
                        state.tap_count_so_far = 0;
                        state.awaiting_next_tap = false;
                        state.gap_timer = 0.0;
                        TriggerEvent::Canceled
                    } else {
                        TriggerEvent::Ongoing
                    }
                } else {
                    TriggerEvent::None
                };

                state.was_actuated = act;
                TriggerEvalResult {
                    event,
                    started_this_tick: started && state.tap_count_so_far == 0,
                    ongoing_time: if act { state.held_time } else { state.gap_timer },
                }
            }

            InputTrigger::Pulse {
                interval,
                trigger_on_start,
                trigger_limit,
                actuation_threshold,
            } => {
                let iv = interval.max(1e-3);
                let act = value.is_actuated(*actuation_threshold);
                let started = act && !state.was_actuated;
                let event = if act {
                    if started {
                        state.pulse_timer = 0.0;
                        state.pulse_count = 0;
                        state.held_time = 0.0;
                        if *trigger_on_start && (*trigger_limit == 0 || state.pulse_count < *trigger_limit) {
                            state.pulse_count += 1;
                            state.was_triggered = true;
                            TriggerEvent::Triggered
                        } else {
                            TriggerEvent::Started
                        }
                    } else {
                        state.held_time += dt;
                        state.pulse_timer += dt;
                        if state.pulse_timer >= iv
                            && (*trigger_limit == 0 || state.pulse_count < *trigger_limit)
                        {
                            state.pulse_timer -= iv;
                            state.pulse_count += 1;
                            state.was_triggered = true;
                            TriggerEvent::Triggered
                        } else {
                            TriggerEvent::Ongoing
                        }
                    }
                } else if state.was_actuated {
                    let ev = if state.was_triggered {
                        TriggerEvent::Completed
                    } else {
                        TriggerEvent::Canceled
                    };
                    state.pulse_timer = 0.0;
                    state.pulse_count = 0;
                    state.held_time = 0.0;
                    state.was_triggered = false;
                    ev
                } else {
                    TriggerEvent::None
                };
                state.was_actuated = act;
                TriggerEvalResult {
                    event,
                    started_this_tick: started,
                    ongoing_time: state.held_time,
                }
            }

            InputTrigger::ChordedAction { chord_action } => {
                let satisfied = other_actions
                    .get(chord_action)
                    .map(|b| b.triggered)
                    .unwrap_or(false);
                let event = if satisfied {
                    TriggerEvent::Triggered
                } else {
                    TriggerEvent::None
                };
                TriggerEvalResult {
                    event,
                    started_this_tick: false,
                    ongoing_time: 0.0,
                }
            }

            InputTrigger::Combo {
                steps,
                cancel_actions,
            } => {
                if steps.is_empty() {
                    return TriggerEvalResult::default();
                }
                // Check explicit cancel actions first
                if state.combo_index > 0 {
                    for cancel_act in cancel_actions {
                        if other_actions
                            .get(cancel_act)
                            .map(|b| b.triggered || b.started)
                            .unwrap_or(false)
                        {
                            state.combo_index = 0;
                            state.combo_timer = 0.0;
                            return TriggerEvalResult {
                                event: TriggerEvent::Canceled,
                                started_this_tick: false,
                                ongoing_time: 0.0,
                            };
                        }
                    }
                    // Advance inter-step timeout
                    state.combo_timer += dt;
                    let max_d = steps[state.combo_index].max_delay_sec.max(1e-3);
                    if state.combo_timer > max_d {
                        state.combo_index = 0;
                        state.combo_timer = 0.0;
                        return TriggerEvalResult {
                            event: TriggerEvent::Canceled,
                            started_this_tick: false,
                            ongoing_time: 0.0,
                        };
                    }
                }

                let cur_step = &steps[state.combo_index];
                let step_matched = other_actions
                    .get(&cur_step.action)
                    .map(|b| match cur_step.trigger_event {
                        TriggerEvent::Started => b.started || b.event == TriggerEvent::Started,
                        TriggerEvent::Triggered => b.triggered || b.event == TriggerEvent::Triggered,
                        TriggerEvent::Completed => b.completed || b.event == TriggerEvent::Completed,
                        other => b.event == other,
                    })
                    .unwrap_or(false);

                if step_matched {
                    let was_zero = state.combo_index == 0;
                    state.combo_index += 1;
                    state.combo_timer = 0.0;
                    if state.combo_index >= steps.len() {
                        state.combo_index = 0;
                        return TriggerEvalResult {
                            event: TriggerEvent::Triggered,
                            started_this_tick: was_zero,
                            ongoing_time: 0.0,
                        };
                    } else {
                        return TriggerEvalResult {
                            event: if was_zero {
                                TriggerEvent::Started
                            } else {
                                TriggerEvent::Ongoing
                            },
                            started_this_tick: was_zero,
                            ongoing_time: 0.0,
                        };
                    }
                }

                if state.combo_index > 0 {
                    TriggerEvalResult {
                        event: TriggerEvent::Ongoing,
                        started_this_tick: false,
                        ongoing_time: state.combo_timer,
                    }
                } else {
                    TriggerEvalResult::default()
                }
            }
        }
    }
}
