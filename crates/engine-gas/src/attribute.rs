use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Dual-value RPG/Action attribute matching Unreal's `FGameplayAttributeData`:
/// - `base`: permanent value modified by `Instant` / periodic `GameplayEffect`s
/// - `current`: aggregated live value recomputed deterministically from `base` + active `Duration`/`Infinite` modifiers
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttributeValue {
    pub base: f32,
    #[serde(default)]
    pub current: f32,
}

impl AttributeValue {
    pub fn new(value: f32) -> Self {
        Self {
            base: value,
            current: value,
        }
    }
}

/// Optional clamping rule for an attribute (e.g. `Health` in `[0.0, MaxHealth]`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttributeClamp {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_attribute: Option<String>,
}

/// Unreal `EGameplayModOp::Type` modifier operation evaluated in strict aggregator order:
/// `((Base + sum(Add)) * prod(Multiply) / prod(Divide))` then `Override` (if any).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModifierOp {
    Add,
    Multiply,
    Divide,
    Override,
}

/// Data-driven attribute collection supporting arbitrary named stats and Unreal-style aggregation & clamping.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct AttributeSet {
    #[serde(default)]
    pub attributes: BTreeMap<String, AttributeValue>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub clamps: BTreeMap<String, AttributeClamp>,
}

impl AttributeSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Standard starter combat attribute set (`Health`, `MaxHealth`, `Mana`, `MaxMana`, `AttackPower`, `Armor`, `MoveSpeed`).
    pub fn combat_defaults(max_health: f32, max_mana: f32, attack_power: f32) -> Self {
        let mut set = Self::new();
        set.define("MaxHealth", max_health, Some(AttributeClamp { min: Some(1.0), max: None, max_attribute: None }));
        set.define(
            "Health",
            max_health,
            Some(AttributeClamp {
                min: Some(0.0),
                max: None,
                max_attribute: Some("MaxHealth".to_string()),
            }),
        );
        set.define("MaxMana", max_mana, Some(AttributeClamp { min: Some(0.0), max: None, max_attribute: None }));
        set.define(
            "Mana",
            max_mana,
            Some(AttributeClamp {
                min: Some(0.0),
                max: None,
                max_attribute: Some("MaxMana".to_string()),
            }),
        );
        set.define("AttackPower", attack_power, Some(AttributeClamp { min: Some(0.0), max: None, max_attribute: None }));
        set.define("Armor", 0.0, Some(AttributeClamp { min: Some(0.0), max: None, max_attribute: None }));
        set.define("MoveSpeed", 4.0, Some(AttributeClamp { min: Some(0.0), max: None, max_attribute: None }));
        set
    }

    pub fn define(&mut self, name: impl Into<String>, value: f32, clamp: Option<AttributeClamp>) {
        let key = name.into();
        self.attributes.insert(key.clone(), AttributeValue::new(value));
        if let Some(c) = clamp {
            self.clamps.insert(key, c);
        }
    }

    pub fn contains(&self, name: &str) -> bool {
        self.attributes.contains_key(name)
    }

    pub fn get_base(&self, name: &str) -> Option<f32> {
        self.attributes.get(name).map(|v| v.base)
    }

    pub fn get_current(&self, name: &str) -> Option<f32> {
        self.attributes.get(name).map(|v| v.current)
    }

    /// Synchronize `current = base` for every attribute (used at Edit init / Stop rollback).
    pub fn sync_current_to_base(&mut self) {
        let keys: Vec<String> = self.attributes.keys().cloned().collect();
        for k in keys {
            if let Some(v) = self.attributes.get_mut(&k) {
                v.current = v.base;
            }
        }
        self.apply_all_clamps(true);
    }

    /// Permanently mutate an attribute's `base` value (from an `Instant` or periodic `GameplayEffect`).
    pub fn apply_instant_modifier(&mut self, name: &str, op: ModifierOp, magnitude: f32) {
        let cur_base = self.attributes.get(name).map(|v| v.base).unwrap_or(0.0);
        let next = match op {
            ModifierOp::Add => cur_base + magnitude,
            ModifierOp::Multiply => cur_base * magnitude,
            ModifierOp::Divide => {
                if magnitude.abs() > 1e-6 {
                    cur_base / magnitude
                } else {
                    cur_base
                }
            }
            ModifierOp::Override => magnitude,
        };
        let clamped = self.clamp_value(name, next, true);
        let entry = self
            .attributes
            .entry(name.to_string())
            .or_insert_with(|| AttributeValue::new(clamped));
        entry.base = clamped;
        entry.current = clamped;
        // Re-clamp any dependent attributes (e.g. Health.base <= MaxHealth.base)
        self.apply_all_clamps(true);
    }

    pub fn set_base(&mut self, name: &str, value: f32) {
        let clamped = self.clamp_value(name, value, true);
        let entry = self
            .attributes
            .entry(name.to_string())
            .or_insert_with(|| AttributeValue::new(clamped));
        entry.base = clamped;
        entry.current = clamped;
        self.apply_all_clamps(true);
    }

    /// Recompute `current` across all attributes from `base` + active non-instant modifiers using
    /// strict Unreal `FAggregator` order (`Add -> Multiply -> Divide -> Override`) followed by two-pass clamping
    /// (independent attributes first, `max_attribute`-dependent attributes like `Health <= MaxHealth` second).
    pub fn recalculate_current(&mut self, active_mods: &[(String, ModifierOp, f32)]) {
        #[derive(Default)]
        struct Agg {
            add: f32,
            mul: f32,
            div: f32,
            over: Option<f32>,
        }

        let mut aggs: BTreeMap<&str, Agg> = BTreeMap::new();
        for (attr, op, mag) in active_mods {
            let agg = aggs.entry(attr.as_str()).or_insert_with(|| Agg {
                add: 0.0,
                mul: 1.0,
                div: 1.0,
                over: None,
            });
            match op {
                ModifierOp::Add => agg.add += *mag,
                ModifierOp::Multiply => agg.mul *= *mag,
                ModifierOp::Divide => {
                    if mag.abs() > 1e-6 {
                        agg.div *= *mag;
                    }
                }
                ModifierOp::Override => agg.over = Some(*mag),
            }
        }

        for (name, val) in &mut self.attributes {
            if let Some(agg) = aggs.get(name.as_str()) {
                val.current = if let Some(ov) = agg.over {
                    ov
                } else {
                    ((val.base + agg.add) * agg.mul) / agg.div
                };
            } else {
                val.current = val.base;
            }
        }

        self.apply_all_clamps(false);
    }

    fn apply_all_clamps(&mut self, clamp_base: bool) {
        // Pass 1: independent attributes (no max_attribute dependency)
        let indep: Vec<String> = self
            .clamps
            .iter()
            .filter(|(_, c)| c.max_attribute.is_none())
            .map(|(k, _)| k.clone())
            .collect();
        for name in indep {
            if let Some(v) = self.attributes.get(&name).copied() {
                let c_cur = self.clamp_value(&name, v.current, false);
                let c_base = if clamp_base {
                    self.clamp_value(&name, v.base, true)
                } else {
                    v.base
                };
                if let Some(entry) = self.attributes.get_mut(&name) {
                    entry.current = c_cur;
                    entry.base = c_base;
                }
            }
        }

        // Pass 2: dependent attributes (e.g. Health clamped to current MaxHealth)
        let dep: Vec<String> = self
            .clamps
            .iter()
            .filter(|(_, c)| c.max_attribute.is_some())
            .map(|(k, _)| k.clone())
            .collect();
        for name in dep {
            if let Some(v) = self.attributes.get(&name).copied() {
                let c_cur = self.clamp_value(&name, v.current, false);
                let c_base = if clamp_base {
                    self.clamp_value(&name, v.base, true)
                } else {
                    v.base
                };
                if let Some(entry) = self.attributes.get_mut(&name) {
                    entry.current = c_cur;
                    entry.base = c_base;
                }
            }
        }
    }

    fn clamp_value(&self, name: &str, mut value: f32, use_base_for_max: bool) -> f32 {
        let Some(c) = self.clamps.get(name) else {
            return value;
        };
        if let Some(min_v) = c.min {
            value = value.max(min_v);
        }
        if let Some(max_v) = c.max {
            value = value.min(max_v);
        }
        if let Some(ref max_attr) = c.max_attribute {
            if let Some(av) = self.attributes.get(max_attr) {
                let cap = if use_base_for_max { av.base } else { av.current };
                value = value.min(cap);
            }
        }
        value
    }
}
