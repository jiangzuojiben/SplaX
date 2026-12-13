use crate::ability::{AbilityDef, AbilitySpec, ActivationCheckResult, ActiveAbilityInstance};
use crate::attribute::{AttributeSet, ModifierOp};
use crate::cue::{GameplayCueEvent, GameplayCueOp};
use crate::effect::{
    ActiveGameplayEffect, DurationPolicy, EffectApplyResult, GameplayEffectDef, StackingPolicy,
    resolve_modifier_magnitude,
};
use crate::tag::{GameplayTag, GameplayTagContainer};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const MIN_VALID_PERIOD: f32 = 1e-3;
const MAX_PERIODIC_TICKS_PER_CALL: usize = 256;

/// Structured snapshot for CLI (`splax gas inspect`) and Studio Play-mode GAS Live Debugger.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct GasInspectSnapshot {
    pub attributes: BTreeMap<String, (f32, f32)>,
    pub active_tags: Vec<(String, u32)>,
    pub active_effects: Vec<ActiveEffectSummary>,
    pub granted_abilities: Vec<GrantedAbilitySummary>,
    pub active_abilities: Vec<ActiveAbilitySummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ActiveEffectSummary {
    pub handle: u64,
    pub id: String,
    pub source_entity: u64,
    pub stacks: u32,
    pub remaining_duration: f32,
    pub total_duration: f32,
    pub infinite: bool,
    pub inhibited: bool,
    pub granted_tags: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct GrantedAbilitySummary {
    pub id: String,
    pub script_module: Option<String>,
    pub input_key: Option<String>,
    pub level: u32,
    pub enabled: bool,
    pub can_activate: bool,
    pub failure_reason: Option<String>,
    pub cooldown_remaining: f32,
    pub cooldown_total: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ActiveAbilitySummary {
    pub handle: u64,
    pub ability_id: String,
    pub elapsed: f32,
    pub target_entity: Option<u64>,
}

/// First-class ECS component implementing Unreal Engine's `UAbilitySystemComponent` (ASC).
/// - Authoring fields (`attributes`, `initial_tags`, `granted_abilities`) serialize cleanly to `.ron` / `.json`.
/// - Live Play-mode state (`tags`, `active_effects`, `active_abilities`) is transient (`#[serde(skip)]`)
///   and resets deterministically on `Edit <-> Play <-> Stop` transitions.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct AbilitySystemComp {
    #[serde(default)]
    pub attributes: AttributeSet,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub granted_abilities: Vec<AbilitySpec>,

    #[serde(skip)]
    #[schemars(skip)]
    pub tags: GameplayTagContainer,
    #[serde(skip)]
    #[schemars(skip)]
    pub active_effects: Vec<ActiveGameplayEffect>,
    #[serde(skip)]
    #[schemars(skip)]
    pub active_abilities: Vec<ActiveAbilityInstance>,
    #[serde(skip)]
    #[schemars(skip)]
    next_handle: u64,
    #[serde(skip)]
    #[schemars(skip)]
    runtime_initialized: bool,
    #[serde(skip)]
    #[schemars(skip)]
    tags_dirty: bool,
    #[serde(skip)]
    #[schemars(skip)]
    cached_active_tags: Vec<String>,
}

impl AbilitySystemComp {
    pub fn new(attributes: AttributeSet) -> Self {
        Self {
            attributes,
            ..Default::default()
        }
    }

    pub fn combat_starter(max_health: f32, max_mana: f32, attack_power: f32) -> Self {
        Self::new(AttributeSet::combat_defaults(
            max_health,
            max_mana,
            attack_power,
        ))
    }

    /// Initialize runtime tag container & attribute current values from Edit-time configuration.
    pub fn ensure_runtime_init(&mut self) {
        if self.runtime_initialized {
            return;
        }
        self.tags.clear();
        for t in &self.initial_tags {
            self.tags.add_loose_tag(t);
        }
        self.active_effects.clear();
        self.active_abilities.clear();
        self.attributes.sync_current_to_base();
        if self.next_handle == 0 {
            self.next_handle = 1;
        }
        self.runtime_initialized = true;
        self.tags_dirty = false;
        self.sync_cached_active_tags();
    }

    /// Wipe all transient Play-mode runtime state and restore current attributes to base values.
    pub fn reset_runtime(&mut self) {
        self.tags.clear();
        self.cached_active_tags.clear();
        self.active_effects.clear();
        self.active_abilities.clear();
        self.attributes.sync_current_to_base();
        self.next_handle = 1;
        self.runtime_initialized = false;
        self.tags_dirty = false;
    }

    /// Mark tags/modifiers dirty so the next `tick()` forces an inhibition + attribute recompute.
    pub fn mark_dirty(&mut self) {
        self.tags_dirty = true;
    }

    /// Zero-allocation iteration over all currently active gameplay tag names.
    pub fn for_each_active_tag(&self, mut f: impl FnMut(&str)) {
        if self.runtime_initialized {
            for tag in &self.cached_active_tags {
                f(tag.as_str());
            }
        } else {
            for tag in &self.initial_tags {
                if !tag.is_empty() {
                    f(tag.as_str());
                }
            }
        }
    }

    fn sync_cached_active_tags(&mut self) {
        self.cached_active_tags.clear();
        for (name, count) in self.tags.all_active_tags() {
            if count > 0 {
                self.cached_active_tags.push(name);
            }
        }
    }

    pub fn grant_ability(&mut self, def: AbilityDef) {
        if let Some(existing) = self
            .granted_abilities
            .iter_mut()
            .find(|s| s.def.id == def.id)
        {
            existing.def = def;
            existing.enabled = true;
        } else {
            self.granted_abilities.push(AbilitySpec::new(def));
        }
    }

    pub fn find_ability(&self, ability_id: &str) -> Option<&AbilitySpec> {
        self.granted_abilities
            .iter()
            .find(|s| s.def.id == ability_id)
    }

    pub fn add_loose_tag(&mut self, tag: &GameplayTag) {
        self.ensure_runtime_init();
        self.tags.add_loose_tag(tag);
        self.tags_dirty = true;
        self.refresh_inhibited_and_attributes();
    }

    pub fn remove_loose_tag(&mut self, tag: &GameplayTag) {
        self.ensure_runtime_init();
        self.tags.remove_loose_tag(tag);
        self.tags_dirty = true;
        self.refresh_inhibited_and_attributes();
    }

    pub fn has_tag(&self, tag: &GameplayTag) -> bool {
        if self.runtime_initialized {
            self.tags.has_tag(tag)
        } else {
            self.initial_tags.iter().any(|t| t.matches(tag))
        }
    }

    /// Apply a `GameplayEffectDef` onto this ASC, handling tag gating, stacking, periodic execution,
    /// effect removal (`remove_effects_with_tags`), attribute aggregation, and cue emission.
    pub fn apply_effect(
        &mut self,
        def: GameplayEffectDef,
        source_entity: u64,
        target_entity: u64,
        source_attrs: Option<&AttributeSet>,
        set_by_caller: BTreeMap<String, f32>,
        custom_overrides: &[Option<f32>],
    ) -> EffectApplyResult {
        self.ensure_runtime_init();

        // 1. Application tag gating
        if !def.application_required_tags.is_empty()
            && !self.tags.has_all(&def.application_required_tags)
        {
            return EffectApplyResult {
                applied: false,
                reason: Some("Missing application_required_tags".to_string()),
                ..Default::default()
            };
        }
        if !def.application_blocked_tags.is_empty()
            && self.tags.has_any(&def.application_blocked_tags)
        {
            return EffectApplyResult {
                applied: false,
                reason: Some("Blocked by application_blocked_tags".to_string()),
                ..Default::default()
            };
        }

        // 2. Resolve snapshot magnitudes at application time
        let resolved: Vec<f32> = def
            .modifiers
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let ov = custom_overrides.get(i).copied().flatten();
                resolve_modifier_magnitude(
                    &m.magnitude,
                    source_attrs,
                    &self.attributes,
                    &set_by_caller,
                    ov,
                )
            })
            .collect();

        // 3. Remove any existing effects matching `remove_effects_with_tags`
        let mut cues = Vec::new();
        if !def.remove_effects_with_tags.is_empty() {
            cues.extend(self.remove_effects_with_tags_inner(
                &def.remove_effects_with_tags,
                target_entity,
            ));
        }

        let primary_mag = resolved.first().copied().unwrap_or(0.0);

        match def.duration_policy {
            DurationPolicy::Instant => {
                for (m, &mag) in def.modifiers.iter().zip(resolved.iter()) {
                    self.attributes.apply_instant_modifier(&m.attribute, m.op, mag);
                }
                self.tags_dirty = true;
                self.refresh_inhibited_and_attributes();
                for cue_tag in &def.gameplay_cues {
                    cues.push(GameplayCueEvent {
                        cue_tag: cue_tag.clone(),
                        op: GameplayCueOp::Executed,
                        source_entity,
                        target_entity,
                        magnitude: primary_mag,
                        position: None,
                        payload: serde_json::json!({ "effect_id": def.id }),
                    });
                }
                EffectApplyResult {
                    applied: true,
                    handle: None,
                    stacks: 1,
                    reason: None,
                    cues,
                }
            }
            DurationPolicy::Duration(_) | DurationPolicy::Infinite => {
                let (is_duration, dur) = match def.duration_policy {
                    DurationPolicy::Duration(d) => (true, d.max(0.001)),
                    _ => (false, 0.0),
                };

                // Check stacking match
                let existing_idx = match def.stacking {
                    StackingPolicy::None => None,
                    StackingPolicy::AggregateBySource => self
                        .active_effects
                        .iter()
                        .position(|ae| ae.def.id == def.id && ae.source_entity == source_entity),
                    StackingPolicy::AggregateByTarget => {
                        self.active_effects.iter().position(|ae| ae.def.id == def.id)
                    }
                };

                if let Some(idx) = existing_idx {
                    let max_s = def.max_stacks.max(1);
                    let ae = &mut self.active_effects[idx];
                    if ae.stacks < max_s {
                        ae.stacks += 1;
                    }
                    if def.refresh_duration_on_stack && is_duration {
                        ae.remaining_duration = dur;
                        ae.total_duration = dur;
                    }
                    if def.reset_period_on_stack {
                        ae.period_timer = def
                            .period
                            .filter(|&p| p.is_finite() && p >= MIN_VALID_PERIOD)
                            .unwrap_or(0.0);
                    }
                    ae.resolved_magnitudes = resolved;
                    let handle = ae.handle;
                    let stacks = ae.stacks;
                    for cue_tag in &def.gameplay_cues {
                        cues.push(GameplayCueEvent {
                            cue_tag: cue_tag.clone(),
                            op: GameplayCueOp::WhileActive,
                            source_entity,
                            target_entity,
                            magnitude: primary_mag,
                            position: None,
                            payload: serde_json::json!({ "effect_id": def.id, "stacks": stacks }),
                        });
                    }
                    self.tags_dirty = true;
                    self.refresh_inhibited_and_attributes();
                    return EffectApplyResult {
                        applied: true,
                        handle: Some(handle),
                        stacks,
                        reason: None,
                        cues,
                    };
                }

                let handle = self.alloc_handle();
                let inhibited = !def.ongoing_required_tags.is_empty()
                    && !self.tags.has_all(&def.ongoing_required_tags);

                if !inhibited {
                    self.tags.add_effect_tags(&def.granted_tags);
                }

                let period = def
                    .period
                    .filter(|&p| p.is_finite() && p >= MIN_VALID_PERIOD);
                let execute_now = period.is_some() && def.execute_periodic_on_apply && !inhibited;
                if execute_now {
                    for (m, &mag) in def.modifiers.iter().zip(resolved.iter()) {
                        self.attributes.apply_instant_modifier(&m.attribute, m.op, mag);
                    }
                }

                for cue_tag in &def.gameplay_cues {
                    cues.push(GameplayCueEvent {
                        cue_tag: cue_tag.clone(),
                        op: if execute_now {
                            GameplayCueOp::Executed
                        } else {
                            GameplayCueOp::OnActive
                        },
                        source_entity,
                        target_entity,
                        magnitude: primary_mag,
                        position: None,
                        payload: serde_json::json!({ "effect_id": def.id, "handle": handle }),
                    });
                }

                self.active_effects.push(ActiveGameplayEffect {
                    handle,
                    def,
                    source_entity,
                    stacks: 1,
                    total_duration: dur,
                    remaining_duration: dur,
                    period_timer: period.unwrap_or(0.0),
                    set_by_caller,
                    resolved_magnitudes: resolved,
                    inhibited,
                });

                self.tags_dirty = true;
                self.refresh_inhibited_and_attributes();

                EffectApplyResult {
                    applied: true,
                    handle: Some(handle),
                    stacks: 1,
                    reason: None,
                    cues,
                }
            }
        }
    }

    pub fn remove_effect_by_handle(
        &mut self,
        handle: u64,
        target_entity: u64,
    ) -> Vec<GameplayCueEvent> {
        let Some(idx) = self.active_effects.iter().position(|ae| ae.handle == handle) else {
            return Vec::new();
        };
        let ae = self.active_effects.remove(idx);
        let cues = self.cleanup_removed_effect(&ae, target_entity);
        self.tags_dirty = true;
        self.refresh_inhibited_and_attributes();
        cues
    }

    pub fn remove_effects_with_tags(
        &mut self,
        tags: &[GameplayTag],
        target_entity: u64,
    ) -> Vec<GameplayCueEvent> {
        let prev_len = self.active_effects.len();
        let cues = self.remove_effects_with_tags_inner(tags, target_entity);
        if self.active_effects.len() != prev_len || self.tags_dirty {
            self.tags_dirty = true;
            self.refresh_inhibited_and_attributes();
        }
        cues
    }

    fn remove_effects_with_tags_inner(
        &mut self,
        tags: &[GameplayTag],
        target_entity: u64,
    ) -> Vec<GameplayCueEvent> {
        let mut removed = Vec::new();
        let mut i = 0;
        while i < self.active_effects.len() {
            if self.active_effects[i].matches_any_tag(tags) {
                removed.push(self.active_effects.remove(i));
            } else {
                i += 1;
            }
        }
        let mut cues = Vec::new();
        for ae in &removed {
            cues.extend(self.cleanup_removed_effect(ae, target_entity));
        }
        cues
    }

    fn cleanup_removed_effect(
        &mut self,
        ae: &ActiveGameplayEffect,
        target_entity: u64,
    ) -> Vec<GameplayCueEvent> {
        if !ae.inhibited {
            self.tags.remove_effect_tags(&ae.def.granted_tags);
        }
        ae.def
            .gameplay_cues
            .iter()
            .map(|cue_tag| GameplayCueEvent {
                cue_tag: cue_tag.clone(),
                op: GameplayCueOp::Removed,
                source_entity: ae.source_entity,
                target_entity,
                magnitude: 0.0,
                position: None,
                payload: serde_json::json!({ "effect_id": ae.def.id, "handle": ae.handle }),
            })
            .collect()
    }

    /// Query `(remaining_sec, total_sec)` cooldown for a granted ability based on its `cooldown_effect.granted_tags`.
    pub fn cooldown_remaining(&self, ability_id: &str) -> (f32, f32) {
        let Some(spec) = self.find_ability(ability_id) else {
            return (0.0, 0.0);
        };
        let Some(ref cd) = spec.def.cooldown_effect else {
            return (0.0, 0.0);
        };
        let mut max_rem = 0.0f32;
        let mut max_tot = 0.0f32;
        for ae in &self.active_effects {
            if ae.inhibited {
                continue;
            }
            let matches_cd = (!cd.granted_tags.is_empty() && ae.matches_any_tag(&cd.granted_tags))
                || ae.def.id == cd.id;
            if matches_cd && ae.remaining_duration > max_rem {
                max_rem = ae.remaining_duration;
                max_tot = ae.total_duration;
            }
        }
        (max_rem, max_tot)
    }

    /// Check whether `cost_effect` can be afforded by current attributes (e.g. `Mana + (-25) >= 0`).
    pub fn can_afford_cost(&self, cost: &GameplayEffectDef) -> Result<(), String> {
        for m in &cost.modifiers {
            let delta = resolve_modifier_magnitude(
                &m.magnitude,
                Some(&self.attributes),
                &self.attributes,
                &BTreeMap::new(),
                None,
            );
            let cur = if self.runtime_initialized {
                self.attributes.get_current(&m.attribute).unwrap_or(0.0)
            } else {
                self.attributes.get_base(&m.attribute).unwrap_or(0.0)
            };
            if matches!(m.op, ModifierOp::Add) && delta < 0.0 && (cur + delta) < -1e-4 {
                return Err(format!(
                    "Insufficient {} ({:.1} < {:.1})",
                    m.attribute,
                    cur,
                    -delta
                ));
            }
        }
        Ok(())
    }

    /// Validate whether a granted ability can activate right now (enabled, cooldown, tags, active blockers, cost).
    pub fn can_activate_ability(&self, ability_id: &str) -> ActivationCheckResult {
        let Some(spec) = self.find_ability(ability_id) else {
            return ActivationCheckResult {
                can_activate: false,
                failure_reason: Some(format!("Ability '{ability_id}' not granted")),
                cooldown_remaining: 0.0,
            };
        };
        if !spec.enabled {
            return ActivationCheckResult {
                can_activate: false,
                failure_reason: Some("Ability disabled".to_string()),
                cooldown_remaining: 0.0,
            };
        }
        let (cd_rem, _) = self.cooldown_remaining(ability_id);
        if cd_rem > 1e-4 {
            return ActivationCheckResult {
                can_activate: false,
                failure_reason: Some(format!("On cooldown ({cd_rem:.2}s remaining)")),
                cooldown_remaining: cd_rem,
            };
        }
        if !spec.def.activation_required_tags.is_empty()
            && !spec
                .def
                .activation_required_tags
                .iter()
                .all(|t| self.has_tag(t))
        {
            return ActivationCheckResult {
                can_activate: false,
                failure_reason: Some("Missing activation_required_tags".to_string()),
                cooldown_remaining: 0.0,
            };
        }
        if !spec.def.activation_blocked_tags.is_empty()
            && spec
                .def
                .activation_blocked_tags
                .iter()
                .any(|t| self.has_tag(t))
        {
            return ActivationCheckResult {
                can_activate: false,
                failure_reason: Some("Blocked by activation_blocked_tags".to_string()),
                cooldown_remaining: 0.0,
            };
        }
        // Check if any currently active ability blocks this ability's tags
        for act in &self.active_abilities {
            if act.blocked_tags.iter().any(|b| {
                spec.def.ability_tags.iter().any(|at| at.matches(b))
            }) {
                return ActivationCheckResult {
                    can_activate: false,
                    failure_reason: Some(format!("Blocked by active ability '{}'", act.ability_id)),
                    cooldown_remaining: 0.0,
                };
            }
        }
        if let Some(ref cost) = spec.def.cost_effect {
            if let Err(reason) = self.can_afford_cost(cost) {
                return ActivationCheckResult {
                    can_activate: false,
                    failure_reason: Some(reason),
                    cooldown_remaining: 0.0,
                };
            }
        }
        ActivationCheckResult {
            can_activate: true,
            failure_reason: None,
            cooldown_remaining: 0.0,
        }
    }

    /// Begin ability execution: validates gating, cancels abilities matching `cancel_abilities_with_tags`,
    /// grants `activation_owned_tags`, and returns `(new_handle, cancelled_ability_handles)`.
    pub fn begin_ability_activation(
        &mut self,
        ability_id: &str,
        target_entity: Option<u64>,
    ) -> Result<(u64, Vec<u64>), String> {
        self.ensure_runtime_init();
        let check = self.can_activate_ability(ability_id);
        if !check.can_activate {
            return Err(check
                .failure_reason
                .unwrap_or_else(|| "Cannot activate ability".to_string()));
        }
        let def = self
            .find_ability(ability_id)
            .ok_or_else(|| format!("Ability '{ability_id}' not found"))?
            .def
            .clone();

        let cancelled = if !def.cancel_abilities_with_tags.is_empty() {
            self.cancel_abilities_with_tags(&def.cancel_abilities_with_tags)
        } else {
            Vec::new()
        };

        let handle = self.alloc_handle();
        self.tags.add_ability_tags(&def.activation_owned_tags);
        self.active_abilities.push(ActiveAbilityInstance {
            handle,
            ability_id: def.id,
            ability_tags: def.ability_tags,
            owned_tags: def.activation_owned_tags,
            blocked_tags: def.block_abilities_with_tags,
            target_entity,
            elapsed: 0.0,
        });
        self.tags_dirty = true;
        self.refresh_inhibited_and_attributes();
        Ok((handle, cancelled))
    }

    /// Commit ability cost and cooldown effects (Unreal `UGameplayAbility::CommitAbility`).
    pub fn commit_ability(
        &mut self,
        ability_id: &str,
        owner_entity: u64,
    ) -> Result<Vec<GameplayCueEvent>, String> {
        self.ensure_runtime_init();
        let spec = self
            .find_ability(ability_id)
            .ok_or_else(|| format!("Ability '{ability_id}' not granted"))?
            .clone();
        let (cd_rem, _) = self.cooldown_remaining(ability_id);
        if cd_rem > 1e-4 {
            return Err(format!(
                "Ability '{ability_id}' is on cooldown ({cd_rem:.2}s remaining)"
            ));
        }
        if let Some(ref cost) = spec.def.cost_effect {
            self.can_afford_cost(cost)?;
        }
        let mut cues = Vec::new();
        if let Some(cost) = spec.def.cost_effect {
            let res = self.apply_effect(
                cost,
                owner_entity,
                owner_entity,
                None,
                BTreeMap::new(),
                &[],
            );
            cues.extend(res.cues);
        }
        if let Some(cd) = spec.def.cooldown_effect {
            let res = self.apply_effect(
                cd,
                owner_entity,
                owner_entity,
                None,
                BTreeMap::new(),
                &[],
            );
            cues.extend(res.cues);
        }
        Ok(cues)
    }

    /// End an active ability instance and release its `activation_owned_tags`.
    pub fn end_ability(&mut self, handle: u64) -> Option<ActiveAbilityInstance> {
        let idx = self
            .active_abilities
            .iter()
            .position(|a| a.handle == handle)?;
        let inst = self.active_abilities.remove(idx);
        self.tags.remove_ability_tags(&inst.owned_tags);
        self.tags_dirty = true;
        self.refresh_inhibited_and_attributes();
        Some(inst)
    }

    /// Cancel all active abilities whose `ability_tags` match any tag in `cancel_tags`.
    pub fn cancel_abilities_with_tags(&mut self, cancel_tags: &[GameplayTag]) -> Vec<u64> {
        let handles: Vec<u64> = self
            .active_abilities
            .iter()
            .filter(|a| {
                a.ability_tags
                    .iter()
                    .any(|at| cancel_tags.iter().any(|ct| at.matches(ct)))
            })
            .map(|a| a.handle)
            .collect();
        for &h in &handles {
            self.end_ability(h);
        }
        handles
    }

    /// Cancel active abilities whose external `activation_blocked_tags` are now present on this ASC
    /// (e.g. getting stunned mid-channeling interrupts abilities blocked by `State.Debuff.Stun`).
    /// Excludes tags granted by the ability's own `activation_owned_tags` or `cooldown_effect.granted_tags`
    /// so calling `commit_ability()` mid-channel never self-cancels the executing ability!
    pub fn cancel_newly_blocked_abilities(&mut self) -> Vec<u64> {
        let handles: Vec<u64> = self
            .active_abilities
            .iter()
            .filter(|inst| {
                self.find_ability(&inst.ability_id)
                    .map(|spec| {
                        let own_cd_tags: &[GameplayTag] = spec
                            .def
                            .cooldown_effect
                            .as_ref()
                            .map(|cd| cd.granted_tags.as_slice())
                            .unwrap_or(&[]);
                        spec.def.activation_blocked_tags.iter().any(|bt| {
                            let is_own_tag = spec
                                .def
                                .activation_owned_tags
                                .iter()
                                .chain(own_cd_tags.iter())
                                .any(|ot| ot.matches(bt) || bt.matches(ot));
                            !is_own_tag && self.tags.has_tag(bt)
                        })
                    })
                    .unwrap_or(false)
            })
            .map(|a| a.handle)
            .collect();
        for &h in &handles {
            self.end_ability(h);
        }
        handles
    }

    /// Advance active GameplayEffects (duration countdown, periodic DoT/HoT ticks, expiration cleanup)
    /// and active ability timers by `dt` seconds. Returns emitted `GameplayCueEvent`s.
    pub fn tick(&mut self, dt: f32, owner_entity: u64) -> Vec<GameplayCueEvent> {
        if !dt.is_finite() || dt <= 0.0 {
            return Vec::new();
        }
        self.ensure_runtime_init();

        for ab in &mut self.active_abilities {
            ab.elapsed += dt;
        }

        if self.active_effects.is_empty() {
            if self.tags_dirty {
                self.refresh_inhibited_and_attributes();
            }
            return Vec::new();
        }

        let mut cues = Vec::new();
        let mut expired_indices = Vec::new();
        let mut periodic_execs: Vec<(Vec<(String, ModifierOp, f32)>, Vec<GameplayTag>, u64, String)> =
            Vec::new();

        for (idx, ae) in self.active_effects.iter_mut().enumerate() {
            let is_duration = matches!(ae.def.duration_policy, DurationPolicy::Duration(_));
            let effective_dt = if is_duration {
                let prev_rem = ae.remaining_duration.max(0.0);
                ae.remaining_duration -= dt;
                dt.min(prev_rem)
            } else {
                dt
            };

            if !ae.inhibited {
                if let Some(period) = ae
                    .def
                    .period
                    .filter(|&p| p.is_finite() && p >= MIN_VALID_PERIOD)
                {
                    ae.period_timer -= effective_dt;
                    let mut fired = 0usize;
                    while ae.period_timer <= 1e-5 && fired < MAX_PERIODIC_TICKS_PER_CALL {
                        ae.period_timer += period;
                        fired += 1;
                        let stacks_i = ae.stacks.max(1) as i32;
                        let stacks_f = stacks_i as f32;
                        let mods: Vec<(String, ModifierOp, f32)> = ae
                            .def
                            .modifiers
                            .iter()
                            .zip(ae.resolved_magnitudes.iter())
                            .map(|(m, &mag)| {
                                let scaled = match m.op {
                                    ModifierOp::Add => mag * stacks_f,
                                    ModifierOp::Multiply => mag.powi(stacks_i),
                                    ModifierOp::Divide => mag.powi(stacks_i),
                                    ModifierOp::Override => mag,
                                };
                                (m.attribute.clone(), m.op, scaled)
                            })
                            .collect();
                        periodic_execs.push((
                            mods,
                            ae.def.gameplay_cues.clone(),
                            ae.source_entity,
                            ae.def.id.clone(),
                        ));
                    }
                    if fired >= MAX_PERIODIC_TICKS_PER_CALL && ae.period_timer <= 1e-5 {
                        ae.period_timer = period;
                    }
                }
            }

            if is_duration && ae.remaining_duration <= 1e-5 {
                expired_indices.push(idx);
            }
        }

        let had_periodic = !periodic_execs.is_empty();
        let had_expired = !expired_indices.is_empty();

        for (mods, cue_tags, source_entity, effect_id) in periodic_execs {
            let primary_mag = mods.first().map(|x| x.2).unwrap_or(0.0);
            for (attr, op, mag) in mods {
                self.attributes.apply_instant_modifier(&attr, op, mag);
            }
            for cue_tag in cue_tags {
                cues.push(GameplayCueEvent {
                    cue_tag,
                    op: GameplayCueOp::Executed,
                    source_entity,
                    target_entity: owner_entity,
                    magnitude: primary_mag,
                    position: None,
                    payload: serde_json::json!({ "effect_id": effect_id, "periodic": true }),
                });
            }
        }

        // Remove expired effects in reverse order
        for idx in expired_indices.into_iter().rev() {
            let ae = self.active_effects.remove(idx);
            cues.extend(self.cleanup_removed_effect(&ae, owner_entity));
        }

        if had_periodic || had_expired || self.tags_dirty {
            self.refresh_inhibited_and_attributes();
        }
        cues
    }

    fn refresh_inhibited_and_attributes(&mut self) {
        // Multi-pass fixed-point convergence so chained `ongoing_required_tags`
        // (e.g. GE.B requiring State.A granted by GE.A) settle cleanly regardless of effect order!
        let max_passes = self.active_effects.len() + 1;
        for _ in 0..max_passes {
            let mut changed = false;
            for i in 0..self.active_effects.len() {
                if self.active_effects[i].def.ongoing_required_tags.is_empty() {
                    continue;
                }
                let should_inhibit = !self
                    .tags
                    .has_all(&self.active_effects[i].def.ongoing_required_tags);
                if should_inhibit != self.active_effects[i].inhibited {
                    let tags = self.active_effects[i].def.granted_tags.clone();
                    if should_inhibit {
                        self.tags.remove_effect_tags(&tags);
                    } else {
                        self.tags.add_effect_tags(&tags);
                    }
                    self.active_effects[i].inhibited = should_inhibit;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        self.recalculate_attributes();
        self.sync_cached_active_tags();
        self.tags_dirty = false;
    }

    fn recalculate_attributes(&mut self) {
        let mut active_mods: Vec<(String, ModifierOp, f32)> = Vec::new();
        for ae in &self.active_effects {
            // Periodic effects mutate `base` on tick, not continuous `current`
            if ae.inhibited
                || ae
                    .def
                    .period
                    .filter(|&p| p.is_finite() && p >= MIN_VALID_PERIOD)
                    .is_some()
            {
                continue;
            }
            let stacks_i = ae.stacks.max(1) as i32;
            let stacks_f = stacks_i as f32;
            for (m, &mag) in ae.def.modifiers.iter().zip(ae.resolved_magnitudes.iter()) {
                let scaled = match m.op {
                    ModifierOp::Add => mag * stacks_f,
                    ModifierOp::Multiply => mag.powi(stacks_i),
                    ModifierOp::Divide => mag.powi(stacks_i),
                    ModifierOp::Override => mag,
                };
                active_mods.push((m.attribute.clone(), m.op, scaled));
            }
        }
        self.attributes.recalculate_current(&active_mods);
    }

    fn alloc_handle(&mut self) -> u64 {
        if self.next_handle == 0 {
            self.next_handle = 1;
        }
        let h = self.next_handle;
        self.next_handle = self.next_handle.saturating_add(1);
        h
    }

    pub fn inspect_snapshot(&self) -> GasInspectSnapshot {
        let attributes = self
            .attributes
            .attributes
            .iter()
            .map(|(k, v)| {
                let cur = if self.runtime_initialized {
                    v.current
                } else {
                    v.base
                };
                (k.clone(), (v.base, cur))
            })
            .collect();
        let active_tags = if self.runtime_initialized {
            self.tags.all_active_tags()
        } else {
            self.initial_tags
                .iter()
                .map(|t| (t.0.clone(), 1))
                .collect()
        };
        let active_effects = self
            .active_effects
            .iter()
            .map(|ae| ActiveEffectSummary {
                handle: ae.handle,
                id: ae.def.id.clone(),
                source_entity: ae.source_entity,
                stacks: ae.stacks,
                remaining_duration: ae.remaining_duration.max(0.0),
                total_duration: ae.total_duration,
                infinite: matches!(ae.def.duration_policy, DurationPolicy::Infinite),
                inhibited: ae.inhibited,
                granted_tags: ae.def.granted_tags.iter().map(|t| t.0.clone()).collect(),
            })
            .collect();
        let granted_abilities = self
            .granted_abilities
            .iter()
            .map(|spec| {
                let check = self.can_activate_ability(&spec.def.id);
                let (cd_rem, cd_tot) = self.cooldown_remaining(&spec.def.id);
                GrantedAbilitySummary {
                    id: spec.def.id.clone(),
                    script_module: spec.def.script_module.clone(),
                    input_key: spec.def.input_key.clone(),
                    level: spec.level,
                    enabled: spec.enabled,
                    can_activate: check.can_activate,
                    failure_reason: check.failure_reason,
                    cooldown_remaining: cd_rem,
                    cooldown_total: cd_tot,
                }
            })
            .collect();
        let active_abilities = self
            .active_abilities
            .iter()
            .map(|a| ActiveAbilitySummary {
                handle: a.handle,
                ability_id: a.ability_id.clone(),
                elapsed: a.elapsed,
                target_entity: a.target_entity,
            })
            .collect();

        GasInspectSnapshot {
            attributes,
            active_tags,
            active_effects,
            granted_abilities,
            active_abilities,
        }
    }
}
