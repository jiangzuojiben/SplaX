pub mod ability;
pub mod attribute;
pub mod cue;
pub mod effect;
pub mod system;
pub mod tag;

pub use ability::{AbilityDef, AbilitySpec, ActivationCheckResult, ActiveAbilityInstance};
pub use attribute::{AttributeClamp, AttributeSet, AttributeValue, ModifierOp};
pub use cue::{GameplayCueEvent, GameplayCueOp, GameplayEvent};
pub use effect::{
    ActiveGameplayEffect, DurationPolicy, EffectApplyResult, GameplayEffectDef,
    GameplayEffectModifier, ModifierMagnitude, StackingPolicy,
};
pub use system::{
    AbilitySystemComp, ActiveAbilitySummary, ActiveEffectSummary, GasInspectSnapshot,
    GrantedAbilitySummary,
};
pub use tag::{GameplayTag, GameplayTagContainer, TagQuery};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn gameplay_tag_hierarchy_and_refcounting() {
        let burn = GameplayTag::new("State.Debuff.Burn");
        let debuff = GameplayTag::new("State.Debuff");
        let debuff2 = GameplayTag::new("State.Debuff2");
        let state = GameplayTag::new("State");

        assert!(burn.matches(&burn));
        assert!(burn.matches(&debuff));
        assert!(burn.matches(&state));
        assert!(!burn.matches(&debuff2));
        assert!(!debuff.matches(&burn));

        let mut c = GameplayTagContainer::new();
        c.add_loose_tag(&burn);
        c.add_effect_tags(&[burn.clone()]);
        assert_eq!(c.total_count_exact(&burn), 2);
        assert!(c.has_tag(&debuff));

        // Removing one source keeps the tag active because refcount is still 1
        c.remove_loose_tag(&burn);
        assert_eq!(c.total_count_exact(&burn), 1);
        assert!(c.has_tag(&debuff));

        c.remove_effect_tags(&[burn.clone()]);
        assert_eq!(c.total_count_exact(&burn), 0);
        assert!(!c.has_tag(&debuff));
    }

    #[test]
    fn attribute_aggregator_order_and_clamping() {
        let mut set = AttributeSet::combat_defaults(100.0, 50.0, 20.0);
        // Base AttackPower = 20. Add +10 -> 30, Multiply *1.5 -> 45, Divide /3 -> 15
        set.recalculate_current(&[
            ("AttackPower".into(), ModifierOp::Add, 10.0),
            ("AttackPower".into(), ModifierOp::Multiply, 1.5),
            ("AttackPower".into(), ModifierOp::Divide, 3.0),
            // Buff MaxHealth +50 -> 150, Health +80 -> 180 clamped to new MaxHealth=150!
            ("MaxHealth".into(), ModifierOp::Add, 50.0),
            ("Health".into(), ModifierOp::Add, 80.0),
        ]);
        assert!((set.get_current("AttackPower").unwrap() - 15.0).abs() < 1e-4);
        assert!((set.get_current("MaxHealth").unwrap() - 150.0).abs() < 1e-4);
        assert!((set.get_current("Health").unwrap() - 150.0).abs() < 1e-4);

        // Removing all buffs returns Current cleanly to Base without float drift
        set.recalculate_current(&[]);
        assert!((set.get_current("AttackPower").unwrap() - 20.0).abs() < 1e-4);
        assert!((set.get_current("Health").unwrap() - 100.0).abs() < 1e-4);
    }

    #[test]
    fn gameplay_effect_periodic_dot_stacking_and_expiration() {
        let mut asc = AbilitySystemComp::combat_starter(100.0, 100.0, 15.0);
        let burn_ge = GameplayEffectDef {
            id: "GE.Burn".into(),
            duration_policy: DurationPolicy::Duration(2.0),
            period: Some(0.5),
            execute_periodic_on_apply: false,
            stacking: StackingPolicy::AggregateByTarget,
            max_stacks: 3,
            refresh_duration_on_stack: true,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Health".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -5.0 },
            }],
            granted_tags: vec![GameplayTag::new("State.Debuff.Burn")],
            gameplay_cues: vec![GameplayTag::new("Cue.Burn.Tick")],
            ..Default::default()
        };

        let r1 = asc.apply_effect(burn_ge.clone(), 1, 2, None, BTreeMap::new(), &[]);
        assert!(r1.applied);
        assert_eq!(r1.stacks, 1);
        assert!(asc.has_tag(&GameplayTag::new("State.Debuff")));

        // Apply second stack -> 2 stacks, each 0.5s tick deals -10 HP
        let r2 = asc.apply_effect(burn_ge, 1, 2, None, BTreeMap::new(), &[]);
        assert_eq!(r2.stacks, 2);

        // Advance 1.05s -> 2 ticks = -20 HP
        let cues = asc.tick(1.05, 2);
        assert_eq!(cues.len(), 2);
        assert!((asc.attributes.get_base("Health").unwrap() - 80.0).abs() < 1e-3);

        // Advance remaining 1.0s -> expires, tag removed, 2 more ticks = -20 HP -> 60 HP
        let end_cues = asc.tick(1.0, 2);
        assert!(end_cues.iter().any(|c| c.op == GameplayCueOp::Removed));
        assert!(!asc.has_tag(&GameplayTag::new("State.Debuff.Burn")));
        assert!((asc.attributes.get_base("Health").unwrap() - 60.0).abs() < 1e-3);
    }

    #[test]
    fn ability_gating_cost_cooldown_and_stun_interruption() {
        let mut asc = AbilitySystemComp::combat_starter(100.0, 40.0, 20.0);
        asc.grant_ability(AbilityDef {
            id: "Ability.GravitySlam".into(),
            ability_tags: vec![GameplayTag::new("Ability.Combat.Slam")],
            activation_owned_tags: vec![GameplayTag::new("State.Action.Channeling")],
            activation_blocked_tags: vec![
                GameplayTag::new("State.Debuff.Stun"),
                GameplayTag::new("Cooldown.GravitySlam"),
            ],
            cost_effect: Some(GameplayEffectDef {
                id: "GE.SlamCost".into(),
                duration_policy: DurationPolicy::Instant,
                modifiers: vec![GameplayEffectModifier {
                    attribute: "Mana".into(),
                    op: ModifierOp::Add,
                    magnitude: ModifierMagnitude::ScalableFloat { value: -25.0 },
                }],
                ..Default::default()
            }),
            cooldown_effect: Some(GameplayEffectDef {
                id: "GE.SlamCooldown".into(),
                duration_policy: DurationPolicy::Duration(3.0),
                granted_tags: vec![GameplayTag::new("Cooldown.GravitySlam")],
                ..Default::default()
            }),
            ..Default::default()
        });

        assert!(asc.can_activate_ability("Ability.GravitySlam").can_activate);
        let (handle, _) = asc
            .begin_ability_activation("Ability.GravitySlam", None)
            .expect("activate");
        assert!(asc.has_tag(&GameplayTag::new("State.Action.Channeling")));

        // Apply Stun mid-channel -> interrupts active ability & strips activation_owned_tags!
        asc.add_loose_tag(&GameplayTag::new("State.Debuff.Stun"));
        let cancelled = asc.cancel_newly_blocked_abilities();
        assert_eq!(cancelled, vec![handle]);
        assert!(!asc.has_tag(&GameplayTag::new("State.Action.Channeling")));
        assert!(!asc.can_activate_ability("Ability.GravitySlam").can_activate);

        // Remove Stun, activate & commit -> Mana drops 40 -> 15, enters 3.0s Cooldown
        asc.remove_loose_tag(&GameplayTag::new("State.Debuff.Stun"));
        let (h2, _) = asc
            .begin_ability_activation("Ability.GravitySlam", None)
            .expect("activate after unstun");
        asc.commit_ability("Ability.GravitySlam", 1).expect("commit");
        asc.end_ability(h2);
        assert!((asc.attributes.get_base("Mana").unwrap() - 15.0).abs() < 1e-4);

        // Blocked by cooldown
        let check_cd = asc.can_activate_ability("Ability.GravitySlam");
        assert!(!check_cd.can_activate);
        assert!(check_cd.cooldown_remaining > 2.5);

        // After 3.1s cooldown expires, still blocked by insufficient Mana (15 < 25)!
        asc.tick(3.1, 1);
        let check_mana = asc.can_activate_ability("Ability.GravitySlam");
        assert!(!check_mana.can_activate);
        assert!(
            check_mana
                .failure_reason
                .as_deref()
                .unwrap_or("")
                .contains("Insufficient Mana")
        );
    }

    #[test]
    fn chained_ongoing_required_tags_instant_dispel_and_non_self_cancel() {
        let mut asc = AbilitySystemComp::combat_starter(100.0, 100.0, 20.0);
        asc.add_loose_tag(&GameplayTag::new("State.Channeling"));

        // Deliberately insert GE.B (depends on State.A) BEFORE GE.A (depends on State.Channeling)
        // to prove multi-pass fixed-point inhibition convergence regardless of Vec order!
        let ge_b = GameplayEffectDef {
            id: "GE.B".into(),
            duration_policy: DurationPolicy::Infinite,
            ongoing_required_tags: vec![GameplayTag::new("State.A")],
            granted_tags: vec![GameplayTag::new("State.B")],
            modifiers: vec![GameplayEffectModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: 15.0 },
            }],
            ..Default::default()
        };
        let ge_a = GameplayEffectDef {
            id: "GE.A".into(),
            duration_policy: DurationPolicy::Infinite,
            ongoing_required_tags: vec![GameplayTag::new("State.Channeling")],
            granted_tags: vec![GameplayTag::new("State.A")],
            asset_tags: vec![GameplayTag::new("Effect.Aura.A")],
            ..Default::default()
        };
        asc.apply_effect(ge_b, 1, 1, None, BTreeMap::new(), &[]);
        asc.apply_effect(ge_a, 1, 1, None, BTreeMap::new(), &[]);
        assert!(asc.has_tag(&GameplayTag::new("State.A")));
        assert!(asc.has_tag(&GameplayTag::new("State.B")));
        assert!((asc.attributes.get_current("AttackPower").unwrap() - 35.0).abs() < 1e-4);

        // Removing State.Channeling must cascade-inhibit GE.A AND GE.B in the same call
        asc.remove_loose_tag(&GameplayTag::new("State.Channeling"));
        assert!(!asc.has_tag(&GameplayTag::new("State.A")));
        assert!(!asc.has_tag(&GameplayTag::new("State.B")));
        assert!((asc.attributes.get_current("AttackPower").unwrap() - 20.0).abs() < 1e-4);

        // Restoring State.Channeling must cascade-uninhibit GE.A AND GE.B in the same call
        asc.add_loose_tag(&GameplayTag::new("State.Channeling"));
        assert!(asc.has_tag(&GameplayTag::new("State.B")));
        assert!((asc.attributes.get_current("AttackPower").unwrap() - 35.0).abs() < 1e-4);

        // Instant dispel removing Effect.Aura.A must immediately inhibit GE.B
        let dispel = GameplayEffectDef {
            id: "GE.DispelA".into(),
            duration_policy: DurationPolicy::Instant,
            remove_effects_with_tags: vec![GameplayTag::new("Effect.Aura.A")],
            ..Default::default()
        };
        asc.apply_effect(dispel, 2, 1, None, BTreeMap::new(), &[]);
        assert!(!asc.has_tag(&GameplayTag::new("State.A")));
        assert!(!asc.has_tag(&GameplayTag::new("State.B")));
        assert!((asc.attributes.get_current("AttackPower").unwrap() - 20.0).abs() < 1e-4);

        // Committing an ability mid-channel must NOT self-cancel on its own cooldown/owned tags!
        asc.grant_ability(AbilityDef {
            id: "Ability.ChannelBeam".into(),
            activation_owned_tags: vec![GameplayTag::new("State.Beam")],
            activation_blocked_tags: vec![
                GameplayTag::new("State.Beam"),
                GameplayTag::new("Cooldown.Beam"),
                GameplayTag::new("State.Debuff.Stun"),
            ],
            cooldown_effect: Some(GameplayEffectDef {
                id: "GE.BeamCD".into(),
                duration_policy: DurationPolicy::Duration(2.0),
                granted_tags: vec![GameplayTag::new("Cooldown.Beam")],
                ..Default::default()
            }),
            ..Default::default()
        });
        let (h, _) = asc.begin_ability_activation("Ability.ChannelBeam", None).unwrap();
        asc.commit_ability("Ability.ChannelBeam", 1).unwrap();
        assert!(asc.cancel_newly_blocked_abilities().is_empty());
        assert_eq!(asc.active_abilities.len(), 1);
        // External Stun DOES still cancel it!
        asc.add_loose_tag(&GameplayTag::new("State.Debuff.Stun"));
        assert_eq!(asc.cancel_newly_blocked_abilities(), vec![h]);
        assert!(asc.active_abilities.is_empty());
    }

    #[test]
    fn max_health_reduction_clamps_health_base_and_tick_guards_nan_and_tiny_period() {
        let mut asc = AbilitySystemComp::combat_starter(100.0, 50.0, 10.0);
        // Permanently reduce MaxHealth by 40 -> MaxHealth=60 AND Health.base must clamp to 60!
        asc.apply_effect(
            GameplayEffectDef {
                id: "GE.CurseMaxHP".into(),
                duration_policy: DurationPolicy::Instant,
                modifiers: vec![GameplayEffectModifier {
                    attribute: "MaxHealth".into(),
                    op: ModifierOp::Add,
                    magnitude: ModifierMagnitude::ScalableFloat { value: -40.0 },
                }],
                ..Default::default()
            },
            2,
            1,
            None,
            BTreeMap::new(),
            &[],
        );
        assert!((asc.attributes.get_base("MaxHealth").unwrap() - 60.0).abs() < 1e-4);
        assert!((asc.attributes.get_base("Health").unwrap() - 60.0).abs() < 1e-4);

        // Next -10 damage drops Health to 50 (no phantom 40 HP shield!)
        asc.apply_effect(
            GameplayEffectDef {
                id: "GE.Hit".into(),
                duration_policy: DurationPolicy::Instant,
                modifiers: vec![GameplayEffectModifier {
                    attribute: "Health".into(),
                    op: ModifierOp::Add,
                    magnitude: ModifierMagnitude::ScalableFloat { value: -10.0 },
                }],
                ..Default::default()
            },
            2,
            1,
            None,
            BTreeMap::new(),
            &[],
        );
        assert!((asc.attributes.get_base("Health").unwrap() - 50.0).abs() < 1e-4);

        // NaN / Inf dt and sub-millisecond malformed period must never panic or infinite-loop
        asc.apply_effect(
            GameplayEffectDef {
                id: "GE.TinyPeriod".into(),
                duration_policy: DurationPolicy::Duration(1.0),
                period: Some(1e-8),
                modifiers: vec![GameplayEffectModifier {
                    attribute: "Health".into(),
                    op: ModifierOp::Add,
                    magnitude: ModifierMagnitude::ScalableFloat { value: -1.0 },
                }],
                ..Default::default()
            },
            2,
            1,
            None,
            BTreeMap::new(),
            &[],
        );
        assert!(asc.tick(f32::NAN, 1).is_empty());
        assert!(asc.tick(f32::INFINITY, 1).is_empty());
        asc.tick(1.0, 1);
        assert!((asc.attributes.get_base("Health").unwrap() - 50.0).abs() < 1e-4);
    }
}
