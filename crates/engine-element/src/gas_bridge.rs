use crate::types::{
    ElementBrushComp, ElementType, ElementalComp, ReactionEffectDuration, ReactionKind,
    ReactionSpec,
};
use engine_ecs::components::EntityId;
use engine_gas::{
    AbilityDef, AbilitySystemComp, AttributeClamp, DurationPolicy, GameplayCueEvent,
    GameplayCueOp, GameplayEffectDef, GameplayEffectModifier, GameplayTag, ModifierMagnitude,
    ModifierOp, StackingPolicy,
};
use std::collections::BTreeMap;

/// GAS attribute & tag naming conventions for the Elemental Reaction & Brush system.
pub const ATTR_BRUSH_CHARGE: &str = "BrushCharge";
pub const ATTR_MAX_BRUSH_CHARGE: &str = "MaxBrushCharge";
pub const ATTR_ELEMENT_INTEGRITY: &str = "ElementIntegrity";
pub const ATTR_BURN_LEVEL: &str = "BurnLevel";

pub const ABILITY_BRUSH_DIP: &str = "Ability.ElementBrush.Dip";
pub const ABILITY_BRUSH_CAST: &str = "Ability.ElementBrush.Cast";

pub fn tag_base_element(elem: ElementType) -> GameplayTag {
    GameplayTag::new(format!("Element.Base.{}", elem.gas_tag_suffix()))
}

pub fn tag_secondary_element(elem: ElementType) -> GameplayTag {
    GameplayTag::new(format!("Element.Secondary.{}", elem.gas_tag_suffix()))
}

pub fn tag_brush_held(elem: ElementType) -> GameplayTag {
    if elem == ElementType::Default {
        GameplayTag::new("Brush.Empty")
    } else {
        GameplayTag::new(format!("Brush.Held.{}", elem.gas_tag_suffix()))
    }
}

/// Ensure an `AbilitySystemComp` has the standard elemental attributes & grants brush abilities if needed.
pub fn ensure_elemental_gas_attributes(asc: &mut AbilitySystemComp, elem: &ElementalComp) {
    asc.ensure_runtime_init();
    if !asc.attributes.contains(ATTR_ELEMENT_INTEGRITY) {
        asc.attributes.define(
            ATTR_ELEMENT_INTEGRITY,
            100.0,
            Some(AttributeClamp {
                min: Some(0.0),
                max: Some(100.0),
                max_attribute: None,
            }),
        );
    }
    if !asc.attributes.contains(ATTR_BURN_LEVEL) {
        asc.attributes.define(
            ATTR_BURN_LEVEL,
            elem.effective_burn_level() as f32,
            Some(AttributeClamp {
                min: Some(0.0),
                max: Some(2.0),
                max_attribute: None,
            }),
        );
    }
}

/// Synchronize an entity's `ElementalComp` tags and attributes into its `AbilitySystemComp`.
pub fn sync_elemental_to_gas(asc: &mut AbilitySystemComp, elem: &ElementalComp) {
    ensure_elemental_gas_attributes(asc, elem);

    // Refresh base & secondary element loose tags cleanly without accumulating stale tags.
    for e in ElementType::ALL {
        let base_t = tag_base_element(e);
        if e == elem.primary {
            if !asc.has_tag(&base_t) {
                asc.add_loose_tag(&base_t);
            }
        } else if asc.tags.total_count_exact(&base_t) > 0 {
            asc.remove_loose_tag(&base_t);
        }

        let sec_t = tag_secondary_element(e);
        if elem.secondary == Some(e) && e != ElementType::Default {
            if !asc.has_tag(&sec_t) {
                asc.add_loose_tag(&sec_t);
            }
        } else if asc.tags.total_count_exact(&sec_t) > 0 {
            asc.remove_loose_tag(&sec_t);
        }
    }

    // Trait tags
    sync_bool_tag(
        asc,
        "Element.Trait.Light",
        elem.weight == crate::types::WeightClass::Light,
    );
    sync_bool_tag(
        asc,
        "Element.Trait.Heavy",
        elem.weight == crate::types::WeightClass::Heavy,
    );
    sync_bool_tag(asc, "Element.Trait.Solidified", elem.solidified);
    sync_bool_tag(asc, "Element.Trait.Combustible", elem.combustible);
    sync_bool_tag(asc, "Element.Trait.Conductive", elem.is_currently_conductive());

    // Live state tags
    let burn_lvl = elem.effective_burn_level();
    sync_bool_tag(asc, "Element.State.Burning1", burn_lvl == 1);
    sync_bool_tag(asc, "Element.State.Burning2", burn_lvl >= 2);
    sync_bool_tag(
        asc,
        "Element.State.Frosted",
        elem.secondary == Some(ElementType::Ice),
    );
    sync_bool_tag(
        asc,
        "Element.State.Conducting",
        elem.secondary == Some(ElementType::Lightning),
    );
    sync_bool_tag(
        asc,
        "Element.State.Flourishing",
        elem.flourishing_remaining_sec > 0.0,
    );
    sync_bool_tag(asc, "Element.State.Consumed", elem.consumed);

    // Sync numeric attributes
    asc.attributes.set_base(ATTR_BURN_LEVEL, burn_lvl as f32);
    let integrity = if elem.consumed {
        0.0
    } else if elem.burn_level > 0 && !elem.solidified && elem.burn_duration_sec > 1e-4 {
        ((elem.burn_remaining_sec / elem.burn_duration_sec) * 100.0).clamp(0.0, 100.0)
    } else {
        100.0
    };
    asc.attributes.set_base(ATTR_ELEMENT_INTEGRITY, integrity);
    if asc.active_effects.is_empty() {
        asc.attributes.sync_current_to_base();
    } else {
        if let Some(v) = asc.attributes.attributes.get_mut(ATTR_BURN_LEVEL) {
            v.current = v.base;
        }
        if let Some(v) = asc.attributes.attributes.get_mut(ATTR_ELEMENT_INTEGRITY) {
            v.current = v.base;
        }
    }
}

/// Ensure brush attributes (`BrushCharge`, `MaxBrushCharge`) and starter abilities exist on the holder's ASC,
/// and synchronize the live brush charge & held-element tag.
pub fn sync_brush_to_gas(asc: &mut AbilitySystemComp, brush: &ElementBrushComp) {
    asc.ensure_runtime_init();
    if !asc.attributes.contains(ATTR_MAX_BRUSH_CHARGE) {
        asc.attributes.define(
            ATTR_MAX_BRUSH_CHARGE,
            brush.max_charge.max(1.0),
            Some(AttributeClamp {
                min: Some(1.0),
                max: None,
                max_attribute: None,
            }),
        );
    } else {
        asc.attributes
            .set_base(ATTR_MAX_BRUSH_CHARGE, brush.max_charge.max(1.0));
    }
    if !asc.attributes.contains(ATTR_BRUSH_CHARGE) {
        asc.attributes.define(
            ATTR_BRUSH_CHARGE,
            brush.charge.clamp(0.0, brush.max_charge),
            Some(AttributeClamp {
                min: Some(0.0),
                max: None,
                max_attribute: Some(ATTR_MAX_BRUSH_CHARGE.to_string()),
            }),
        );
    } else {
        asc.attributes
            .set_base(ATTR_BRUSH_CHARGE, brush.charge.clamp(0.0, brush.max_charge));
    }
    asc.attributes.sync_current_to_base();

    // Ensure canonical brush abilities are registered on the ASC for GAS Inspector & tooling.
    if !asc
        .granted_abilities
        .iter()
        .any(|a| a.def.id == ABILITY_BRUSH_DIP)
    {
        asc.grant_ability(AbilityDef {
            id: ABILITY_BRUSH_DIP.into(),
            ability_tags: vec![GameplayTag::new("Ability.ElementBrush.Dip")],
            ..Default::default()
        });
    }
    if !asc
        .granted_abilities
        .iter()
        .any(|a| a.def.id == ABILITY_BRUSH_CAST)
    {
        asc.grant_ability(AbilityDef {
            id: ABILITY_BRUSH_CAST.into(),
            ability_tags: vec![GameplayTag::new("Ability.ElementBrush.Cast")],
            cost_effect: Some(build_brush_cast_cost_effect(brush.cast_cost)),
            cooldown_effect: Some(GameplayEffectDef {
                id: "GE.ElementBrush.CastCooldown".into(),
                duration_policy: DurationPolicy::Duration(brush.cast_cooldown_sec.max(0.05)),
                granted_tags: vec![GameplayTag::new("Cooldown.ElementBrush.Cast")],
                ..Default::default()
            }),
            activation_blocked_tags: vec![
                GameplayTag::new("Brush.Empty"),
                GameplayTag::new("Cooldown.ElementBrush.Cast"),
            ],
            ..Default::default()
        });
    }

    // Sync Brush.Held.* / Brush.Empty tags
    for e in ElementType::ALL {
        let t = tag_brush_held(e);
        if e == brush.dipped_element {
            if !asc.has_tag(&t) {
                asc.add_loose_tag(&t);
            }
        } else if asc.tags.total_count_exact(&t) > 0 {
            asc.remove_loose_tag(&t);
        }
    }
}

/// Build a GAS `GameplayEffectDef` for Burn Lv.1 or Lv.2 DoT.
pub fn build_burn_effect(level: u8, duration_sec: f32) -> GameplayEffectDef {
    let clamped = level.clamp(1, 2);
    let (id, tag, cue, tick_damage) = if clamped >= 2 {
        (
            "GE.Element.Burn2",
            "Element.State.Burning2",
            "Cue.Element.Burn2.Tick",
            -26.0,
        )
    } else {
        (
            "GE.Element.Burn1",
            "Element.State.Burning1",
            "Cue.Element.Burn1.Tick",
            -14.0,
        )
    };
    GameplayEffectDef {
        id: id.into(),
        duration_policy: DurationPolicy::Duration(duration_sec.max(0.25)),
        period: Some(0.5),
        execute_periodic_on_apply: false,
        stacking: StackingPolicy::AggregateByTarget,
        max_stacks: 1,
        refresh_duration_on_stack: true,
        modifiers: vec![GameplayEffectModifier {
            attribute: ATTR_ELEMENT_INTEGRITY.into(),
            op: ModifierOp::Add,
            magnitude: ModifierMagnitude::ScalableFloat { value: tick_damage },
        }],
        granted_tags: vec![GameplayTag::new(tag)],
        asset_tags: vec![GameplayTag::new("Effect.Element.Burn")],
        gameplay_cues: vec![GameplayTag::new(cue)],
        ..Default::default()
    }
}

/// Build a GAS `GameplayEffectDef` for temporary Frost coating (`霜冻`).
pub fn build_frost_effect(duration_sec: f32) -> GameplayEffectDef {
    GameplayEffectDef {
        id: "GE.Element.Frosted".into(),
        duration_policy: DurationPolicy::Duration(duration_sec.max(0.25)),
        stacking: StackingPolicy::AggregateByTarget,
        max_stacks: 1,
        refresh_duration_on_stack: true,
        granted_tags: vec![GameplayTag::new("Element.State.Frosted")],
        asset_tags: vec![GameplayTag::new("Effect.Element.Frost")],
        gameplay_cues: vec![GameplayTag::new("Cue.Element.Reaction.Frost")],
        ..Default::default()
    }
}

/// Build a GAS `GameplayEffectDef` for temporary Lightning conduction (`导电`).
pub fn build_conduct_effect(duration_sec: f32) -> GameplayEffectDef {
    GameplayEffectDef {
        id: "GE.Element.Conducting".into(),
        duration_policy: DurationPolicy::Duration(duration_sec.max(0.25)),
        stacking: StackingPolicy::AggregateByTarget,
        max_stacks: 1,
        refresh_duration_on_stack: true,
        granted_tags: vec![GameplayTag::new("Element.State.Conducting")],
        asset_tags: vec![GameplayTag::new("Effect.Element.Conduct")],
        gameplay_cues: vec![GameplayTag::new("Cue.Element.Reaction.Conduct")],
        ..Default::default()
    }
}

/// Build a GAS `GameplayEffectDef` for Grass Flourishing sparkle (`茂盛`).
pub fn build_flourish_effect(duration_sec: f32) -> GameplayEffectDef {
    GameplayEffectDef {
        id: "GE.Element.Flourishing".into(),
        duration_policy: DurationPolicy::Duration(duration_sec.max(0.25)),
        stacking: StackingPolicy::AggregateByTarget,
        max_stacks: 1,
        refresh_duration_on_stack: true,
        granted_tags: vec![GameplayTag::new("Element.State.Flourishing")],
        asset_tags: vec![GameplayTag::new("Effect.Element.Flourish")],
        gameplay_cues: vec![GameplayTag::new("Cue.Element.Reaction.Flourish")],
        ..Default::default()
    }
}

/// Build an Instant GAS `GameplayEffectDef` that deducts `BrushCharge` on cast.
pub fn build_brush_cast_cost_effect(cost: f32) -> GameplayEffectDef {
    GameplayEffectDef {
        id: "GE.ElementBrush.CastCost".into(),
        duration_policy: DurationPolicy::Instant,
        modifiers: vec![GameplayEffectModifier {
            attribute: ATTR_BRUSH_CHARGE.into(),
            op: ModifierOp::Add,
            magnitude: ModifierMagnitude::ScalableFloat {
                value: -cost.abs(),
            },
        }],
        ..Default::default()
    }
}

/// Build a custom data-driven GAS `GameplayEffectDef` from a `ReactionSpec`.
pub fn build_reaction_custom_effect(
    reaction: ReactionKind,
    spec: &ReactionSpec,
    duration_mul: f32,
) -> GameplayEffectDef {
    let policy = match spec.gas_duration_policy {
        ReactionEffectDuration::Instant => DurationPolicy::Instant,
        ReactionEffectDuration::Duration => {
            DurationPolicy::Duration((spec.gas_duration_sec * duration_mul.max(0.1)).max(0.1))
        }
        ReactionEffectDuration::Infinite => DurationPolicy::Infinite,
    };
    let period = if matches!(spec.gas_duration_policy, ReactionEffectDuration::Instant)
        || spec.gas_period_sec <= 1e-3
    {
        None
    } else {
        Some(spec.gas_period_sec.max(0.05))
    };
    let mut modifiers = Vec::new();
    let attr = spec.gas_attribute.trim();
    if !attr.is_empty() && (spec.gas_magnitude.abs() > 1e-5 || spec.gas_modifier_op == crate::types::ReactionModifierOp::Override) {
        modifiers.push(GameplayEffectModifier {
            attribute: attr.to_string(),
            op: spec.gas_modifier_op.to_gas_op(),
            magnitude: ModifierMagnitude::ScalableFloat {
                value: spec.gas_magnitude,
            },
        });
    }
    let granted_tags: Vec<GameplayTag> = spec
        .gas_granted_tags
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(GameplayTag::new)
        .collect();
    let cue_tag = if spec.gas_cue_tag.trim().is_empty() {
        reaction.cue_tag()
    } else {
        spec.gas_cue_tag.trim()
    };
    GameplayEffectDef {
        id: format!("GE.Element.Reaction.{}", reaction.as_str()),
        duration_policy: policy,
        period,
        execute_periodic_on_apply: false,
        stacking: StackingPolicy::AggregateByTarget,
        max_stacks: spec.gas_max_stacks.max(1),
        refresh_duration_on_stack: true,
        modifiers,
        granted_tags,
        asset_tags: vec![GameplayTag::new(format!(
            "Effect.Element.Reaction.{}",
            reaction.as_str()
        ))],
        gameplay_cues: vec![GameplayTag::new(cue_tag)],
        ..Default::default()
    }
}

/// Apply a timed elemental status effect directly onto an entity's ASC (if present).
pub fn apply_gas_status_effect(
    asc: &mut AbilitySystemComp,
    effect: GameplayEffectDef,
    source_id: Option<EntityId>,
    target_id: EntityId,
) {
    asc.ensure_runtime_init();
    asc.apply_effect(
        effect,
        source_id.map(|id| id.0).unwrap_or(0),
        target_id.0,
        None,
        BTreeMap::new(),
        &[],
    );
}

/// Create a `GameplayCueEvent` emitted when an elemental reaction fires.
pub fn make_reaction_cue(
    reaction: ReactionKind,
    target_id: EntityId,
    source_id: Option<EntityId>,
    world_pos: [f32; 3],
    magnitude: f32,
) -> GameplayCueEvent {
    GameplayCueEvent {
        cue_tag: GameplayTag::new(reaction.cue_tag()),
        op: GameplayCueOp::Executed,
        target_entity: target_id.0,
        source_entity: source_id.map(|id| id.0).unwrap_or(0),
        magnitude,
        position: Some(world_pos),
        payload: serde_json::json!({
            "reaction": reaction.as_str(),
        }),
    }
}

/// Create a generic elemental cue (e.g. `Cue.Element.BrushDip`, `Cue.Element.BrushCast`, `Cue.Element.BurnConsumed`).
pub fn make_custom_element_cue(
    cue_tag: &str,
    target_id: EntityId,
    source_id: Option<EntityId>,
    world_pos: [f32; 3],
    magnitude: f32,
) -> GameplayCueEvent {
    GameplayCueEvent {
        cue_tag: GameplayTag::new(cue_tag),
        op: GameplayCueOp::Executed,
        target_entity: target_id.0,
        source_entity: source_id.map(|id| id.0).unwrap_or(0),
        magnitude,
        position: Some(world_pos),
        payload: serde_json::Value::Null,
    }
}

fn sync_bool_tag(asc: &mut AbilitySystemComp, tag_name: &str, active: bool) {
    let tag = GameplayTag::new(tag_name);
    if active {
        if !asc.has_tag(&tag) {
            asc.add_loose_tag(&tag);
        }
    } else if asc.tags.total_count_exact(&tag) > 0 {
        asc.remove_loose_tag(&tag);
    }
}
