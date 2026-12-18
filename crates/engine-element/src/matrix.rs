use crate::types::{ElementSkillConfig, ElementType, ReactionKind, ReactionSlot};

/// Exact ordered elemental reaction lookup: `(target / 被反应元素, applied / 加上去的元素) -> ReactionKind`.
///
/// Order is strictly asymmetric per design specification:
/// - `(Water, Ice) -> None`, while `(Ice, Water) -> Freeze`
/// - `(Earth, Fire) -> Extinguish`, while `(Fire, Earth) -> Extinguish`
/// - `(Grass, Fire) -> BurnLevel1`, while `(Fire, Grass) -> BurnLevel2`
/// - `(Ice, Fire) -> Liquefy`, while `(Fire, Ice) -> LiquefyAndExtinguish`
/// - `(Water, Grass) -> Flourish`, while `(Earth, Grass) -> Sow`, `(Grass, Earth) -> Flourish`
/// - `(Default, *)` and `(*, Default)` -> `None`.
pub const fn resolve_reaction(target: ElementType, applied: ElementType) -> ReactionKind {
    use ElementType::*;
    use ReactionKind::*;

    match (target, applied) {
        // ── 被反应元素 = 水 (Water) ──
        (Water, Fire) => Evaporate,
        (Water, Lightning) => Conduct,
        (Water, Grass) => Flourish,

        // ── 被反应元素 = 土 (Earth) ──
        (Earth, Fire) => Extinguish,
        (Earth, Ice) => Frost,
        (Earth, Lightning) => Conduct,
        (Earth, Grass) => Sow,

        // ── 被反应元素 = 火 (Fire) ──
        (Fire, Earth) => Extinguish,
        (Fire, Water) => Extinguish,
        (Fire, Ice) => LiquefyAndExtinguish,
        (Fire, Wind) => Diffuse,
        (Fire, Lightning) => Explode,
        (Fire, Grass) => BurnLevel2,

        // ── 被反应元素 = 冰 (Ice) ──
        (Ice, Water) => Freeze,
        (Ice, Fire) => Liquefy,

        // ── 被反应元素 = 风 (Wind) ──
        (Wind, Fire) => Diffuse,

        // ── 被反应元素 = 雷 (Lightning) ──
        (Lightning, Water) => Conduct,
        (Lightning, Fire) => Explode,

        // ── 被反应元素 = 草 (Grass) ──
        (Grass, Earth) => Flourish,
        (Grass, Water) => Flourish,
        (Grass, Fire) => BurnLevel1,
        (Grass, Ice) => Frost,

        // All other ordered pairs (including any pair involving Default) yield no reaction.
        _ => None,
    }
}

/// Dual-element resolution order for entities carrying `(primary, secondary)`.
///
/// The outer / coating `secondary` element reacts first (e.g., Fire hitting Frosted Earth melts
/// the surface Ice via `Liquefy`; Water hitting Burning Grass extinguishes the Fire coating first).
/// Falls back to `primary` if `secondary` is absent or yields `ReactionKind::None`.
pub fn resolve_dual_reaction(
    primary: ElementType,
    secondary: Option<ElementType>,
    applied: ElementType,
) -> Option<(ReactionSlot, ElementType, ReactionKind)> {
    if applied == ElementType::Default {
        return None;
    }
    if let Some(sec) = secondary {
        if sec != ElementType::Default {
            let r = resolve_reaction(sec, applied);
            if !r.is_none() {
                return Some((ReactionSlot::Secondary, sec, r));
            }
        }
    }
    let r = resolve_reaction(primary, applied);
    if !r.is_none() {
        return Some((ReactionSlot::Primary, primary, r));
    }
    None
}

/// Dual-element resolution honoring custom `ElementSkillConfig::matrix_overrides`.
pub fn resolve_dual_reaction_with_config(
    primary: ElementType,
    secondary: Option<ElementType>,
    applied: ElementType,
    config: &ElementSkillConfig,
) -> Option<(ReactionSlot, ElementType, ReactionKind)> {
    if applied == ElementType::Default {
        return None;
    }
    if let Some(sec) = secondary {
        if sec != ElementType::Default {
            let r = config.resolve_matrix(sec, applied);
            if !r.is_none() {
                return Some((ReactionSlot::Secondary, sec, r));
            }
        }
    }
    let r = config.resolve_matrix(primary, applied);
    if !r.is_none() {
        return Some((ReactionSlot::Primary, primary, r));
    }
    None
}
