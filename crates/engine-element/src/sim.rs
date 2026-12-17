use crate::gas_bridge::{
    apply_gas_status_effect, build_burn_effect, build_conduct_effect, build_flourish_effect,
    build_frost_effect, make_custom_element_cue, make_reaction_cue, sync_brush_to_gas,
    sync_elemental_to_gas,
};
use crate::matrix::{resolve_dual_reaction, resolve_reaction};
use crate::types::{
    ElementBrushComp, ElementProjectile, ElementType, ElementalComp, ReactionEventRecord,
    ReactionKind, ReactionSlot, WeightClass, WindRestPose,
};
use engine_core::render_settings::FootprintShape;
use engine_ecs::components::{
    Active, EffectiveActive, EntityId, GlobalTransform, Name, Parent, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_gas::{AbilitySystemComp, GameplayCueEvent, GameplayEvent, GameplayTag};
use engine_splat::sdf::SdfShape;
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use glam::{EulerRot, Quat, Vec3};
use std::collections::{HashMap, HashSet, VecDeque};

const MAX_REACTION_LOG: usize = 256;
const MAX_CONDUCT_HOPS: u32 = 12;
const MAX_CONDUCT_NODES: usize = 48;
const CONDUCT_COOLDOWN_SEC: f32 = 0.60;
const EXPLOSION_COOLDOWN_SEC: f32 = 0.35;
const DIFFUSE_COOLDOWN_SEC: f32 = 0.45;
const MIN_SOW_SPACING: f32 = 0.42;
const MAX_TEMP_SPAWNS: usize = 96;
const MAX_PROJECTILES: usize = 160;

/// Raycast hit interface supplied by `EngineHost` (or headless test harness) for swept projectile impact.
#[derive(Copy, Clone, Debug)]
pub struct ElementalRayHit {
    pub entity: EntityId,
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
}

/// VFX request emitted by elemental reactions (translated to `engine-vfx` / `DynamicSplat` in `EngineHost`).
#[derive(Clone, Debug)]
pub struct ElementalVfxCue {
    pub recipe: String,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub scale: f32,
    pub color: [u8; 3],
}

/// Radial physical impulse emitted by `Explode` reactions.
#[derive(Copy, Clone, Debug)]
pub struct ElementalBlastImpulse {
    pub center: [f32; 3],
    pub radius: f32,
    pub strength: f32,
}

/// Output produced by one elemental tick or reaction dispatch.
#[derive(Clone, Debug, Default)]
pub struct ElementalStepOutput {
    pub reactions: Vec<ReactionEventRecord>,
    pub gas_cues: Vec<GameplayCueEvent>,
    pub gas_events: Vec<GameplayEvent>,
    pub vfx_cues: Vec<ElementalVfxCue>,
    pub blast_impulses: Vec<ElementalBlastImpulse>,
    pub dirty_visual_entities: Vec<EntityId>,
    pub topology_changed: bool,
}

impl ElementalStepOutput {
    pub fn extend(&mut self, other: ElementalStepOutput) {
        self.reactions.extend(other.reactions);
        self.gas_cues.extend(other.gas_cues);
        self.gas_events.extend(other.gas_events);
        self.vfx_cues.extend(other.vfx_cues);
        self.blast_impulses.extend(other.blast_impulses);
        self.dirty_visual_entities.extend(other.dirty_visual_entities);
        self.topology_changed |= other.topology_changed;
    }
}

/// Result returned by `brush_dip`.
#[derive(Clone, Debug)]
pub struct BrushDipResult {
    pub dipped: bool,
    pub element: ElementType,
    pub target_entity: Option<EntityId>,
    pub charge: f32,
    pub max_charge: f32,
    pub reason: String,
}

/// Result returned by `brush_cast`.
#[derive(Clone, Debug)]
pub struct BrushCastResult {
    pub cast: bool,
    pub element: ElementType,
    pub projectiles_spawned: u32,
    pub charge_remaining: f32,
    pub reason: String,
}

#[derive(Clone, Debug)]
struct TempSpawnEntry {
    entity: EntityId,
    remaining_sec: f32,
    rise_speed: f32,
}

/// Authoritative Play-mode runtime state for the Elemental Reaction & Brush system.
/// Cleared completely whenever Play mode stops so Edit scenes stay 100% clean.
#[derive(Clone, Debug, Default)]
pub struct ElementalRuntimeState {
    pub sim_time_sec: f32,
    next_seq: u64,
    next_proj_id: u64,
    pub projectiles: Vec<ElementProjectile>,
    pub reaction_log: VecDeque<ReactionEventRecord>,
    conduct_cooldowns: HashMap<EntityId, f32>,
    explosion_cooldowns: HashMap<EntityId, f32>,
    diffuse_cooldowns: HashMap<EntityId, f32>,
    sown_positions: HashMap<EntityId, Vec<Vec3>>,
    temp_spawns: Vec<TempSpawnEntry>,
    wind_rest_poses: HashMap<EntityId, WindRestPose>,
    base_material_cache: HashMap<EntityId, ([u8; 3], [f32; 3], f32)>,
    pub total_reactions: u64,
}

impl ElementalRuntimeState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn recent_reactions(&self, limit: usize) -> Vec<ReactionEventRecord> {
        let take = limit.min(self.reaction_log.len());
        self.reaction_log
            .iter()
            .rev()
            .take(take)
            .cloned()
            .collect()
    }

    fn record_reaction(&mut self, mut rec: ReactionEventRecord) -> ReactionEventRecord {
        self.next_seq = self.next_seq.saturating_add(1);
        self.total_reactions = self.total_reactions.saturating_add(1);
        rec.seq = self.next_seq;
        rec.time_sec = self.sim_time_sec;
        if self.reaction_log.len() >= MAX_REACTION_LOG {
            self.reaction_log.pop_front();
        }
        self.reaction_log.push_back(rec.clone());
        rec
    }

    fn alloc_proj_id(&mut self) -> u64 {
        self.next_proj_id = self.next_proj_id.saturating_add(1);
        self.next_proj_id
    }
}

fn transform_from_pos(pos: Vec3) -> Transform {
    Transform {
        pos: pos.to_array(),
        ..Default::default()
    }
}

fn transform_quat(tr: &Transform) -> Quat {
    Quat::from_euler(
        EulerRot::YXZ,
        tr.rot_deg[1].to_radians(),
        tr.rot_deg[0].to_radians(),
        tr.rot_deg[2].to_radians(),
    )
}

fn quat_to_transform_rot_deg(q: Quat) -> [f32; 3] {
    let (ry, rx, rz) = q.to_euler(EulerRot::YXZ);
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

fn is_entity_active(world: &GameWorld, id: EntityId) -> bool {
    world
        .get_comp::<EffectiveActive>(id)
        .map(|a| a.0)
        .unwrap_or_else(|| world.is_self_active(id))
}

fn set_entity_active(world: &mut GameWorld, id: EntityId, active: bool) {
    if let Some(mut act) = world.get_comp_mut::<Active>(id) {
        act.0 = active;
    }
    world.bump_metadata_version();
    world.rebuild_children_and_transforms();
}

fn find_entity_by_name(world: &GameWorld, target_name: &str) -> Option<EntityId> {
    for &id in world.entity_ids() {
        if let Some(n) = world.get_comp::<Name>(id) {
            if n.0 == target_name {
                return Some(id);
            }
        }
    }
    None
}

/// Resolve an entity's world position from `GlobalTransform` (or `Transform` fallback).
pub fn entity_world_pos(world: &GameWorld, id: EntityId) -> Vec3 {
    if let Some(gt) = world.get_comp::<GlobalTransform>(id) {
        return gt.0.w_axis.truncate();
    }
    if let Some(tr) = world.get_comp::<Transform>(id) {
        return Vec3::from_array(tr.pos);
    }
    Vec3::ZERO
}

/// Resolve an entity's effective `ElementalComp`: checks `entity_id` first (so nested child parts
/// with distinct elements always take priority!), then walks up `Parent` if the child has none.
pub fn resolve_effective_elemental(
    world: &GameWorld,
    entity_id: EntityId,
) -> Option<(EntityId, ElementalComp)> {
    let mut cur = Some(entity_id);
    let mut depth = 0;
    while let Some(id) = cur {
        if depth > 32 {
            break;
        }
        if let Some(elem) = world.get_comp::<ElementalComp>(id) {
            return Some((id, (*elem).clone()));
        }
        cur = world.get_comp::<Parent>(id).map(|p| p.0);
        depth += 1;
    }
    None
}

/// Resolve the exact element of a specific Gaussian splat at `world_pos` on `entity_id`.
/// Checks per-splat `splat_zones` first, then child/entity `secondary`/`primary`, then parent fallback,
/// and finally `ElementType::Default`.
pub fn resolve_splat_element_at(
    world: &GameWorld,
    entity_id: EntityId,
    world_pos: Option<Vec3>,
) -> (EntityId, ElementType) {
    let Some((owner_id, elem)) = resolve_effective_elemental(world, entity_id) else {
        return (entity_id, ElementType::Default);
    };
    let local_pos = world_pos.map(|wp| world_to_local(world, owner_id, wp));
    (owner_id, elem.element_for_dip(local_pos))
}

fn world_to_local(world: &GameWorld, id: EntityId, wp: Vec3) -> Vec3 {
    if let Some(gt) = world.get_comp::<GlobalTransform>(id) {
        if gt.0.determinant().abs() > 1e-6 {
            return gt.0.inverse().transform_point3(wp);
        }
    }
    if let Some(tr) = world.get_comp::<Transform>(id) {
        let m = tr.to_mat4();
        if m.determinant().abs() > 1e-6 {
            return m.inverse().transform_point3(wp);
        }
    }
    wp
}

fn entity_display_name(world: &GameWorld, id: EntityId) -> String {
    world
        .get_comp::<Name>(id)
        .map(|n| n.0.clone())
        .unwrap_or_else(|| format!("Entity#{}", id.0))
}

fn capture_wind_rest(id: EntityId, tr: &Transform) -> WindRestPose {
    let phase_seed =
        ((id.0.wrapping_mul(2654435761) & 0xFFFF) as f32 / 65535.0) * std::f32::consts::TAU;
    WindRestPose {
        pos: Vec3::from_array(tr.pos),
        rot_deg: tr.rot_deg,
        rot_quat: transform_quat(tr),
        scale: tr.scale,
        phase_seed,
    }
}

/// Initialize Play-mode elemental state across the whole `GameWorld`:
/// syncs GAS tags/attributes, initializes native Fire burn timers, captures Wind rest poses
/// and base material colors.
pub fn init_elemental_world_for_play(world: &mut GameWorld, state: &mut ElementalRuntimeState) {
    state.clear();

    let elem_ids: Vec<EntityId> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|id| world.get_comp::<ElementalComp>(*id).is_some())
        .collect();

    for id in elem_ids {
        if let Some(mat) = world.get_comp::<PixelMaterialComp>(id) {
            state
                .base_material_cache
                .insert(id, (mat.color, mat.emissive_color, mat.emissive_intensity));
        }
        if let Some(tr) = world.get_comp::<Transform>(id) {
            state.wind_rest_poses.insert(id, capture_wind_rest(id, &tr));
        }
        let elem_snapshot = if let Some(mut elem) = world.get_comp_mut::<ElementalComp>(id) {
            if elem.primary == ElementType::Fire && elem.burn_level == 0 {
                elem.burn_level = 1;
            }
            if elem.burn_level > 0 && elem.burn_remaining_sec <= 0.0 {
                elem.burn_remaining_sec = elem.burn_duration_sec.max(0.5);
            }
            elem.consumed = false;
            elem.suppressed_remaining_sec = 0.0;
            elem.spread_cooldown_sec = 0.0;
            elem.sown_count = 0;
            Some(elem.clone())
        } else {
            None
        };
        if let Some(elem) = elem_snapshot {
            if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(id) {
                sync_elemental_to_gas(&mut asc, &elem);
            }
        }
    }

    let brush_ids: Vec<EntityId> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|id| world.get_comp::<ElementBrushComp>(*id).is_some())
        .collect();
    for id in brush_ids {
        if let Some(brush) = world.get_comp::<ElementBrushComp>(id).map(|b| (*b).clone()) {
            if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(id) {
                sync_brush_to_gas(&mut asc, &brush);
            }
        }
    }
}

/// Dip (`蘸取`) the element from `target_id` (optionally at `hit_pos` for per-splat zones) into
/// `caster_id`'s `ElementBrushComp` and sync GAS `BrushCharge`.
pub fn brush_dip(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    caster_id: EntityId,
    target_id: EntityId,
    hit_pos: Option<Vec3>,
    out: &mut ElementalStepOutput,
) -> BrushDipResult {
    let Some(brush_snap) = world
        .get_comp::<ElementBrushComp>(caster_id)
        .map(|b| (*b).clone())
    else {
        return BrushDipResult {
            dipped: false,
            element: ElementType::Default,
            target_entity: Some(target_id),
            charge: 0.0,
            max_charge: 0.0,
            reason: "Caster has no ElementBrushComp".into(),
        };
    };

    let (owner_id, elem_type) = resolve_splat_element_at(world, target_id, hit_pos);
    let dip_grant = world
        .get_comp::<ElementalComp>(owner_id)
        .map(|e| e.dip_grant_amount)
        .unwrap_or(brush_snap.max_charge);

    if elem_type == ElementType::Default && !brush_snap.allow_dip_default {
        return BrushDipResult {
            dipped: false,
            element: brush_snap.dipped_element,
            target_entity: Some(owner_id),
            charge: brush_snap.charge,
            max_charge: brush_snap.max_charge,
            reason: "Target is Default element (cannot dip)".into(),
        };
    }

    let (new_charge, max_charge, tip_name) =
        if let Some(mut brush) = world.get_comp_mut::<ElementBrushComp>(caster_id) {
            brush.dipped_element = elem_type;
            if elem_type == ElementType::Default {
                brush.charge = 0.0;
            } else {
                brush.charge = (brush.charge.max(0.0) + dip_grant).min(brush.max_charge);
            }
            brush.total_dips = brush.total_dips.saturating_add(1);
            (brush.charge, brush.max_charge, brush.tip_entity_name.clone())
        } else {
            (0.0, 0.0, None)
        };

    if let Some(brush_now) = world
        .get_comp::<ElementBrushComp>(caster_id)
        .map(|b| (*b).clone())
    {
        if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(caster_id) {
            sync_brush_to_gas(&mut asc, &brush_now);
        }
    }

    if let Some(tip_name) = tip_name {
        if let Some(tip_id) = find_entity_by_name(world, &tip_name) {
            if let Some(mut mat) = world.get_comp_mut::<PixelMaterialComp>(tip_id) {
                mat.color = elem_type.color_rgb();
                mat.tint_override = true;
                mat.emissive_color = elem_type.color_f32();
                mat.emissive_intensity = elem_type.default_emissive_intensity().max(0.35);
                out.dirty_visual_entities.push(tip_id);
            }
        }
    }

    let wp = hit_pos
        .unwrap_or_else(|| entity_world_pos(world, owner_id))
        .to_array();
    out.gas_cues.push(make_custom_element_cue(
        "Cue.Element.BrushDip",
        caster_id,
        Some(owner_id),
        wp,
        new_charge,
    ));
    out.vfx_cues.push(ElementalVfxCue {
        recipe: "element_dip".into(),
        pos: wp,
        normal: [0.0, 1.0, 0.0],
        scale: 0.65,
        color: elem_type.color_rgb(),
    });
    let _ = state;

    BrushDipResult {
        dipped: true,
        element: elem_type,
        target_entity: Some(owner_id),
        charge: new_charge,
        max_charge,
        reason: format!("Dipped {}", elem_type.label_en()),
    }
}

/// Flick / Cast (`挥笔抛洒`) elemental Gaussian splat particles from `caster_id`'s brush along `dir`,
/// consuming `cast_cost` from brush `charge` & GAS `BrushCharge`.
pub fn brush_cast(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    caster_id: EntityId,
    origin: Vec3,
    dir: Vec3,
    out: &mut ElementalStepOutput,
) -> BrushCastResult {
    let Some(brush) = world
        .get_comp::<ElementBrushComp>(caster_id)
        .map(|b| (*b).clone())
    else {
        return BrushCastResult {
            cast: false,
            element: ElementType::Default,
            projectiles_spawned: 0,
            charge_remaining: 0.0,
            reason: "Caster has no ElementBrushComp".into(),
        };
    };

    if brush.dipped_element == ElementType::Default {
        return BrushCastResult {
            cast: false,
            element: ElementType::Default,
            projectiles_spawned: 0,
            charge_remaining: brush.charge,
            reason: "Brush is empty — dip an element first".into(),
        };
    }
    if brush.cooldown_remaining_sec > 0.0 {
        return BrushCastResult {
            cast: false,
            element: brush.dipped_element,
            projectiles_spawned: 0,
            charge_remaining: brush.charge,
            reason: "Brush cast on cooldown".into(),
        };
    }
    if brush.charge + 1e-4 < brush.cast_cost {
        return BrushCastResult {
            cast: false,
            element: brush.dipped_element,
            projectiles_spawned: 0,
            charge_remaining: brush.charge,
            reason: "Insufficient brush charge".into(),
        };
    }

    let forward = if dir.length_squared() > 1e-6 {
        dir.normalize()
    } else {
        Vec3::NEG_Z
    };
    let elem = brush.dipped_element;

    let remaining = if let Some(mut b) = world.get_comp_mut::<ElementBrushComp>(caster_id) {
        b.charge = (b.charge - b.cast_cost).max(0.0);
        b.cooldown_remaining_sec = b.cast_cooldown_sec.max(0.04);
        b.total_casts = b.total_casts.saturating_add(1);
        b.charge
    } else {
        0.0
    };

    if let Some(brush_now) = world
        .get_comp::<ElementBrushComp>(caster_id)
        .map(|b| (*b).clone())
    {
        if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(caster_id) {
            sync_brush_to_gas(&mut asc, &brush_now);
        }
    }

    let count = brush.projectile_count.clamp(1, 12);
    let spawned = spawn_element_projectile_burst(
        world,
        state,
        Some(caster_id),
        elem,
        origin,
        forward,
        brush.cast_speed.max(2.0),
        brush.cast_gravity.max(0.0),
        brush.projectile_radius.max(0.08),
        count,
        brush.projectile_spread_deg,
        if elem == ElementType::Wind {
            Some(forward)
        } else {
            None
        },
        false,
        out,
    );

    out.gas_cues.push(make_custom_element_cue(
        "Cue.Element.BrushCast",
        caster_id,
        Some(caster_id),
        origin.to_array(),
        remaining,
    ));
    out.vfx_cues.push(ElementalVfxCue {
        recipe: "element_cast".into(),
        pos: origin.to_array(),
        normal: forward.to_array(),
        scale: 0.55,
        color: elem.color_rgb(),
    });

    BrushCastResult {
        cast: true,
        element: elem,
        projectiles_spawned: spawned,
        charge_remaining: remaining,
        reason: format!("Cast {} ({} splat droplets)", elem.label_en(), spawned),
    }
}

/// Spawn a burst of elemental Gaussian splat projectiles (used by Brush Cast, Editor Test Sprayer,
/// and Wind `Diffuse` fire leaps).
#[allow(clippy::too_many_arguments)]
pub fn spawn_element_projectile_burst(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    caster_entity: Option<EntityId>,
    element: ElementType,
    origin: Vec3,
    forward: Vec3,
    speed: f32,
    gravity: f32,
    radius: f32,
    count: u8,
    spread_deg: f32,
    wind_dir: Option<Vec3>,
    is_diffuse_ember: bool,
    out: &mut ElementalStepOutput,
) -> u32 {
    if element == ElementType::Default {
        return 0;
    }
    let fwd = if forward.length_squared() > 1e-6 {
        forward.normalize()
    } else {
        Vec3::NEG_Z
    };
    let up_ref = if fwd.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
    let right = fwd.cross(up_ref).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();
    let spread_rad = spread_deg.to_radians();

    let mut spawned = 0u32;
    for i in 0..count {
        if state.projectiles.len() >= MAX_PROJECTILES {
            if let Some(old) = state.projectiles.first().cloned() {
                if let Some(vis) = old.visual_entity {
                    let _ = world.despawn(vis);
                    out.topology_changed = true;
                }
                state.projectiles.remove(0);
            }
        }

        let pid = state.alloc_proj_id();
        let (yaw_off, pitch_off, speed_mul) = if i == 0 {
            (0.0f32, 0.0f32, 1.0f32)
        } else {
            let fi = i as f32;
            let angle = fi * 2.399_963_2 + (pid as f32) * 0.37;
            let ring = ((fi / count.max(1) as f32).sqrt()).clamp(0.25, 1.0);
            (
                angle.cos() * spread_rad * ring,
                angle.sin() * spread_rad * ring * 0.72 + 0.03 * ring,
                0.90 + 0.22 * ((pid % 5) as f32 / 4.0),
            )
        };
        let launch_dir = (fwd + right * yaw_off + up * pitch_off).normalize_or_zero();
        let start_pos = origin + right * (yaw_off * 0.35) + up * (pitch_off * 0.35);

        let visual_entity = spawn_projectile_visual_entity(
            world,
            element,
            start_pos,
            (radius * if i == 0 { 0.72 } else { 0.56 }).clamp(0.08, 0.26),
            is_diffuse_ember,
        );
        out.topology_changed = true;

        state.projectiles.push(ElementProjectile {
            id: pid,
            element,
            caster_entity,
            visual_entity: Some(visual_entity),
            pos: start_pos,
            vel: launch_dir * (speed * speed_mul),
            gravity,
            radius,
            age: 0.0,
            max_lifetime: if is_diffuse_ember { 2.2 } else { 3.5 },
            wind_dir,
            is_diffuse_ember,
        });
        spawned += 1;
    }
    spawned
}

fn spawn_projectile_visual_entity(
    world: &mut GameWorld,
    element: ElementType,
    pos: Vec3,
    visual_radius: f32,
    is_ember: bool,
) -> EntityId {
    let footprint = match element {
        ElementType::Fire | ElementType::Lightning => FootprintShape::Star,
        ElementType::Ice => FootprintShape::Diamond,
        ElementType::Water | ElementType::Wind => FootprintShape::SoftGaussian,
        _ => FootprintShape::HardDisc,
    };
    let mut mat = PixelMaterialComp {
        color: element.color_rgb(),
        tint_override: true,
        emissive_color: element.color_f32(),
        emissive_intensity: if is_ember {
            1.45
        } else {
            element.default_emissive_intensity().max(0.45)
        },
        footprint,
        roughness: if matches!(element, ElementType::Water | ElementType::Ice) {
            0.18
        } else {
            0.62
        },
        ..Default::default()
    };
    if element == ElementType::Water || element == ElementType::Wind {
        mat.opacity = 0.85;
    }
    let bp = EntityBlueprint {
        name: format!(
            "__ElemSplat_{}",
            if is_ember { "Ember" } else { element.label_en() }
        ),
        active: true,
        tags: vec!["element_projectile".into(), "transient".into()],
        transform: transform_from_pos(pos),
        ..Default::default()
    }
    .with_comp(
        "sdf",
        &ProceduralSdfComp {
            shape: SdfShape::Sphere {
                radius: visual_radius,
            },
            res_override: Some(0.075),
            splat_scale: 1.05,
            ..Default::default()
        },
    )
    .with_comp("material", &mat);
    world.spawn_blueprint(bp)
}

/// Core elemental reaction entry point: applies `applied` element onto `target_id` at `hit_pos`,
/// executing the exact asymmetric ordered reaction matrix, dual-element priority, GAS synchronization,
/// and anti-infinite-loop guards.
pub fn apply_element_to_entity(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    target_id: EntityId,
    applied: ElementType,
    hit_pos: Option<Vec3>,
    source_id: Option<EntityId>,
    wind_dir_override: Option<Vec3>,
    out: &mut ElementalStepOutput,
) -> ReactionKind {
    if applied == ElementType::Default {
        return ReactionKind::None;
    }
    if !is_entity_active(world, target_id) {
        return ReactionKind::None;
    }

    let Some((owner_id, elem_snap)) = resolve_effective_elemental(world, target_id) else {
        return ReactionKind::None;
    };
    if elem_snap.consumed {
        return ReactionKind::None;
    }

    let wp = hit_pos.unwrap_or_else(|| entity_world_pos(world, owner_id));
    let local_pos = world_to_local(world, owner_id, wp);

    let mut resolved: Option<(ReactionSlot, ElementType, ReactionKind)> = None;
    for zone in &elem_snap.splat_zones {
        if zone.element != ElementType::Default
            && local_pos.distance(Vec3::from_array(zone.local_center)) <= zone.radius.max(0.01)
        {
            let r = resolve_reaction(zone.element, applied);
            if !r.is_none() {
                resolved = Some((ReactionSlot::SplatZone, zone.element, r));
                break;
            }
        }
    }

    if resolved.is_none() {
        resolved = resolve_dual_reaction(elem_snap.primary, elem_snap.secondary, applied);
    }

    if resolved.is_none() && applied == ElementType::Fire && elem_snap.combustible {
        resolved = Some((
            ReactionSlot::Primary,
            elem_snap.primary,
            ReactionKind::BurnLevel1,
        ));
    }

    let Some((slot, reacted_target_elem, reaction)) = resolved else {
        return ReactionKind::None;
    };

    let target_name = entity_display_name(world, owner_id);
    let mut detail = String::new();

    match reaction {
        ReactionKind::None => return ReactionKind::None,

        ReactionKind::Evaporate => {
            spawn_steam_cloud(world, state, wp + Vec3::new(0.0, 0.25, 0.0), out);
            detail = "Spawned Default steam cloud".into();
        }

        ReactionKind::Extinguish => {
            if reacted_target_elem == ElementType::Earth {
                detail = "Applied Fire smothered by Earth".into();
            } else {
                detail = extinguish_fire_on_entity(world, owner_id, slot, &elem_snap, out);
            }
        }

        ReactionKind::Conduct => {
            let count = run_conduct_chain(world, state, owner_id, source_id, wp, out);
            detail = format!("Conducted Lightning across {} connected object(s)", count);
        }

        ReactionKind::Flourish => {
            if reacted_target_elem == ElementType::Grass {
                let dur = elem_snap.flourish_duration_sec.max(1.0);
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
                    e.flourishing_remaining_sec = dur;
                }
                if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(owner_id) {
                    apply_gas_status_effect(&mut asc, build_flourish_effect(dur), source_id, owner_id);
                }
                refresh_entity_visual_and_gas(world, state, owner_id, out);
                detail = "Grass flourishing with sparkle glow".into();
            } else {
                let flourished = flourish_nearby_grass(world, state, wp, 2.4, source_id, out);
                let sprouted = try_spawn_sown_grass(
                    world,
                    state,
                    owner_id,
                    wp + Vec3::new(0.0, 0.12, 0.0),
                    true,
                    out,
                );
                detail = format!(
                    "Flourished {} grass + water sprout={}",
                    flourished, sprouted
                );
            }
        }

        ReactionKind::Sow => {
            let spawned = try_spawn_sown_grass(
                world,
                state,
                owner_id,
                wp + Vec3::new(0.0, 0.14, 0.0),
                false,
                out,
            );
            detail = if spawned {
                "Sowed new Light Grass sprout on Earth".into()
            } else {
                "Earth surface already reached sprout density cap".into()
            };
        }

        ReactionKind::Frost => {
            let dur = elem_snap.frost_duration_sec.max(1.0);
            if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
                e.secondary = Some(ElementType::Ice);
                e.secondary_remaining_sec = Some(dur);
            }
            if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(owner_id) {
                apply_gas_status_effect(&mut asc, build_frost_effect(dur), source_id, owner_id);
            }
            refresh_entity_visual_and_gas(world, state, owner_id, out);
            detail = format!("Surface frosted with Ice ({:.1}s)", dur);
        }

        ReactionKind::Liquefy => {
            if slot == ReactionSlot::Secondary {
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
                    e.secondary = None;
                    e.secondary_remaining_sec = None;
                }
                refresh_entity_visual_and_gas(world, state, owner_id, out);
                detail = "Melted surface Frost coating into water splash".into();
            } else if !elem_snap.solidified {
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
                    e.primary = ElementType::Water;
                    e.conductive = true;
                }
                refresh_entity_visual_and_gas(world, state, owner_id, out);
                detail = "Ice melted into Water".into();
            } else {
                spawn_temp_element_patch(world, state, ElementType::Water, wp, 8.0, out);
                detail = "Solidified Ice resisted melting (shed water splash)".into();
            }
        }

        ReactionKind::LiquefyAndExtinguish => {
            let ext_msg = extinguish_fire_on_entity(world, owner_id, slot, &elem_snap, out);
            let mut ice_msg = "Reacting Ice liquefied into Water puddle".to_string();
            let mut converted_source = false;
            if let Some(src) = source_id {
                let src_elem = world.get_comp::<ElementalComp>(src).map(|e| (*e).clone());
                if let Some(src_elem) = src_elem {
                    if src_elem.primary == ElementType::Ice && !src_elem.solidified {
                        if let Some(mut se) = world.get_comp_mut::<ElementalComp>(src) {
                            se.primary = ElementType::Water;
                            se.conductive = true;
                        }
                        refresh_entity_visual_and_gas(world, state, src, out);
                        converted_source = true;
                        ice_msg = "Source Ice object melted into Water".into();
                    }
                }
            }
            if !converted_source {
                spawn_temp_element_patch(
                    world,
                    state,
                    ElementType::Water,
                    wp + Vec3::new(0.0, 0.08, 0.0),
                    12.0,
                    out,
                );
            }
            detail = format!("{}; {}", ext_msg, ice_msg);
        }

        ReactionKind::Freeze => {
            let mut froze_source = false;
            if let Some(src) = source_id {
                let src_elem = world.get_comp::<ElementalComp>(src).map(|e| (*e).clone());
                if let Some(src_elem) = src_elem {
                    if src_elem.primary == ElementType::Water && !src_elem.solidified {
                        if let Some(mut se) = world.get_comp_mut::<ElementalComp>(src) {
                            se.primary = ElementType::Ice;
                            se.conductive = false;
                        }
                        refresh_entity_visual_and_gas(world, state, src, out);
                        froze_source = true;
                        detail = "Source Water entity froze into Ice".into();
                    }
                }
            }
            if !froze_source {
                spawn_temp_element_patch(
                    world,
                    state,
                    ElementType::Ice,
                    wp + Vec3::new(0.0, 0.10, 0.0),
                    16.0,
                    out,
                );
                detail = "Applied Water froze into Ice crystal patch".into();
            }
        }

        ReactionKind::Diffuse => {
            let wind_dir = resolve_diffuse_wind_dir(
                world,
                owner_id,
                source_id,
                wp,
                wind_dir_override,
                &elem_snap,
            );
            let leaped = run_fire_diffuse(world, state, owner_id, wp, wind_dir, out);
            detail = format!(
                "Fire diffused along ({:.2},{:.2},{:.2}), launched {} downwind leap ember(s)",
                wind_dir.x, wind_dir.y, wind_dir.z, leaped
            );
        }

        ReactionKind::Explode => {
            let consumed_count = run_elemental_explosion(
                world,
                state,
                owner_id,
                source_id,
                wp,
                elem_snap.explosion_radius.max(1.5),
                out,
            );
            detail = format!(
                "Exploded (r={:.1}m), consumed {} non-solidified elemental object(s)",
                elem_snap.explosion_radius.max(1.5),
                consumed_count
            );
        }

        ReactionKind::BurnLevel1 => {
            ignite_entity(world, state, owner_id, 1, source_id, out);
            detail = "Ignited at Burn Lv.1".into();
        }

        ReactionKind::BurnLevel2 => {
            ignite_entity(world, state, owner_id, 2, source_id, out);
            detail = "Intensified to Burn Lv.2".into();
        }
    }

    let rec = state.record_reaction(ReactionEventRecord {
        seq: 0,
        time_sec: state.sim_time_sec,
        target_entity: owner_id,
        target_name,
        source_entity: source_id,
        target_element: reacted_target_elem,
        applied_element: applied,
        slot,
        reaction,
        world_pos: wp.to_array(),
        target_solidified: elem_snap.solidified,
        detail,
    });
    out.reactions.push(rec);
    out.gas_cues
        .push(make_reaction_cue(reaction, owner_id, source_id, wp.to_array(), 1.0));
    out.gas_events.push(GameplayEvent {
        tag: GameplayTag::new("Event.Element.Reaction"),
        instigator: source_id.map(|s| s.0).unwrap_or(0),
        target: owner_id.0,
        magnitude: 1.0,
        payload: serde_json::json!({
            "reaction": reaction.as_str(),
            "target_element": reacted_target_elem.as_str(),
            "applied_element": applied.as_str(),
            "pos": wp.to_array(),
        }),
    });
    out.vfx_cues.push(ElementalVfxCue {
        recipe: format!("element_{}", reaction.as_str()),
        pos: wp.to_array(),
        normal: [0.0, 1.0, 0.0],
        scale: if reaction == ReactionKind::Explode {
            2.2
        } else if reaction == ReactionKind::BurnLevel2 || reaction == ReactionKind::Diffuse {
            1.4
        } else {
            0.95
        },
        color: reaction.color_rgb(),
    });

    reaction
}

fn extinguish_fire_on_entity(
    world: &mut GameWorld,
    owner_id: EntityId,
    slot: ReactionSlot,
    snap: &ElementalComp,
    out: &mut ElementalStepOutput,
) -> String {
    if slot == ReactionSlot::Secondary {
        if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
            e.secondary = None;
            e.secondary_remaining_sec = None;
            e.burn_level = 0;
            e.burn_remaining_sec = 0.0;
        }
        if let Some(e) = world.get_comp::<ElementalComp>(owner_id).map(|v| (*v).clone()) {
            if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(owner_id) {
                sync_elemental_to_gas(&mut asc, &e);
            }
        }
        out.dirty_visual_entities.push(owner_id);
        "Extinguished secondary Fire coating".into()
    } else if !snap.solidified {
        if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
            e.burn_level = 0;
            e.burn_remaining_sec = 0.0;
            e.consumed = true;
        }
        set_entity_active(world, owner_id, false);
        out.topology_changed = true;
        "Extinguished and consumed non-solidified Fire".into()
    } else {
        if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
            e.suppressed_remaining_sec = 2.5;
            e.burn_level = 1;
        }
        out.dirty_visual_entities.push(owner_id);
        "Solidified Fire suppressed temporarily (cannot be destroyed)".into()
    }
}

fn ignite_entity(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    owner_id: EntityId,
    level: u8,
    source_id: Option<EntityId>,
    out: &mut ElementalStepOutput,
) {
    let clamped = level.clamp(1, 2);
    let dur = if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
        e.suppressed_remaining_sec = 0.0;
        e.burn_level = e.burn_level.max(clamped);
        if e.primary != ElementType::Fire {
            e.secondary = Some(ElementType::Fire);
            e.secondary_remaining_sec = None;
        }
        if e.burn_remaining_sec <= 0.0 {
            e.burn_remaining_sec = e.burn_duration_sec.max(1.0);
        }
        e.burn_duration_sec.max(1.0)
    } else {
        6.0
    };

    if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(owner_id) {
        apply_gas_status_effect(&mut asc, build_burn_effect(clamped, dur), source_id, owner_id);
    }
    refresh_entity_visual_and_gas(world, state, owner_id, out);
}

fn run_conduct_chain(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    start_id: EntityId,
    source_id: Option<EntityId>,
    _hit_pos: Vec3,
    out: &mut ElementalStepOutput,
) -> usize {
    if state.conduct_cooldowns.get(&start_id).copied().unwrap_or(0.0) > 0.0 {
        return 0;
    }

    let mut conductive_nodes: Vec<(EntityId, Vec3, f32, f32)> = Vec::new();
    let mut active_fires: Vec<(EntityId, Vec3)> = Vec::new();
    for &id in world.entity_ids() {
        if !is_entity_active(world, id) {
            continue;
        }
        if let Some(e) = world.get_comp::<ElementalComp>(id) {
            let pos = entity_world_pos(world, id);
            if e.is_currently_conductive() || id == start_id {
                conductive_nodes.push((
                    id,
                    pos,
                    e.conduct_radius.max(0.8),
                    e.conduct_duration_sec.max(0.8),
                ));
            }
            if e.is_actively_burning() {
                active_fires.push((id, pos));
            }
        }
    }

    let mut visited: HashSet<EntityId> = HashSet::new();
    let mut queue: VecDeque<(EntityId, u32)> = VecDeque::new();
    let mut conducted_list: Vec<(EntityId, Vec3, f32)> = Vec::new();
    visited.insert(start_id);
    queue.push_back((start_id, 0));

    while let Some((cur_id, hop)) = queue.pop_front() {
        if conducted_list.len() >= MAX_CONDUCT_NODES {
            break;
        }
        let Some(&(_, cur_pos, cur_radius, cur_dur)) =
            conductive_nodes.iter().find(|n| n.0 == cur_id)
        else {
            continue;
        };

        let should_apply =
            state.conduct_cooldowns.get(&cur_id).copied().unwrap_or(0.0) <= 0.0 || cur_id == start_id;
        if should_apply {
            state.conduct_cooldowns.insert(cur_id, CONDUCT_COOLDOWN_SEC);
            if let Some(mut e) = world.get_comp_mut::<ElementalComp>(cur_id) {
                if e.primary != ElementType::Lightning {
                    e.secondary = Some(ElementType::Lightning);
                    e.secondary_remaining_sec = Some(cur_dur);
                }
            }
            if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(cur_id) {
                apply_gas_status_effect(&mut asc, build_conduct_effect(cur_dur), source_id, cur_id);
            }
            refresh_entity_visual_and_gas(world, state, cur_id, out);
            conducted_list.push((cur_id, cur_pos, cur_radius));
        }

        if hop >= MAX_CONDUCT_HOPS {
            continue;
        }

        for &(nid, npos, nrad, _) in &conductive_nodes {
            if visited.contains(&nid) {
                continue;
            }
            let link_dist = cur_radius.max(nrad);
            if cur_pos.distance(npos) <= link_dist {
                visited.insert(nid);
                queue.push_back((nid, hop + 1));
            }
        }
    }

    let mut fire_detonations: Vec<(EntityId, Vec3)> = Vec::new();
    for &(cid, cpos, crad) in &conducted_list {
        for &(fid, fpos) in &active_fires {
            if fid == cid {
                continue;
            }
            if cpos.distance(fpos) <= crad * 0.92
                && state.explosion_cooldowns.get(&fid).copied().unwrap_or(0.0) <= 0.0
            {
                fire_detonations.push((fid, fpos));
            }
        }
    }
    for (fid, fpos) in fire_detonations {
        apply_element_to_entity(
            world,
            state,
            fid,
            ElementType::Lightning,
            Some(fpos),
            Some(start_id),
            None,
            out,
        );
    }

    conducted_list.len()
}

fn flourish_nearby_grass(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    center: Vec3,
    radius: f32,
    source_id: Option<EntityId>,
    out: &mut ElementalStepOutput,
) -> usize {
    let targets: Vec<(EntityId, f32)> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|id| is_entity_active(world, *id))
        .filter_map(|id| {
            let e = world.get_comp::<ElementalComp>(id)?;
            if e.primary == ElementType::Grass
                && entity_world_pos(world, id).distance(center) <= radius
            {
                Some((id, e.flourish_duration_sec.max(1.0)))
            } else {
                None
            }
        })
        .collect();

    let count = targets.len();
    for (id, dur) in targets {
        if let Some(mut e) = world.get_comp_mut::<ElementalComp>(id) {
            e.flourishing_remaining_sec = dur;
        }
        if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(id) {
            apply_gas_status_effect(&mut asc, build_flourish_effect(dur), source_id, id);
        }
        refresh_entity_visual_and_gas(world, state, id, out);
    }
    count
}

fn try_spawn_sown_grass(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    earth_id: EntityId,
    pos: Vec3,
    flourishing: bool,
    out: &mut ElementalStepOutput,
) -> bool {
    let (sown_count, max_sown) = world
        .get_comp::<ElementalComp>(earth_id)
        .map(|e| (e.sown_count, e.max_sown_sprouts))
        .unwrap_or((0, 12));
    if sown_count >= max_sown {
        return false;
    }

    let existing = state.sown_positions.entry(earth_id).or_default();
    if existing.iter().any(|p| p.distance(pos) < MIN_SOW_SPACING) {
        return false;
    }
    existing.push(pos);

    if let Some(mut e) = world.get_comp_mut::<ElementalComp>(earth_id) {
        e.sown_count = e.sown_count.saturating_add(1);
    }

    let mut grass_comp = ElementalComp::preset(ElementType::Grass);
    grass_comp.weight = WeightClass::Light;
    grass_comp.combustible = true;
    grass_comp.solidified = false;
    if flourishing {
        grass_comp.flourishing_remaining_sec = grass_comp.flourish_duration_sec;
    }

    let mat = PixelMaterialComp {
        color: if flourishing {
            [132, 246, 114]
        } else {
            ElementType::Grass.color_rgb()
        },
        tint_override: true,
        emissive_color: if flourishing {
            [0.45, 1.0, 0.35]
        } else {
            [0.08, 0.25, 0.06]
        },
        emissive_intensity: if flourishing { 0.85 } else { 0.08 },
        footprint: FootprintShape::HardDisc,
        ..Default::default()
    };

    let bp = EntityBlueprint {
        name: format!("SownGrass_{}_{}", earth_id.0, sown_count + 1),
        active: true,
        tags: vec!["element_sown_grass".into()],
        transform: transform_from_pos(pos),
        ..Default::default()
    }
    .with_comp(
        "sdf",
        &ProceduralSdfComp {
            shape: SdfShape::Cone {
                radius: 0.22,
                height: 0.42,
            },
            res_override: Some(0.07),
            ..Default::default()
        },
    )
    .with_comp("material", &mat)
    .with_comp("elemental", &grass_comp)
    .with_comp("ability_system", &AbilitySystemComp::default());

    let new_id = world.spawn_blueprint(bp);
    if let Some(tr) = world.get_comp::<Transform>(new_id) {
        state
            .wind_rest_poses
            .insert(new_id, capture_wind_rest(new_id, &tr));
    }
    state
        .base_material_cache
        .insert(new_id, (mat.color, mat.emissive_color, mat.emissive_intensity));
    if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(new_id) {
        sync_elemental_to_gas(&mut asc, &grass_comp);
    }
    out.topology_changed = true;
    true
}

fn spawn_steam_cloud(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    pos: Vec3,
    out: &mut ElementalStepOutput,
) {
    enforce_temp_spawn_cap(world, state, out);
    let mut comp = ElementalComp::preset(ElementType::Default);
    comp.weight = WeightClass::Light;
    comp.wind_drift_speed = 1.1;
    let mat = PixelMaterialComp {
        color: [232, 240, 248],
        opacity: 0.62,
        tint_override: true,
        emissive_color: [0.85, 0.90, 0.95],
        emissive_intensity: 0.12,
        footprint: FootprintShape::SoftGaussian,
        ..Default::default()
    };
    let bp = EntityBlueprint {
        name: "__SteamCloud".into(),
        active: true,
        tags: vec!["element_steam".into(), "transient".into()],
        transform: transform_from_pos(pos),
        ..Default::default()
    }
    .with_comp(
        "sdf",
        &ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.42 },
            res_override: Some(0.11),
            splat_scale: 1.25,
            ..Default::default()
        },
    )
    .with_comp("material", &mat)
    .with_comp("elemental", &comp);

    let id = world.spawn_blueprint(bp);
    state.temp_spawns.push(TempSpawnEntry {
        entity: id,
        remaining_sec: 4.2,
        rise_speed: 0.72,
    });
    out.topology_changed = true;
}

fn spawn_temp_element_patch(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    element: ElementType,
    pos: Vec3,
    lifetime_sec: f32,
    out: &mut ElementalStepOutput,
) {
    enforce_temp_spawn_cap(world, state, out);
    let comp = ElementalComp::preset(element);
    let mat = PixelMaterialComp {
        color: element.color_rgb(),
        opacity: if element == ElementType::Water { 0.82 } else { 0.96 },
        roughness: 0.16,
        tint_override: true,
        emissive_color: element.color_f32(),
        emissive_intensity: element.default_emissive_intensity(),
        footprint: if element == ElementType::Ice {
            FootprintShape::Diamond
        } else {
            FootprintShape::SoftGaussian
        },
        ..Default::default()
    };
    let shape = if element == ElementType::Water {
        SdfShape::Cylinder {
            radius: 0.46,
            half_height: 0.06,
        }
    } else {
        SdfShape::RoundBox {
            half_extents: [0.30, 0.14, 0.30],
            radius: 0.05,
        }
    };
    let bp = EntityBlueprint {
        name: format!("__ElemPatch_{}", element.label_en()),
        active: true,
        tags: vec!["element_patch".into(), "transient".into()],
        transform: transform_from_pos(pos),
        ..Default::default()
    }
    .with_comp(
        "sdf",
        &ProceduralSdfComp {
            shape,
            res_override: Some(0.085),
            ..Default::default()
        },
    )
    .with_comp("material", &mat)
    .with_comp("elemental", &comp);

    let id = world.spawn_blueprint(bp);
    state
        .base_material_cache
        .insert(id, (mat.color, mat.emissive_color, mat.emissive_intensity));
    state.temp_spawns.push(TempSpawnEntry {
        entity: id,
        remaining_sec: lifetime_sec,
        rise_speed: 0.0,
    });
    out.topology_changed = true;
}

fn enforce_temp_spawn_cap(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    out: &mut ElementalStepOutput,
) {
    while state.temp_spawns.len() >= MAX_TEMP_SPAWNS {
        let old = state.temp_spawns.remove(0);
        let _ = world.despawn(old.entity);
        out.topology_changed = true;
    }
}

fn resolve_diffuse_wind_dir(
    world: &GameWorld,
    owner_id: EntityId,
    source_id: Option<EntityId>,
    pos: Vec3,
    override_dir: Option<Vec3>,
    owner_snap: &ElementalComp,
) -> Vec3 {
    if let Some(d) = override_dir {
        if d.length_squared() > 1e-6 {
            return d.normalize();
        }
    }
    if owner_snap.is_wind_source() {
        return owner_snap.normalized_wind_dir();
    }
    if let Some(src) = source_id {
        if let Some(se) = world.get_comp::<ElementalComp>(src) {
            if se.is_wind_source() {
                return se.normalized_wind_dir();
            }
        }
    }
    let mut best_dir = None;
    let mut best_dist = f32::MAX;
    for &id in world.entity_ids() {
        if id == owner_id || !is_entity_active(world, id) {
            continue;
        }
        if let Some(e) = world.get_comp::<ElementalComp>(id) {
            if e.is_wind_source() {
                let d = entity_world_pos(world, id).distance(pos);
                if d <= e.wind_radius && d < best_dist {
                    best_dist = d;
                    best_dir = Some(e.normalized_wind_dir());
                }
            }
        }
    }
    best_dir.unwrap_or(Vec3::X)
}

fn run_fire_diffuse(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    origin_id: EntityId,
    origin_pos: Vec3,
    wind_dir: Vec3,
    out: &mut ElementalStepOutput,
) -> u32 {
    if state.diffuse_cooldowns.get(&origin_id).copied().unwrap_or(0.0) > 0.0 {
        return 0;
    }
    state.diffuse_cooldowns.insert(origin_id, DIFFUSE_COOLDOWN_SEC);

    let dir = if wind_dir.length_squared() > 1e-6 {
        wind_dir.normalize()
    } else {
        Vec3::X
    };
    let leap_range = 7.5;

    let candidates: Vec<(EntityId, Vec3, bool, bool)> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|id| *id != origin_id && is_entity_active(world, *id))
        .filter_map(|id| {
            let e = world.get_comp::<ElementalComp>(id)?;
            Some((
                id,
                entity_world_pos(world, id),
                e.combustible,
                e.is_actively_burning(),
            ))
        })
        .collect();

    let mut direct_ignites = Vec::new();
    let mut downwind_targets = Vec::new();
    for (id, pos, combustible, burning) in candidates {
        let delta = pos - origin_pos;
        let dist = delta.length();
        if dist < 1e-4 || dist > leap_range {
            continue;
        }
        let align = delta.normalize().dot(dir);
        if combustible && !burning {
            if dist <= 2.8 {
                direct_ignites.push((id, pos));
            } else if align > 0.35 {
                downwind_targets.push((id, pos, dist));
            }
        }
    }

    for (tid, tpos) in direct_ignites {
        apply_element_to_entity(
            world,
            state,
            tid,
            ElementType::Fire,
            Some(tpos),
            Some(origin_id),
            Some(dir),
            out,
        );
    }

    let mut embers_launched = 0u32;
    downwind_targets.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    for (_tid, tpos, dist) in downwind_targets.into_iter().take(3) {
        let aim = ((tpos - origin_pos) + Vec3::new(0.0, (dist * 0.24).clamp(0.4, 2.2), 0.0))
            .normalize_or_zero();
        embers_launched += spawn_element_projectile_burst(
            world,
            state,
            Some(origin_id),
            ElementType::Fire,
            origin_pos + Vec3::new(0.0, 0.35, 0.0),
            aim,
            (dist * 1.65).clamp(6.5, 13.5),
            6.5,
            0.28,
            1,
            2.0,
            Some(dir),
            true,
            out,
        );
    }
    if embers_launched == 0 {
        let arc_dir = (dir + Vec3::new(0.0, 0.28, 0.0)).normalize_or_zero();
        embers_launched += spawn_element_projectile_burst(
            world,
            state,
            Some(origin_id),
            ElementType::Fire,
            origin_pos + Vec3::new(0.0, 0.35, 0.0),
            arc_dir,
            9.5,
            6.5,
            0.24,
            3,
            9.0,
            Some(dir),
            true,
            out,
        );
    }

    embers_launched
}

fn run_elemental_explosion(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    center_id: EntityId,
    source_id: Option<EntityId>,
    center: Vec3,
    radius: f32,
    out: &mut ElementalStepOutput,
) -> usize {
    if state.explosion_cooldowns.get(&center_id).copied().unwrap_or(0.0) > 0.0 {
        return 0;
    }
    state
        .explosion_cooldowns
        .insert(center_id, EXPLOSION_COOLDOWN_SEC);

    out.blast_impulses.push(ElementalBlastImpulse {
        center: center.to_array(),
        radius,
        strength: 12.0,
    });

    let affected: Vec<(EntityId, ElementalComp, Vec3)> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|id| is_entity_active(world, *id))
        .filter_map(|id| {
            let e = world.get_comp::<ElementalComp>(id)?;
            let pos = entity_world_pos(world, id);
            if pos.distance(center) <= radius {
                Some((id, (*e).clone(), pos))
            } else {
                None
            }
        })
        .collect();

    let mut consumed_count = 0usize;
    for (id, snap, pos) in affected {
        state.explosion_cooldowns.insert(id, EXPLOSION_COOLDOWN_SEC);

        if snap.solidified {
            if snap.secondary.is_some() && snap.secondary_remaining_sec.is_some() {
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(id) {
                    e.secondary = None;
                    e.secondary_remaining_sec = None;
                }
                refresh_entity_visual_and_gas(world, state, id, out);
            }
            continue;
        }

        if snap.primary != ElementType::Default || snap.secondary.is_some() {
            if let Some(mut e) = world.get_comp_mut::<ElementalComp>(id) {
                e.consumed = true;
                e.burn_level = 0;
                e.secondary = None;
                e.secondary_remaining_sec = None;
            }
            set_entity_active(world, id, false);
            consumed_count += 1;
            out.topology_changed = true;
        }

        if world.get_comp::<AbilitySystemComp>(id).is_some() {
            out.gas_events.push(GameplayEvent {
                tag: GameplayTag::new("Event.Element.ExplosionHit"),
                instigator: source_id.map(|s| s.0).unwrap_or(center_id.0),
                target: id.0,
                magnitude: 1.0 - (pos.distance(center) / radius).clamp(0.0, 1.0),
                payload: serde_json::json!({ "center": center.to_array(), "radius": radius }),
            });
        }
    }

    consumed_count
}

/// Synchronize live visual tint/emissive on `PixelMaterialComp` (zero-rebake via `tint_override = true`)
/// and live GAS tags/attributes on `AbilitySystemComp`.
pub fn refresh_entity_visual_and_gas(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    id: EntityId,
    out: &mut ElementalStepOutput,
) {
    let Some(elem) = world.get_comp::<ElementalComp>(id).map(|e| (*e).clone()) else {
        return;
    };

    if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(id) {
        sync_elemental_to_gas(&mut asc, &elem);
    }

    if !elem.sync_material_visuals {
        return;
    }

    let base_entry = state.base_material_cache.get(&id).copied();
    if let Some(mut mat) = world.get_comp_mut::<PixelMaterialComp>(id) {
        let base_color = if elem.primary != ElementType::Default {
            elem.primary.color_rgb()
        } else {
            base_entry.map(|b| b.0).unwrap_or(mat.color)
        };
        let mut color = base_color;
        let mut emissive_color = elem.primary.color_f32();
        let mut emissive_intensity = elem.primary.default_emissive_intensity();

        if elem.suppressed_remaining_sec > 0.0 {
            color = lerp_rgb(color, [90, 82, 86], 0.55);
            emissive_intensity *= 0.15;
        } else if elem.effective_burn_level() >= 2 {
            color = lerp_rgb(color, [255, 132, 42], 0.65);
            emissive_color = [1.0, 0.45, 0.12];
            emissive_intensity = 1.65;
        } else if elem.effective_burn_level() == 1 {
            color = lerp_rgb(color, [255, 96, 36], 0.45);
            emissive_color = [1.0, 0.36, 0.08];
            emissive_intensity = 1.05;
        } else if elem.secondary == Some(ElementType::Lightning) {
            color = lerp_rgb(color, ElementType::Lightning.color_rgb(), 0.48);
            emissive_color = ElementType::Lightning.color_f32();
            emissive_intensity = 1.15;
        } else if elem.secondary == Some(ElementType::Ice) {
            color = lerp_rgb(color, ElementType::Ice.color_rgb(), 0.58);
            emissive_color = ElementType::Ice.color_f32();
            emissive_intensity = 0.32;
        } else if elem.flourishing_remaining_sec > 0.0 {
            let pulse = 0.55 + 0.45 * (state.sim_time_sec * 6.5).sin().abs();
            color = lerp_rgb(color, [172, 255, 132], 0.45);
            emissive_color = [0.62, 1.0, 0.44];
            emissive_intensity = 0.65 + 0.55 * pulse;
        } else if let Some((bc, be, bi)) = base_entry {
            if elem.primary == ElementType::Default {
                color = bc;
                emissive_color = be;
                emissive_intensity = bi;
            }
        }

        if mat.color != color
            || (mat.emissive_intensity - emissive_intensity).abs() > 0.02
            || !mat.tint_override
        {
            mat.color = color;
            mat.tint_override = true;
            mat.emissive_color = emissive_color;
            mat.emissive_intensity = emissive_intensity;
            out.dirty_visual_entities.push(id);
        }
    }
}

fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round() as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round() as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round() as u8,
    ]
}

/// Advance the entire Elemental Reaction & Brush simulation by `dt` seconds.
pub fn step_elemental_world<F>(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    dt: f32,
    global_wind: Vec3,
    mut raycast_fn: F,
) -> ElementalStepOutput
where
    F: FnMut(&GameWorld, Vec3, Vec3, f32, Option<EntityId>) -> Option<ElementalRayHit>,
{
    let mut out = ElementalStepOutput::default();
    if dt <= 0.0 || !dt.is_finite() {
        return out;
    }
    let dt = dt.min(0.1);
    state.sim_time_sec += dt;

    decay_cooldown_map(&mut state.conduct_cooldowns, dt);
    decay_cooldown_map(&mut state.explosion_cooldowns, dt);
    decay_cooldown_map(&mut state.diffuse_cooldowns, dt);

    let brush_ids: Vec<EntityId> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|id| world.get_comp::<ElementBrushComp>(*id).is_some())
        .collect();
    for id in brush_ids {
        if let Some(mut b) = world.get_comp_mut::<ElementBrushComp>(id) {
            if b.cooldown_remaining_sec > 0.0 {
                b.cooldown_remaining_sec = (b.cooldown_remaining_sec - dt).max(0.0);
            }
        }
    }

    let mut wind_sources: Vec<(EntityId, Vec3, Vec3, f32, f32)> = Vec::new();
    for &id in world.entity_ids() {
        if !is_entity_active(world, id) {
            continue;
        }
        if let Some(e) = world.get_comp::<ElementalComp>(id) {
            if e.is_wind_source() {
                wind_sources.push((
                    id,
                    entity_world_pos(world, id),
                    e.normalized_wind_dir(),
                    e.wind_strength.max(0.1),
                    e.wind_radius.max(0.5),
                ));
            }
        }
    }

    let mut surviving_projectiles = Vec::with_capacity(state.projectiles.len());
    let mut pending_hits: Vec<(EntityId, ElementType, Vec3, Option<EntityId>, Option<Vec3>)> =
        Vec::new();
    let projectiles_taken = std::mem::take(&mut state.projectiles);

    for mut p in projectiles_taken {
        p.age += dt;
        if p.age >= p.max_lifetime {
            if let Some(vis) = p.visual_entity {
                let _ = world.despawn(vis);
                out.topology_changed = true;
            }
            continue;
        }

        let local_wind = sample_wind_at(p.pos, &wind_sources, global_wind);
        if local_wind.length_squared() > 1e-4 {
            p.vel += local_wind * (dt * 1.4);
        }
        p.vel.y -= p.gravity * dt;
        let next_pos = p.pos + p.vel * dt;
        let seg = next_pos - p.pos;
        let seg_len = seg.length();

        let mut hit_target: Option<(EntityId, Vec3)> = None;
        if seg_len > 1e-5 {
            let seg_dir = seg / seg_len;
            if let Some(hit) =
                raycast_fn(world, p.pos, seg_dir, seg_len + p.radius * 0.5, p.caster_entity)
            {
                if Some(hit.entity) != p.visual_entity && Some(hit.entity) != p.caster_entity {
                    hit_target = Some((hit.entity, hit.point));
                }
            }
        }

        if hit_target.is_none() {
            for &id in world.entity_ids() {
                if Some(id) == p.caster_entity
                    || Some(id) == p.visual_entity
                    || !is_entity_active(world, id)
                {
                    continue;
                }
                if world.get_comp::<ElementalComp>(id).is_some() {
                    let epos = entity_world_pos(world, id);
                    if epos.distance(next_pos) <= p.radius + 0.42 {
                        hit_target = Some((id, next_pos));
                        break;
                    }
                }
            }
        }

        if let Some((hit_id, hit_pos)) = hit_target {
            if let Some(vis) = p.visual_entity {
                let _ = world.despawn(vis);
                out.topology_changed = true;
            }
            pending_hits.push((hit_id, p.element, hit_pos, p.caster_entity, p.wind_dir));
        } else {
            p.pos = next_pos;
            if let Some(vis) = p.visual_entity {
                if let Some(mut tr) = world.get_comp_mut::<Transform>(vis) {
                    tr.pos = p.pos.to_array();
                    out.dirty_visual_entities.push(vis);
                }
            }
            surviving_projectiles.push(p);
        }
    }
    state.projectiles = surviving_projectiles;

    for (hit_id, elem, hit_pos, caster, wind_dir) in pending_hits {
        apply_element_to_entity(
            world,
            state,
            hit_id,
            elem,
            Some(hit_pos),
            caster,
            wind_dir,
            &mut out,
        );
    }

    let elem_ids: Vec<EntityId> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|id| is_entity_active(world, *id) && world.get_comp::<ElementalComp>(*id).is_some())
        .collect();

    let mut burn_spread_events: Vec<(EntityId, Vec3, u8, f32)> = Vec::new();
    let mut burn_diffuse_events: Vec<(EntityId, Vec3, Vec3)> = Vec::new();
    let mut visual_refresh_ids: Vec<EntityId> = Vec::new();

    for id in &elem_ids {
        let mut needs_refresh = false;
        let mut burned_out = false;
        let mut trigger_spread: Option<(u8, f32)> = None;

        if let Some(mut e) = world.get_comp_mut::<ElementalComp>(*id) {
            if e.suppressed_remaining_sec > 0.0 {
                e.suppressed_remaining_sec = (e.suppressed_remaining_sec - dt).max(0.0);
                if e.suppressed_remaining_sec <= 0.0 {
                    needs_refresh = true;
                }
            }

            if let Some(rem) = e.secondary_remaining_sec.as_mut() {
                *rem -= dt;
                if *rem <= 0.0 {
                    e.secondary = None;
                    e.secondary_remaining_sec = None;
                    needs_refresh = true;
                }
            }

            if e.flourishing_remaining_sec > 0.0 {
                e.flourishing_remaining_sec = (e.flourishing_remaining_sec - dt).max(0.0);
                needs_refresh = true;
            }

            let burn_lvl = e.effective_burn_level();
            if burn_lvl > 0 {
                let speed_mul = if burn_lvl >= 2 { 1.8 } else { 1.0 };
                let should_consume =
                    !e.solidified && (e.primary != ElementType::Fire || e.fire_self_consumes);
                if should_consume {
                    e.burn_remaining_sec -= dt * speed_mul;
                    if e.burn_remaining_sec <= 0.0 {
                        e.consumed = true;
                        e.burn_level = 0;
                        e.secondary = None;
                        burned_out = true;
                    }
                }

                if !burned_out {
                    e.spread_cooldown_sec -= dt;
                    if e.spread_cooldown_sec <= 0.0 {
                        e.spread_cooldown_sec = if burn_lvl >= 2 { 0.38 } else { 0.72 };
                        let r = e.fire_spread_radius.max(0.8)
                            * if burn_lvl >= 2 { 1.55 } else { 1.0 };
                        trigger_spread = Some((burn_lvl, r));
                    }
                }
            }
        }

        if burned_out {
            let wp = entity_world_pos(world, *id).to_array();
            set_entity_active(world, *id, false);
            out.topology_changed = true;
            out.gas_cues.push(make_custom_element_cue(
                "Cue.Element.BurnConsumed",
                *id,
                None,
                wp,
                1.0,
            ));
            out.vfx_cues.push(ElementalVfxCue {
                recipe: "element_burn_ash".into(),
                pos: wp,
                normal: [0.0, 1.0, 0.0],
                scale: 0.9,
                color: [96, 84, 78],
            });
            continue;
        }

        if let Some((lvl, radius)) = trigger_spread {
            let pos = entity_world_pos(world, *id);
            burn_spread_events.push((*id, pos, lvl, radius));

            let wind_vec = sample_wind_at(pos, &wind_sources, Vec3::ZERO);
            if wind_vec.length_squared() > 0.04 {
                burn_diffuse_events.push((*id, pos, wind_vec.normalize()));
            }
        }

        if needs_refresh {
            visual_refresh_ids.push(*id);
        }
    }

    for (src_id, src_pos, lvl, radius) in burn_spread_events {
        let targets: Vec<(EntityId, Vec3)> = elem_ids
            .iter()
            .copied()
            .filter(|tid| *tid != src_id && is_entity_active(world, *tid))
            .filter_map(|tid| {
                let e = world.get_comp::<ElementalComp>(tid)?;
                if e.combustible && !e.is_actively_burning() {
                    let pos = entity_world_pos(world, tid);
                    if pos.distance(src_pos) <= radius {
                        return Some((tid, pos));
                    }
                }
                None
            })
            .collect();

        for (tid, tpos) in targets {
            apply_element_to_entity(
                world,
                state,
                tid,
                ElementType::Fire,
                Some(tpos),
                Some(src_id),
                None,
                &mut out,
            );
            if lvl >= 2 {
                ignite_entity(world, state, tid, 2, Some(src_id), &mut out);
            }
        }
    }

    for (src_id, src_pos, wind_dir) in burn_diffuse_events {
        run_fire_diffuse(world, state, src_id, src_pos, wind_dir, &mut out);
    }

    for id in visual_refresh_ids {
        refresh_entity_visual_and_gas(world, state, id, &mut out);
    }

    let mut kept_temps = Vec::with_capacity(state.temp_spawns.len());
    for mut t in std::mem::take(&mut state.temp_spawns) {
        t.remaining_sec -= dt;
        if t.remaining_sec <= 0.0 || !is_entity_active(world, t.entity) {
            let _ = world.despawn(t.entity);
            out.topology_changed = true;
            continue;
        }
        if t.rise_speed.abs() > 1e-4 {
            let pos = entity_world_pos(world, t.entity);
            let wind = sample_wind_at(pos, &wind_sources, global_wind);
            if let Some(mut tr) = world.get_comp_mut::<Transform>(t.entity) {
                let mut cur = Vec3::from_array(tr.pos);
                cur.y += t.rise_speed * dt;
                cur += wind * (dt * 0.45);
                tr.pos = cur.to_array();
                let grow = (1.0 + dt * 0.22).min(1.08);
                tr.scale = [
                    tr.scale[0] * grow,
                    tr.scale[1] * grow,
                    tr.scale[2] * grow,
                ];
                out.dirty_visual_entities.push(t.entity);
            }
        }
        kept_temps.push(t);
    }
    state.temp_spawns = kept_temps;

    apply_wind_procedural_animation(world, state, &wind_sources, global_wind, dt, &mut out);
    world.rebuild_children_and_transforms();

    out
}

fn decay_cooldown_map(map: &mut HashMap<EntityId, f32>, dt: f32) {
    map.retain(|_, v| {
        *v -= dt;
        *v > 0.0
    });
}

fn sample_wind_at(
    pos: Vec3,
    wind_sources: &[(EntityId, Vec3, Vec3, f32, f32)],
    global_wind: Vec3,
) -> Vec3 {
    let mut accum = global_wind;
    for &(_, spos, sdir, strength, radius) in wind_sources {
        let dist = pos.distance(spos);
        if dist <= radius {
            let falloff = (1.0 - dist / radius).clamp(0.0, 1.0);
            let smooth = falloff * falloff * (3.0 - 2.0 * falloff);
            accum += sdir * (strength * smooth);
        }
    }
    accum
}

fn apply_wind_procedural_animation(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    wind_sources: &[(EntityId, Vec3, Vec3, f32, f32)],
    global_wind: Vec3,
    dt: f32,
    out: &mut ElementalStepOutput,
) {
    let light_entities: Vec<(EntityId, f32, bool)> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|id| is_entity_active(world, *id))
        .filter_map(|id| {
            let e = world.get_comp::<ElementalComp>(id)?;
            if e.weight == WeightClass::Light && !e.is_wind_source() {
                Some((id, e.wind_drift_speed, e.solidified))
            } else {
                None
            }
        })
        .collect();

    let t = state.sim_time_sec;
    for (id, drift_speed, solidified) in light_entities {
        if !state.wind_rest_poses.contains_key(&id) {
            if let Some(tr) = world.get_comp::<Transform>(id) {
                state.wind_rest_poses.insert(id, capture_wind_rest(id, &tr));
            }
        }
        let Some(rest) = state.wind_rest_poses.get(&id).copied() else {
            continue;
        };

        let pos = entity_world_pos(world, id);
        let wind = sample_wind_at(pos, wind_sources, global_wind);
        let speed = wind.length();

        if let Some(mut tr) = world.get_comp_mut::<Transform>(id) {
            if speed > 0.05 {
                let dir = wind / speed;
                let lean_axis = Vec3::Y.cross(dir).normalize_or_zero();
                let gust = 0.65
                    + 0.35 * (t * (2.6 + speed * 0.7) + rest.phase_seed).sin()
                    + 0.18 * (t * (5.9 + speed * 1.1) + rest.phase_seed * 1.7).sin();
                let max_angle = (speed * 0.22).clamp(0.06, 0.52);
                let angle = max_angle * gust;
                let sway_rot = if lean_axis.length_squared() > 1e-4 {
                    Quat::from_axis_angle(lean_axis, angle)
                } else {
                    Quat::IDENTITY
                };
                let perp = Vec3::new(-dir.z, 0.0, dir.x).normalize_or_zero();
                let flutter = (t * 6.8 + rest.phase_seed).sin() * (speed * 0.025).min(0.06);

                tr.rot_deg = quat_to_transform_rot_deg(sway_rot * rest.rot_quat);
                if drift_speed > 0.0 && !solidified {
                    let next = Vec3::from_array(tr.pos) + dir * (drift_speed * speed * dt);
                    tr.pos = next.to_array();
                } else {
                    let next = rest.pos + dir * (angle * 0.14) + perp * flutter;
                    tr.pos = next.to_array();
                }
                out.dirty_visual_entities.push(id);
            } else if drift_speed <= 0.0 {
                let cur_q = transform_quat(&tr);
                if cur_q.angle_between(rest.rot_quat) > 1e-4
                    || Vec3::from_array(tr.pos).distance_squared(rest.pos) > 1e-6
                {
                    let slerped = cur_q.slerp(rest.rot_quat, (dt * 6.0).min(1.0));
                    tr.rot_deg = quat_to_transform_rot_deg(slerped);
                    let next = Vec3::from_array(tr.pos).lerp(rest.pos, (dt * 6.0).min(1.0));
                    tr.pos = next.to_array();
                    out.dirty_visual_entities.push(id);
                }
            }
        }
    }
}
