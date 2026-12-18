use crate::gas_bridge::{
    apply_gas_status_effect, build_burn_effect, build_conduct_effect, build_flourish_effect,
    build_frost_effect, build_reaction_custom_effect, make_custom_element_cue, sync_brush_to_gas,
    sync_elemental_to_gas,
};
use crate::matrix::resolve_dual_reaction_with_config;
use crate::types::{
    ElementBrushComp, ElementProjectile, ElementProjectileProfile, ElementSkillConfig, ElementType,
    ElementalComp, ProjectileMotionStyle, ProjectileShapeKind, ProjectileSpreadPattern,
    ReactionEventRecord, ReactionKind, ReactionSlot, ReactionSpec, WeightClass, WindRestPose,
};
use engine_core::render_settings::FootprintShape;
use engine_ecs::components::{
    Active, EffectiveActive, EntityId, GlobalTransform, Name, Parent, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_gas::{AbilitySystemComp, GameplayCueEvent, GameplayCueOp, GameplayEvent, GameplayTag};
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

/// Physical ember/spark burst emitted by burning grass or active flames into `engine-physics`.
#[derive(Copy, Clone, Debug)]
pub struct ElementalSparkEmit {
    pub pos: [f32; 3],
    pub burn_level: u8,
    pub count: u32,
    pub source_entity: EntityId,
}

/// Dynamic flowing water pour event emitted when water splashes or ice melts into `engine-physics`.
#[derive(Copy, Clone, Debug)]
pub struct ElementalWaterSplashEmit {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub volume: f32,
    pub radius: f32,
}

/// Procedural 3D jagged lightning arc emitted by Conduct chains or Explode/custom reactions (`engine-vfx`).
#[derive(Copy, Clone, Debug)]
pub struct ElementalLightningArc {
    pub start: [f32; 3],
    pub end: [f32; 3],
    pub ttl: f32,
    pub jitter: f32,
}

/// Physical bouncing micro-debris burst emitted by reactions (`engine-vfx::spawn_micro_debris`).
#[derive(Copy, Clone, Debug)]
pub struct ElementalDebrisBurst {
    pub pos: [f32; 3],
    pub count: u8,
    pub color: [u8; 3],
    pub speed: f32,
    pub size: f32,
}

/// Transient 3D Wind Field impulse emitted by reactions (`engine-wind`).
#[derive(Copy, Clone, Debug)]
pub struct ElementalWindImpulse {
    pub center: [f32; 3],
    pub dir: [f32; 3],
    pub strength: f32,
    pub radius: f32,
    pub ttl: f32,
}

/// Spatial audio trigger emitted by a `ReactionSpec` (`AudioEngine::post_event` / `play_file`).
#[derive(Clone, Debug)]
pub struct ElementalAudioCue {
    pub event: String,
    pub file: String,
    pub pos: [f32; 3],
    pub entity: Option<EntityId>,
    pub volume: f32,
}

/// Camera shake feedback emitted by a `ReactionSpec`.
#[derive(Copy, Clone, Debug)]
pub struct ElementalCameraShake {
    pub amplitude: f32,
    pub duration: f32,
    pub frequency: f32,
}

/// Dual-motor gamepad rumble feedback emitted by a `ReactionSpec`.
#[derive(Copy, Clone, Debug)]
pub struct ElementalRumble {
    pub low: f32,
    pub high: f32,
    pub duration: f32,
}

/// Output produced by one elemental tick or reaction dispatch.
#[derive(Clone, Debug, Default)]
pub struct ElementalStepOutput {
    pub reactions: Vec<ReactionEventRecord>,
    pub gas_cues: Vec<GameplayCueEvent>,
    pub gas_events: Vec<GameplayEvent>,
    pub vfx_cues: Vec<ElementalVfxCue>,
    pub lightning_arcs: Vec<ElementalLightningArc>,
    pub debris_bursts: Vec<ElementalDebrisBurst>,
    pub blast_impulses: Vec<ElementalBlastImpulse>,
    pub spark_emits: Vec<ElementalSparkEmit>,
    pub water_splashes: Vec<ElementalWaterSplashEmit>,
    pub wind_impulses: Vec<ElementalWindImpulse>,
    pub audio_cues: Vec<ElementalAudioCue>,
    pub camera_shakes: Vec<ElementalCameraShake>,
    pub rumbles: Vec<ElementalRumble>,
    pub dirty_visual_entities: Vec<EntityId>,
    pub topology_changed: bool,
}

impl ElementalStepOutput {
    pub fn extend(&mut self, other: ElementalStepOutput) {
        self.reactions.extend(other.reactions);
        self.gas_cues.extend(other.gas_cues);
        self.gas_events.extend(other.gas_events);
        self.vfx_cues.extend(other.vfx_cues);
        self.lightning_arcs.extend(other.lightning_arcs);
        self.debris_bursts.extend(other.debris_bursts);
        self.blast_impulses.extend(other.blast_impulses);
        self.spark_emits.extend(other.spark_emits);
        self.water_splashes.extend(other.water_splashes);
        self.wind_impulses.extend(other.wind_impulses);
        self.audio_cues.extend(other.audio_cues);
        self.camera_shakes.extend(other.camera_shakes);
        self.rumbles.extend(other.rumbles);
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

/// Visual-only elemental droplet that arcs from a dipped object into the caster's brush tip.
#[derive(Clone, Debug)]
struct DipOrbEntry {
    entity: EntityId,
    start_pos: Vec3,
    ctrl_offset: Vec3,
    caster_entity: EntityId,
    tip_entity: Option<EntityId>,
    age: f32,
    duration: f32,
    spin_phase: f32,
}

/// Authoritative Play-mode runtime state for the Elemental Reaction & Brush system.
/// Cleared completely whenever Play mode stops so Edit scenes stay 100% clean.
#[derive(Clone, Debug, Default)]
pub struct ElementalRuntimeState {
    pub sim_time_sec: f32,
    next_seq: u64,
    next_proj_id: u64,
    /// Project-authored elemental skill profiles loaded from `res://data/element_skills.ron` (neutral fallback if absent).
    pub skill_config: ElementSkillConfig,
    pub projectiles: Vec<ElementProjectile>,
    pub reaction_log: VecDeque<ReactionEventRecord>,
    conduct_cooldowns: HashMap<EntityId, f32>,
    explosion_cooldowns: HashMap<EntityId, f32>,
    diffuse_cooldowns: HashMap<EntityId, f32>,
    reaction_cooldowns: HashMap<(EntityId, ReactionKind), f32>,
    sown_positions: HashMap<EntityId, Vec<Vec3>>,
    temp_spawns: Vec<TempSpawnEntry>,
    dip_orbs: Vec<DipOrbEntry>,
    wind_rest_poses: HashMap<EntityId, WindRestPose>,
    base_material_cache: HashMap<EntityId, ([u8; 3], [f32; 3], f32)>,
    pub total_reactions: u64,
    /// Per-reaction live trigger counters in current Play session (for Studio's GAS Workbench sidebar).
    pub reaction_counts: std::collections::BTreeMap<ReactionKind, u64>,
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
        *self.reaction_counts.entry(rec.reaction).or_insert(0) += 1;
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
    let owner_elem = world.get_comp::<ElementalComp>(owner_id).map(|e| (*e).clone());
    let dip_grant = owner_elem
        .as_ref()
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

    if let Some(ref ecomp) = owner_elem {
        if !ecomp.can_dip_element(elem_type) {
            let reason = if elem_type == ElementType::Wind {
                "Ambient wind cannot be dipped directly — dip a wind-carrying object (ribbon/bell)"
                    .into()
            } else {
                "Target element is not dip-absorbable".into()
            };
            return BrushDipResult {
                dipped: false,
                element: brush_snap.dipped_element,
                target_entity: Some(owner_id),
                charge: brush_snap.charge,
                max_charge: brush_snap.max_charge,
                reason,
            };
        }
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

    let mut tip_entity_resolved: Option<EntityId> = None;
    if let Some(tip_name) = tip_name {
        if let Some(tip_id) = find_entity_by_name(world, &tip_name) {
            tip_entity_resolved = Some(tip_id);
            if let Some(mut mat) = world.get_comp_mut::<PixelMaterialComp>(tip_id) {
                mat.color = elem_type.color_rgb();
                mat.tint_override = true;
                mat.emissive_color = elem_type.color_f32();
                mat.emissive_intensity = elem_type.default_emissive_intensity().max(0.55);
                out.dirty_visual_entities.push(tip_id);
            }
        }
    }

    let wp_vec = hit_pos.unwrap_or_else(|| entity_world_pos(world, owner_id));
    let wp = wp_vec.to_array();
    // Spawn tactile elemental absorption stream zipping from dipped surface into the brush tip!
    if elem_type != ElementType::Default {
        spawn_dip_absorption_stream(
            world,
            state,
            elem_type,
            wp_vec,
            caster_id,
            tip_entity_resolved,
            out,
        );
    }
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
    let profile = state.skill_config.profile_for(element);
    let (elem_speed_mul, elem_grav_mul, elem_spread_mul, elem_lifetime) = if is_diffuse_ember {
        // Preserve exact ballistic arc for Wind Diffuse gap-leap embers!
        (1.0, 1.0, 1.0, 2.2)
    } else {
        (
            profile.speed_mul.clamp(0.25, 3.0),
            profile.gravity_mul.clamp(0.0, 3.0),
            profile.spread_mul.clamp(0.1, 3.0),
            profile.lifetime_sec.clamp(0.4, 12.0),
        )
    };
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
        let variant = ((i as u64).wrapping_add(pid) % 3) as u8;
        let spin_phase = ((pid.wrapping_mul(1664525) & 0xFFFF) as f32 / 65535.0)
            * std::f32::consts::TAU;
        let tumble_axis = Vec3::new(
            (spin_phase * 1.7).cos(),
            0.65 + 0.35 * (spin_phase * 2.3).sin(),
            (spin_phase * 1.3).sin(),
        )
        .normalize_or_zero();

        let (yaw_off, pitch_off, speed_mul) = if i == 0 {
            (0.0f32, 0.0f32, 1.04f32)
        } else {
            let fi = i as f32;
            let eff_spread = spread_rad * elem_spread_mul;
            match profile.spread_pattern {
                ProjectileSpreadPattern::HorizontalFan => {
                    let frac = (fi / (count.saturating_sub(1).max(1)) as f32) * 2.0 - 1.0;
                    (
                        frac * eff_spread * 1.25,
                        (1.0 - frac.abs()) * eff_spread * 0.45 + 0.04,
                        0.92 + 0.16 * (1.0 - frac.abs()),
                    )
                }
                ProjectileSpreadPattern::WideArc => {
                    let frac = (fi / (count.saturating_sub(1).max(1)) as f32) * 2.0 - 1.0;
                    (
                        frac * eff_spread * 1.35,
                        ((pid % 3) as f32 - 1.0) * eff_spread * 0.25,
                        0.96 + 0.14 * ((pid % 4) as f32 / 3.0),
                    )
                }
                ProjectileSpreadPattern::TightBeam => {
                    let angle = fi * 2.399_963_2 + (pid as f32) * 0.51;
                    let ring = ((fi / count.max(1) as f32).sqrt()).clamp(0.18, 0.72);
                    (
                        angle.cos() * eff_spread * ring,
                        angle.sin() * eff_spread * ring * 0.55,
                        0.96 + 0.14 * ((pid % 5) as f32 / 4.0),
                    )
                }
                ProjectileSpreadPattern::Cone => {
                    let angle = fi * 2.399_963_2 + (pid as f32) * 0.37;
                    let ring = ((fi / count.max(1) as f32).sqrt()).clamp(0.25, 1.0);
                    (
                        angle.cos() * eff_spread * ring,
                        angle.sin() * eff_spread * ring * 0.72 + 0.03 * ring,
                        0.88 + 0.24 * ((pid % 5) as f32 / 4.0),
                    )
                }
            }
        };
        let launch_dir = (fwd + right * yaw_off + up * pitch_off).normalize_or_zero();
        let start_pos = origin + right * (yaw_off * 0.42) + up * (pitch_off * 0.42);
        let init_vel = launch_dir * (speed * elem_speed_mul * speed_mul);

        let visual_radius = (radius * if i == 0 { 0.78 } else { 0.60 }).clamp(0.08, 0.28);
        let visual_entity = spawn_projectile_visual_entity(
            world,
            element,
            &profile,
            start_pos,
            init_vel,
            visual_radius,
            variant,
            spin_phase,
            is_diffuse_ember,
        );
        out.topology_changed = true;

        state.projectiles.push(ElementProjectile {
            id: pid,
            element,
            caster_entity,
            visual_entity: Some(visual_entity),
            pos: start_pos,
            vel: init_vel,
            gravity: gravity * elem_grav_mul,
            radius,
            age: 0.0,
            max_lifetime: elem_lifetime,
            wind_dir,
            is_diffuse_ember,
            variant,
            spin_phase,
            tumble_axis,
        });
        spawned += 1;
    }
    spawned
}

/// Compute an orientation quaternion aligning local `+Y` (primary length axis) with `dir`.
fn align_y_to_dir(dir: Vec3) -> Quat {
    let d = if dir.length_squared() > 1e-6 {
        dir.normalize()
    } else {
        Vec3::Y
    };
    Quat::from_rotation_arc(Vec3::Y, d)
}

/// Compute per-frame animated transform rotation & scale driven purely by generic `ProjectileMotionStyle`.
fn compute_projectile_flight_pose(
    motion: ProjectileMotionStyle,
    vel: Vec3,
    age: f32,
    spin_phase: f32,
    tumble_axis: Vec3,
    variant: u8,
) -> ([f32; 3], [f32; 3]) {
    let dir = if vel.length_squared() > 1e-5 {
        vel.normalize()
    } else {
        Vec3::NEG_Z
    };
    let align_y = align_y_to_dir(dir);
    match motion {
        ProjectileMotionStyle::FlameFlicker => {
            let roll = Quat::from_axis_angle(dir, age * 5.2 + spin_phase);
            let pulse = 1.0 + 0.16 * (age * 16.0 + spin_phase).sin();
            let stretch = 1.0 + 0.22 * (age * 12.0 + spin_phase * 1.7).cos();
            (
                quat_to_transform_rot_deg(roll * align_y),
                [pulse, stretch, pulse],
            )
        }
        ProjectileMotionStyle::HydroStreak => {
            let speed_stretch = (vel.length() / 14.0).clamp(0.82, 1.48);
            let roll = Quat::from_axis_angle(dir, spin_phase + age * 2.0);
            let inv = (1.0 / speed_stretch.sqrt()).clamp(0.76, 1.15);
            (
                quat_to_transform_rot_deg(roll * align_y),
                [inv, speed_stretch, inv],
            )
        }
        ProjectileMotionStyle::RifledSpin => {
            let spin = Quat::from_axis_angle(dir, age * 14.5 + spin_phase);
            (quat_to_transform_rot_deg(spin * align_y), [1.0, 1.0, 1.0])
        }
        ProjectileMotionStyle::RockTumble => {
            let axis = if tumble_axis.length_squared() > 1e-4 {
                tumble_axis.normalize()
            } else {
                Vec3::X
            };
            let q = Quat::from_axis_angle(axis, age * 7.8 + spin_phase)
                * Quat::from_euler(EulerRot::YXZ, spin_phase, variant as f32 * 0.7, 0.3);
            (quat_to_transform_rot_deg(q), [1.0, 1.0, 1.0])
        }
        ProjectileMotionStyle::WindSwirl => {
            let align_z = Quat::from_rotation_arc(Vec3::Z, dir);
            let bank = Quat::from_axis_angle(
                dir,
                (variant as f32 - 1.0) * 0.55 + (age * 5.5 + spin_phase).sin() * 0.45,
            );
            let expand = 1.0 + (age * 0.55).min(0.45);
            (
                quat_to_transform_rot_deg(bank * align_z),
                [expand, 1.0, expand * 0.92],
            )
        }
        ProjectileMotionStyle::ElectricCrackle => {
            let step_snap = ((age * 24.0 + spin_phase).floor()) * 1.15;
            let crackle = Quat::from_axis_angle(dir, step_snap + spin_phase);
            let flicker = if ((age * 30.0) as i32) % 2 == 0 {
                1.14
            } else {
                0.88
            };
            (
                quat_to_transform_rot_deg(crackle * align_y),
                [flicker, 1.18, flicker],
            )
        }
        ProjectileMotionStyle::LeafFlutter => {
            let flutter = Quat::from_euler(
                EulerRot::YXZ,
                age * 4.8 + spin_phase,
                (age * 9.5 + spin_phase).sin() * 0.65,
                (age * 7.2 + spin_phase * 1.4).cos() * 0.85,
            );
            (quat_to_transform_rot_deg(flutter), [1.0, 1.0, 1.0])
        }
        ProjectileMotionStyle::Ballistic => ([0.0; 3], [1.0; 3]),
    }
}

fn parse_footprint_name(name: Option<&str>) -> FootprintShape {
    match name.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("star") => FootprintShape::Star,
        Some("diamond") => FootprintShape::Diamond,
        Some("hard_disc") | Some("harddisc") => FootprintShape::HardDisc,
        _ => FootprintShape::SoftGaussian,
    }
}

/// Spawn data-driven elemental absorption orbs curving from a dipped surface into the brush tip.
fn spawn_dip_absorption_stream(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    element: ElementType,
    hit_pos: Vec3,
    caster_entity: EntityId,
    tip_entity: Option<EntityId>,
    out: &mut ElementalStepOutput,
) {
    let cfg = state.skill_config.dip_feedback.clone();
    if !cfg.enabled || cfg.orb_count == 0 {
        return;
    }
    let profile = state.skill_config.profile_for(element);
    let dest = tip_entity
        .map(|tid| entity_world_pos(world, tid))
        .unwrap_or_else(|| entity_world_pos(world, caster_entity) + Vec3::new(0.0, 0.88, 0.0));
    let to_dest = dest - hit_pos;
    let right = to_dest.cross(Vec3::Y).normalize_or_zero();
    let right = if right.length_squared() < 1e-4 {
        Vec3::X
    } else {
        right
    };

    let footprint = parse_footprint_name(profile.footprint.as_deref());
    let r_base = cfg.orb_radius.clamp(0.03, 0.25);
    let count = cfg.orb_count.clamp(1, 12) as u32;
    let base_dur = cfg.duration_sec.clamp(0.10, 1.2);
    let color = profile.color.unwrap_or_else(|| element.color_rgb());
    let emissive_col = profile.emissive_color.unwrap_or_else(|| element.color_f32());

    for i in 0..count {
        if state.dip_orbs.len() >= 24 {
            if let Some(old) = state.dip_orbs.first().cloned() {
                let _ = world.despawn(old.entity);
                out.topology_changed = true;
            }
            state.dip_orbs.remove(0);
        }
        let fi = i as f32;
        let angle = fi * (std::f32::consts::TAU / count as f32) + state.sim_time_sec * 3.1;
        let ctrl_offset = right * (angle.cos() * 0.68)
            + Vec3::Y * (0.48 + 0.34 * angle.sin().abs())
            + (to_dest.normalize_or_zero() * -0.15);
        let start = hit_pos + right * (angle.cos() * 0.22) + Vec3::Y * (0.12 + 0.16 * fi * 0.2);

        let shape = match profile.shape {
            ProjectileShapeKind::HexCrystal => SdfShape::Pyramid {
                half_width: r_base * 0.85,
                height: r_base * 2.4,
            },
            ProjectileShapeKind::ZigZagBolt => SdfShape::Ellipsoid {
                radii: [r_base * 0.55, r_base * 1.9, r_base * 0.55],
            },
            ProjectileShapeKind::FlameTongue => SdfShape::RoundedCone {
                r1: r_base * 0.95,
                r2: r_base * 0.20,
                height: r_base * 2.5,
            },
            _ => SdfShape::Ellipsoid {
                radii: [r_base * 0.78, r_base * 1.35, r_base * 0.78],
            },
        };
        let mat = PixelMaterialComp {
            color,
            color_alt: Some([255, 255, 255]),
            color_noise: 0.22,
            tint_override: true,
            emissive_color: emissive_col,
            emissive_intensity: cfg.emissive_intensity.clamp(0.1, 4.0),
            footprint,
            roughness: 0.2,
            opacity: 0.92,
            ..Default::default()
        };
        let bp = EntityBlueprint {
            name: format!("__ElemDipOrb_{}_{}", element.label_en(), i),
            active: true,
            tags: vec!["element_dip_orb".into(), "transient".into()],
            transform: transform_from_pos(start),
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape,
                res_override: Some(0.055),
                splat_scale: 1.05,
                ..Default::default()
            },
        )
        .with_comp("material", &mat);
        let eid = world.spawn_blueprint(bp);
        out.topology_changed = true;
        state.dip_orbs.push(DipOrbEntry {
            entity: eid,
            start_pos: start,
            ctrl_offset,
            caster_entity,
            tip_entity,
            age: 0.0,
            duration: base_dur + fi * 0.036,
            spin_phase: angle,
        });
    }
}

/// Evaluate a generic `ProjectileShapeKind` archetype into procedural SDF geometry.
fn build_projectile_sdf_shape(
    kind: ProjectileShapeKind,
    r: f32,
    variant: u8,
    is_ember: bool,
) -> SdfShape {
    match kind {
        ProjectileShapeKind::FlameTongue => {
            if is_ember || variant == 2 {
                SdfShape::Ellipsoid {
                    radii: [r * 0.44, r * 1.15, r * 0.44],
                }
            } else {
                SdfShape::RoundedCone {
                    r1: r * 0.92,
                    r2: r * 0.16,
                    height: r * 3.1,
                }
            }
        }
        ProjectileShapeKind::HydroRibbon => {
            if variant == 0 {
                SdfShape::SplineTube {
                    points: vec![
                        [0.0, -r * 1.85, 0.0],
                        [r * 0.14, -r * 0.65, r * 0.06],
                        [-r * 0.06, r * 0.55, 0.0],
                        [0.0, r * 1.45, 0.0],
                    ],
                    radii: vec![r * 0.16, r * 0.36, r * 0.58, r * 0.42],
                    closed: false,
                }
            } else {
                SdfShape::Ellipsoid {
                    radii: [r * 0.50, r * 1.52, r * 0.50],
                }
            }
        }
        ProjectileShapeKind::HexCrystal => {
            if variant == 1 {
                SdfShape::Pyramid {
                    half_width: r * 0.56,
                    height: r * 2.65,
                }
            } else {
                SdfShape::HexPrism {
                    radius: r * 0.54,
                    half_height: r * 1.42,
                }
            }
        }
        ProjectileShapeKind::FacetedRock => {
            let half_extents = match variant {
                0 => [r * 1.15, r * 0.72, r * 0.88],
                1 => [r * 0.82, r * 1.14, r * 0.68],
                _ => [r * 1.02, r * 0.66, r * 1.16],
            };
            SdfShape::RoundBox {
                half_extents,
                radius: r * 0.20,
            }
        }
        ProjectileShapeKind::CrescentBlade => SdfShape::SplineTube {
            points: vec![
                [-r * 1.85, 0.0, -r * 0.55],
                [-r * 0.95, 0.0, r * 0.32],
                [0.0, 0.0, r * 0.68],
                [r * 0.95, 0.0, r * 0.32],
                [r * 1.85, 0.0, -r * 0.55],
            ],
            radii: vec![r * 0.12, r * 0.26, r * 0.34, r * 0.26, r * 0.12],
            closed: false,
        },
        ProjectileShapeKind::ZigZagBolt => {
            let flip = if variant % 2 == 0 { 1.0 } else { -1.0 };
            SdfShape::SplineTube {
                points: vec![
                    [0.0, -r * 2.1, 0.0],
                    [r * 0.62 * flip, -r * 0.95, r * 0.22],
                    [-r * 0.58 * flip, r * 0.10, -r * 0.18],
                    [r * 0.54 * flip, r * 1.10, r * 0.16],
                    [0.0, r * 2.25, 0.0],
                ],
                radii: vec![r * 0.14, r * 0.28, r * 0.32, r * 0.26, r * 0.14],
                closed: false,
            }
        }
        ProjectileShapeKind::LeafBlade => {
            if variant == 2 {
                SdfShape::Ellipsoid {
                    radii: [r * 0.84, r * 1.48, r * 0.24],
                }
            } else {
                SdfShape::SplineTube {
                    points: vec![
                        [0.0, -r * 1.55, 0.0],
                        [r * 0.24, -r * 0.45, r * 0.16],
                        [r * 0.14, r * 0.65, r * 0.26],
                        [-r * 0.18, r * 1.65, r * 0.08],
                    ],
                    radii: vec![r * 0.15, r * 0.48, r * 0.42, r * 0.12],
                    closed: false,
                }
            }
        }
        ProjectileShapeKind::Sphere => SdfShape::Sphere { radius: r },
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_projectile_visual_entity(
    world: &mut GameWorld,
    element: ElementType,
    profile: &ElementProjectileProfile,
    pos: Vec3,
    init_vel: Vec3,
    visual_radius: f32,
    variant: u8,
    spin_phase: f32,
    is_ember: bool,
) -> EntityId {
    let r = visual_radius.max(0.075);
    let shape = build_projectile_sdf_shape(profile.shape, r, variant, is_ember);
    let color = if is_ember {
        profile.color_alt.or(profile.color).unwrap_or_else(|| element.color_rgb())
    } else {
        profile.color.unwrap_or_else(|| element.color_rgb())
    };
    let emissive_color = profile
        .emissive_color
        .unwrap_or_else(|| element.color_f32());
    let emissive_intensity = if is_ember {
        profile.emissive_intensity.max(1.45)
    } else {
        profile.emissive_intensity.clamp(0.0, 5.0)
    };
    let mat = PixelMaterialComp {
        color,
        color_alt: profile.color_alt,
        color_noise: profile.color_noise.clamp(0.0, 1.0),
        tint_override: true,
        emissive_color,
        emissive_intensity,
        footprint: parse_footprint_name(profile.footprint.as_deref()),
        roughness: profile.roughness.clamp(0.02, 1.0),
        clear_coat: profile.clear_coat.clamp(0.0, 1.0),
        clear_coat_roughness: 0.06,
        opacity: profile.opacity.clamp(0.1, 1.0),
        ..Default::default()
    };

    let (init_rot, init_scale) = compute_projectile_flight_pose(
        profile.motion,
        init_vel,
        0.0,
        spin_phase,
        Vec3::Y,
        variant,
    );
    let bp = EntityBlueprint {
        name: format!(
            "__ElemSplat_{}",
            if is_ember { "Ember" } else { element.label_en() }
        ),
        active: true,
        tags: vec!["element_projectile".into(), "transient".into()],
        transform: Transform {
            pos: pos.to_array(),
            rot_deg: init_rot,
            scale: init_scale,
        },
        ..Default::default()
    }
    .with_comp(
        "sdf",
        &ProceduralSdfComp {
            shape,
            res_override: Some(profile.res_override.clamp(0.03, 0.25)),
            splat_scale: profile.splat_scale.clamp(0.5, 2.0),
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
            let r = state.skill_config.resolve_matrix(zone.element, applied);
            if !r.is_none() {
                resolved = Some((ReactionSlot::SplatZone, zone.element, r));
                break;
            }
        }
    }

    if resolved.is_none() {
        resolved = resolve_dual_reaction_with_config(
            elem_snap.primary,
            elem_snap.secondary,
            applied,
            &state.skill_config,
        );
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

    let spec = state.skill_config.reaction_spec(reaction);
    if !spec.enabled || reaction.is_none() {
        return ReactionKind::None;
    }

    // Per-entity ReactionSpec cooldown guard
    if spec.cooldown_sec > 1e-4
        && state
            .reaction_cooldowns
            .get(&(owner_id, reaction))
            .copied()
            .unwrap_or(0.0)
            > 0.0
    {
        return ReactionKind::None;
    }

    // GAS Target Required / Blocked Tag gates
    if !spec.required_tags.is_empty() || !spec.blocked_tags.is_empty() {
        if let Some(asc) = world.get_comp::<AbilitySystemComp>(owner_id) {
            for req in &spec.required_tags {
                let trimmed = req.trim();
                if !trimmed.is_empty() && !asc.has_tag(&GameplayTag::new(trimmed)) {
                    return ReactionKind::None;
                }
            }
            for blk in &spec.blocked_tags {
                let trimmed = blk.trim();
                if !trimmed.is_empty() && asc.has_tag(&GameplayTag::new(trimmed)) {
                    return ReactionKind::None;
                }
            }
        } else if !spec.required_tags.iter().all(|s| s.trim().is_empty()) {
            return ReactionKind::None;
        }
    }

    if spec.cooldown_sec > 1e-4 {
        state
            .reaction_cooldowns
            .insert((owner_id, reaction), spec.cooldown_sec);
    }

    let dur_mul = spec.duration_mul.clamp(0.1, 10.0);
    let rad_mul = spec.radius_mul.clamp(0.1, 5.0);
    let target_name = entity_display_name(world, owner_id);
    let mut detail = String::new();
    let mut emitted_conduct_arcs = false;

    match reaction {
        ReactionKind::None => return ReactionKind::None,

        ReactionKind::Evaporate => {
            if spec.spawn_secondary_entity {
                let life = if spec.secondary_lifetime_sec > 1e-3 {
                    spec.secondary_lifetime_sec * dur_mul
                } else {
                    4.2 * dur_mul
                };
                spawn_steam_cloud_with_life(world, state, wp + Vec3::new(0.0, 0.25, 0.0), life, out);
                detail = format!("Spawned Default steam cloud ({life:.1}s)");
            } else {
                detail = "Evaporated (steam spawn disabled)".into();
            }
        }

        ReactionKind::Extinguish => {
            if reacted_target_elem == ElementType::Earth {
                detail = "Applied Fire smothered by Earth".into();
            } else {
                detail = extinguish_fire_on_entity(
                    world,
                    owner_id,
                    slot,
                    &elem_snap,
                    spec.consume_target,
                    dur_mul,
                    out,
                );
            }
        }

        ReactionKind::Conduct => {
            let (count, arc_count) = run_conduct_chain(
                world,
                state,
                owner_id,
                source_id,
                wp,
                &spec,
                out,
            );
            emitted_conduct_arcs = arc_count > 0;
            detail = format!(
                "Conducted Lightning across {} connected object(s) ({} arc(s))",
                count, arc_count
            );
        }

        ReactionKind::Flourish => {
            if reacted_target_elem == ElementType::Grass {
                let dur = (elem_snap.flourish_duration_sec.max(1.0) * dur_mul).clamp(0.5, 120.0);
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
                    e.flourishing_remaining_sec = dur;
                }
                if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(owner_id) {
                    apply_gas_status_effect(&mut asc, build_flourish_effect(dur), source_id, owner_id);
                }
                refresh_entity_visual_and_gas(world, state, owner_id, out);
                detail = format!("Grass flourishing with sparkle glow ({dur:.1}s)");
            } else {
                let flourished =
                    flourish_nearby_grass(world, state, wp, 2.4 * rad_mul, dur_mul, source_id, out);
                let sprouted = if spec.spawn_secondary_entity {
                    try_spawn_sown_grass(
                        world,
                        state,
                        owner_id,
                        wp + Vec3::new(0.0, 0.12, 0.0),
                        true,
                        out,
                    )
                } else {
                    false
                };
                detail = format!(
                    "Flourished {} grass + water sprout={}",
                    flourished, sprouted
                );
            }
        }

        ReactionKind::Sow => {
            if spec.spawn_secondary_entity {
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
            } else {
                detail = "Sow triggered (sprout spawn disabled)".into();
            }
        }

        ReactionKind::Frost => {
            let dur = (elem_snap.frost_duration_sec.max(1.0) * dur_mul).clamp(0.5, 120.0);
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
            let patch_life = if spec.secondary_lifetime_sec > 1e-3 {
                spec.secondary_lifetime_sec * dur_mul
            } else {
                8.0 * dur_mul
            };
            if slot == ReactionSlot::Secondary {
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
                    e.secondary = None;
                    e.secondary_remaining_sec = None;
                }
                refresh_entity_visual_and_gas(world, state, owner_id, out);
                detail = "Melted surface Frost coating into water splash".into();
            } else if !elem_snap.solidified && spec.consume_target {
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(owner_id) {
                    e.primary = ElementType::Water;
                    e.conductive = true;
                }
                refresh_entity_visual_and_gas(world, state, owner_id, out);
                detail = "Ice melted into Water".into();
            } else {
                if spec.spawn_secondary_entity {
                    spawn_temp_element_patch(world, state, ElementType::Water, wp, patch_life, out);
                }
                detail = "Solidified Ice resisted melting (shed water splash)".into();
            }
        }

        ReactionKind::LiquefyAndExtinguish => {
            let ext_msg = extinguish_fire_on_entity(
                world,
                owner_id,
                slot,
                &elem_snap,
                spec.consume_target,
                dur_mul,
                out,
            );
            let mut ice_msg = "Reacting Ice liquefied into Water puddle".to_string();
            let mut converted_source = false;
            if let Some(src) = source_id {
                let src_elem = world.get_comp::<ElementalComp>(src).map(|e| (*e).clone());
                if let Some(src_elem) = src_elem {
                    if src_elem.primary == ElementType::Ice && !src_elem.solidified && spec.consume_target {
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
            if !converted_source && spec.spawn_secondary_entity {
                let patch_life = if spec.secondary_lifetime_sec > 1e-3 {
                    spec.secondary_lifetime_sec * dur_mul
                } else {
                    12.0 * dur_mul
                };
                spawn_temp_element_patch(
                    world,
                    state,
                    ElementType::Water,
                    wp + Vec3::new(0.0, 0.08, 0.0),
                    patch_life,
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
                    if src_elem.primary == ElementType::Water && !src_elem.solidified && spec.consume_target {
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
            if !froze_source && spec.spawn_secondary_entity {
                let patch_life = if spec.secondary_lifetime_sec > 1e-3 {
                    spec.secondary_lifetime_sec * dur_mul
                } else {
                    16.0 * dur_mul
                };
                spawn_temp_element_patch(
                    world,
                    state,
                    ElementType::Ice,
                    wp + Vec3::new(0.0, 0.10, 0.0),
                    patch_life,
                    out,
                );
                detail = "Applied Water froze into Ice crystal patch".into();
            } else if !froze_source {
                detail = "Freeze triggered (patch spawn disabled)".into();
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
            let leaped = if spec.chain_enabled {
                run_fire_diffuse(world, state, owner_id, wp, wind_dir, rad_mul, &spec, out)
            } else {
                0
            };
            detail = format!(
                "Fire diffused along ({:.2},{:.2},{:.2}), launched {} downwind leap ember(s)",
                wind_dir.x, wind_dir.y, wind_dir.z, leaped
            );
        }

        ReactionKind::Explode => {
            let eff_radius = (elem_snap.explosion_radius.max(1.5) * rad_mul).clamp(0.5, 30.0);
            let consumed_count = run_elemental_explosion(
                world,
                state,
                owner_id,
                source_id,
                wp,
                eff_radius,
                spec.consume_target,
                spec.cooldown_sec,
                out,
            );
            detail = format!(
                "Exploded (r={:.1}m), consumed {} non-solidified elemental object(s)",
                eff_radius, consumed_count
            );
        }

        ReactionKind::BurnLevel1 => {
            ignite_entity(world, state, owner_id, 1, dur_mul, source_id, out);
            detail = "Ignited at Burn Lv.1".into();
        }

        ReactionKind::BurnLevel2 => {
            ignite_entity(world, state, owner_id, 2, dur_mul, source_id, out);
            detail = "Intensified to Burn Lv.2".into();
        }
    }

    let presentation_summary = emit_reaction_gas_and_presentation(
        world,
        reaction,
        &spec,
        Some(owner_id),
        source_id,
        reacted_target_elem,
        applied,
        wp,
        emitted_conduct_arcs,
        out,
    );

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
        presentation_summary,
    });
    out.reactions.push(rec);

    reaction
}

/// Studio 1-click GAS Reaction & Presentation live preview: fires a `ReactionSpec`'s full
/// GAS GameplayEffect, VFX, Lightning Arcs, Micro-Debris, Physics Blast, Sparks, Water Splash,
/// Wind Impulse, Audio, Camera Shake, Gamepad Rumble, and Cue/Event pipeline immediately!
pub fn trigger_reaction_preview(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    reaction: ReactionKind,
    target_entity: Option<EntityId>,
    world_pos: Vec3,
    out: &mut ElementalStepOutput,
) -> ReactionKind {
    if reaction.is_none() {
        return ReactionKind::None;
    }
    let spec = state.skill_config.reaction_spec(reaction);
    let wp = target_entity
        .map(|tid| entity_world_pos(world, tid))
        .unwrap_or(world_pos);
    let target_name = target_entity
        .map(|tid| entity_display_name(world, tid))
        .unwrap_or_else(|| "PreviewPoint".into());
    let presentation_summary = emit_reaction_gas_and_presentation(
        world,
        reaction,
        &spec,
        target_entity,
        None,
        ElementType::Default,
        ElementType::Default,
        wp,
        false,
        out,
    );
    let rec = state.record_reaction(ReactionEventRecord {
        seq: 0,
        time_sec: state.sim_time_sec,
        target_entity: target_entity.unwrap_or(EntityId(0)),
        target_name,
        source_entity: None,
        target_element: ElementType::Default,
        applied_element: ElementType::Default,
        slot: ReactionSlot::Primary,
        reaction,
        world_pos: wp.to_array(),
        target_solidified: false,
        detail: "Workbench live preview trigger".into(),
        presentation_summary,
    });
    out.reactions.push(rec);
    reaction
}

/// Dispatch all GAS GameplayEffect / Cue / Event & Multi-Modal Presentation outputs defined in `ReactionSpec`.
#[allow(clippy::too_many_arguments)]
fn emit_reaction_gas_and_presentation(
    world: &mut GameWorld,
    reaction: ReactionKind,
    spec: &ReactionSpec,
    target_entity: Option<EntityId>,
    source_id: Option<EntityId>,
    target_element: ElementType,
    applied_element: ElementType,
    wp: Vec3,
    already_emitted_arcs: bool,
    out: &mut ElementalStepOutput,
) -> String {
    let mut trace: Vec<String> = Vec::new();
    let rad_mul = spec.radius_mul.clamp(0.1, 5.0);
    let dur_mul = spec.duration_mul.clamp(0.1, 10.0);

    // 1. Custom GAS GameplayEffect (Target + optional AoE)
    if spec.gas_effect_enabled {
        let ge = build_reaction_custom_effect(reaction, spec, dur_mul);
        let mut targets: Vec<EntityId> = Vec::new();
        if let Some(tid) = target_entity {
            if world.get_comp::<AbilitySystemComp>(tid).is_some() {
                targets.push(tid);
            }
        }
        if spec.gas_apply_aoe {
            let aoe_r = (spec.gas_aoe_radius * rad_mul).clamp(0.2, 40.0);
            for &id in world.entity_ids() {
                if !is_entity_active(world, id) || targets.contains(&id) {
                    continue;
                }
                if world.get_comp::<AbilitySystemComp>(id).is_some()
                    && entity_world_pos(world, id).distance(wp) <= aoe_r
                {
                    targets.push(id);
                }
            }
        }
        for tid in &targets {
            if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(*tid) {
                apply_gas_status_effect(&mut asc, ge.clone(), source_id, *tid);
            }
        }
        if !spec.gas_attribute.trim().is_empty() && spec.gas_magnitude.abs() > 1e-4 {
            trace.push(format!(
                "GAS:{}{}{:.1}({})",
                spec.gas_attribute.trim(),
                spec.gas_modifier_op.symbol(),
                spec.gas_magnitude,
                targets.len()
            ));
        } else if !spec.gas_granted_tags.is_empty() {
            trace.push(format!("GAS:Tags({})", targets.len()));
        }
    }

    // 2. Material Flash / Tint Override
    if spec.material_flash_enabled {
        if let Some(tid) = target_entity {
            if let Some(mut mat) = world.get_comp_mut::<PixelMaterialComp>(tid) {
                mat.color = spec.material_tint;
                mat.tint_override = true;
                mat.emissive_color = [
                    spec.material_tint[0] as f32 / 255.0,
                    spec.material_tint[1] as f32 / 255.0,
                    spec.material_tint[2] as f32 / 255.0,
                ];
                mat.emissive_intensity = spec.material_emissive_intensity.clamp(0.0, 5.0);
                out.dirty_visual_entities.push(tid);
                trace.push(format!("Mat:em={:.1}", mat.emissive_intensity));
            }
        }
    }

    // 3. VFX Particle Recipe
    let vfx_pos = [wp.x, wp.y + spec.vfx_offset_y, wp.z];
    if spec.vfx_enabled && !spec.vfx_recipe.trim().is_empty() {
        out.vfx_cues.push(ElementalVfxCue {
            recipe: spec.vfx_recipe.trim().to_string(),
            pos: vfx_pos,
            normal: [0.0, 1.0, 0.0],
            scale: (spec.vfx_scale * rad_mul.sqrt()).clamp(0.1, 8.0),
            color: spec.material_tint,
        });
        trace.push(format!("VFX:{}", spec.vfx_recipe.trim()));
    }

    // 4. Procedural 3D Jagged Lightning Arcs
    if spec.spawn_lightning_arcs && !already_emitted_arcs {
        let arc_r = (1.35 * rad_mul).clamp(0.6, 4.5);
        for i in 0..4 {
            let ang = (i as f32) * std::f32::consts::FRAC_PI_2 + 0.35;
            let end = wp + Vec3::new(ang.cos() * arc_r, 0.35 + (i % 2) as f32 * 0.45, ang.sin() * arc_r);
            out.lightning_arcs.push(ElementalLightningArc {
                start: (wp + Vec3::new(0.0, 0.25, 0.0)).to_array(),
                end: end.to_array(),
                ttl: 0.28,
                jitter: 0.22,
            });
        }
        trace.push("Arcs×4".into());
    }

    // 5. Physical Bouncing Micro-Debris
    if spec.debris_count > 0 {
        out.debris_bursts.push(ElementalDebrisBurst {
            pos: (wp + Vec3::new(0.0, 0.18, 0.0)).to_array(),
            count: spec.debris_count,
            color: if spec.material_flash_enabled {
                spec.material_tint
            } else {
                reaction.color_rgb()
            },
            speed: (4.2 + spec.blast_strength * 0.22).clamp(2.2, 12.0),
            size: 0.11,
        });
        trace.push(format!("Debris×{}", spec.debris_count));
    }

    // 6. Physics & MPM Blast Impulse
    if spec.blast_strength > 1e-3 {
        let eff_r = (spec.blast_radius * rad_mul).clamp(0.4, 30.0);
        out.blast_impulses.push(ElementalBlastImpulse {
            center: wp.to_array(),
            radius: eff_r,
            strength: spec.blast_strength,
        });
        trace.push(format!("Blast:{:.1}", spec.blast_strength));
    }

    // 7. Physical Fire Embers / Sparks
    if spec.spark_count > 0 {
        out.spark_emits.push(ElementalSparkEmit {
            pos: (wp + Vec3::new(0.0, 0.16, 0.0)).to_array(),
            burn_level: if reaction == ReactionKind::BurnLevel2 || reaction == ReactionKind::Explode {
                2
            } else {
                1
            },
            count: spec.spark_count as u32,
            source_entity: target_entity.unwrap_or(EntityId(0)),
        });
        trace.push(format!("Sparks×{}", spec.spark_count));
    }

    // 8. Flowing Water Splash
    if spec.water_splash_volume > 1e-4 {
        out.water_splashes.push(ElementalWaterSplashEmit {
            pos: wp.to_array(),
            vel: [0.0, 0.35, 0.0],
            volume: spec.water_splash_volume,
            radius: (0.78 * rad_mul).clamp(0.35, 4.0),
        });
        trace.push(format!("Water:{:.2}", spec.water_splash_volume));
    }

    // 9. Transient 3D Wind Field Burst
    if spec.wind_impulse_strength > 1e-3 {
        let w_rad = (spec.wind_impulse_radius * rad_mul).clamp(0.5, 30.0);
        out.wind_impulses.push(ElementalWindImpulse {
            center: wp.to_array(),
            dir: [0.0, 1.0, 0.0],
            strength: spec.wind_impulse_strength,
            radius: w_rad,
            ttl: 0.55,
        });
        trace.push(format!("Wind:{:.1}", spec.wind_impulse_strength));
    }

    // 10. Spatial Audio Event / File
    if !spec.audio_event.trim().is_empty() || !spec.audio_file.trim().is_empty() {
        out.audio_cues.push(ElementalAudioCue {
            event: spec.audio_event.trim().to_string(),
            file: spec.audio_file.trim().to_string(),
            pos: wp.to_array(),
            entity: target_entity,
            volume: spec.audio_volume.clamp(0.0, 2.0),
        });
        let label = if !spec.audio_event.trim().is_empty() {
            spec.audio_event.trim()
        } else {
            spec.audio_file.trim()
        };
        trace.push(format!("Audio:{label}"));
    }

    // 11. Camera Shake
    if spec.camera_shake_amp > 1e-4 && spec.camera_shake_dur > 1e-4 {
        out.camera_shakes.push(ElementalCameraShake {
            amplitude: spec.camera_shake_amp,
            duration: spec.camera_shake_dur,
            frequency: spec.camera_shake_freq.max(1.0),
        });
        trace.push(format!("Shake:{:.2}", spec.camera_shake_amp));
    }

    // 12. Dual-Motor Gamepad Rumble
    if (spec.rumble_low > 1e-3 || spec.rumble_high > 1e-3) && spec.rumble_dur > 1e-3 {
        out.rumbles.push(ElementalRumble {
            low: spec.rumble_low.clamp(0.0, 1.0),
            high: spec.rumble_high.clamp(0.0, 1.0),
            duration: spec.rumble_dur,
        });
        trace.push("Rumble".into());
    }

    // 13. GAS GameplayCue & GameplayEvent (including optional Luau script_hook_tag)
    let cue_tag_str = if spec.gas_cue_tag.trim().is_empty() {
        reaction.cue_tag()
    } else {
        spec.gas_cue_tag.trim()
    };
    let event_tag_str = if spec.gas_event_tag.trim().is_empty() {
        "Event.Element.Reaction"
    } else {
        spec.gas_event_tag.trim()
    };
    let tid_raw = target_entity.map(|e| e.0).unwrap_or(0);
    let sid_raw = source_id.map(|e| e.0).unwrap_or(0);
    let payload = serde_json::json!({
        "reaction": reaction.as_str(),
        "target_element": target_element.as_str(),
        "applied_element": applied_element.as_str(),
        "pos": wp.to_array(),
        "script_hook": spec.script_hook_tag.trim(),
        "vfx_recipe": spec.vfx_recipe.trim(),
    });
    out.gas_cues.push(GameplayCueEvent {
        cue_tag: GameplayTag::new(cue_tag_str),
        op: GameplayCueOp::Executed,
        target_entity: tid_raw,
        source_entity: sid_raw,
        magnitude: if spec.gas_magnitude.abs() > 1e-4 {
            spec.gas_magnitude
        } else {
            1.0
        },
        position: Some(wp.to_array()),
        payload: payload.clone(),
    });
    out.gas_events.push(GameplayEvent {
        tag: GameplayTag::new(event_tag_str),
        instigator: sid_raw,
        target: tid_raw,
        magnitude: 1.0,
        payload,
    });
    if !spec.script_hook_tag.trim().is_empty() {
        trace.push(format!("Hook:{}", spec.script_hook_tag.trim()));
    }

    trace.join(" · ")
}

fn extinguish_fire_on_entity(
    world: &mut GameWorld,
    owner_id: EntityId,
    slot: ReactionSlot,
    snap: &ElementalComp,
    allow_consume: bool,
    dur_mul: f32,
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
    } else if !snap.solidified && allow_consume {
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
            e.suppressed_remaining_sec = (2.5 * dur_mul).clamp(0.4, 30.0);
            e.burn_level = 1;
        }
        out.dirty_visual_entities.push(owner_id);
        if snap.solidified {
            "Solidified Fire suppressed temporarily (cannot be destroyed)".into()
        } else {
            "Fire suppressed temporarily (consume disabled by ReactionSpec)".into()
        }
    }
}

fn ignite_entity(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    owner_id: EntityId,
    level: u8,
    dur_mul: f32,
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
        let target_dur = (e.burn_duration_sec.max(1.0) * dur_mul).clamp(0.4, 300.0);
        if e.burn_remaining_sec <= 0.0 {
            e.burn_remaining_sec = target_dur;
        }
        target_dur
    } else {
        (6.0 * dur_mul).clamp(0.4, 300.0)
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
    spec: &ReactionSpec,
    out: &mut ElementalStepOutput,
) -> (usize, usize) {
    if state.conduct_cooldowns.get(&start_id).copied().unwrap_or(0.0) > 0.0 {
        return (0, 0);
    }
    let cd = if spec.cooldown_sec > 1e-4 {
        spec.cooldown_sec
    } else {
        CONDUCT_COOLDOWN_SEC
    };
    let rad_mul = spec.radius_mul.clamp(0.1, 5.0);
    let dur_mul = spec.duration_mul.clamp(0.1, 10.0);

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
                    (e.conduct_radius.max(0.8) * rad_mul).clamp(0.4, 30.0),
                    (e.conduct_duration_sec.max(0.8) * dur_mul).clamp(0.4, 120.0),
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
    let mut arc_count = 0usize;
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
            state.conduct_cooldowns.insert(cur_id, cd);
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

        if !spec.chain_enabled || hop >= MAX_CONDUCT_HOPS {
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
                if spec.spawn_lightning_arcs {
                    out.lightning_arcs.push(ElementalLightningArc {
                        start: (cur_pos + Vec3::new(0.0, 0.28, 0.0)).to_array(),
                        end: (npos + Vec3::new(0.0, 0.28, 0.0)).to_array(),
                        ttl: 0.34,
                        jitter: 0.22,
                    });
                    arc_count += 1;
                }
            }
        }
    }

    if spec.chain_enabled {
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
    }

    (conducted_list.len(), arc_count)
}

fn flourish_nearby_grass(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    center: Vec3,
    radius: f32,
    dur_mul: f32,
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
                Some((
                    id,
                    (e.flourish_duration_sec.max(1.0) * dur_mul).clamp(0.5, 120.0),
                ))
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

fn spawn_steam_cloud_with_life(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    pos: Vec3,
    lifetime_sec: f32,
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
        remaining_sec: lifetime_sec.clamp(0.4, 60.0),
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

#[allow(clippy::too_many_arguments)]
fn run_fire_diffuse(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    origin_id: EntityId,
    origin_pos: Vec3,
    wind_dir: Vec3,
    rad_mul: f32,
    spec: &ReactionSpec,
    out: &mut ElementalStepOutput,
) -> u32 {
    if state.diffuse_cooldowns.get(&origin_id).copied().unwrap_or(0.0) > 0.0 {
        return 0;
    }
    let cd = if spec.cooldown_sec > 1e-4 {
        spec.cooldown_sec
    } else {
        DIFFUSE_COOLDOWN_SEC
    };
    state.diffuse_cooldowns.insert(origin_id, cd);

    let dir = if wind_dir.length_squared() > 1e-6 {
        wind_dir.normalize()
    } else {
        Vec3::X
    };
    let leap_range = (4.8 * rad_mul).clamp(1.2, 24.0);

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
            if dist <= 1.55 {
                direct_ignites.push((id, pos));
            } else if align > 0.42 {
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

#[allow(clippy::too_many_arguments)]
fn run_elemental_explosion(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    center_id: EntityId,
    source_id: Option<EntityId>,
    center: Vec3,
    radius: f32,
    allow_consume: bool,
    cooldown_override: f32,
    out: &mut ElementalStepOutput,
) -> usize {
    if state.explosion_cooldowns.get(&center_id).copied().unwrap_or(0.0) > 0.0 {
        return 0;
    }
    let cd = if cooldown_override > 1e-4 {
        cooldown_override
    } else {
        EXPLOSION_COOLDOWN_SEC
    };
    state.explosion_cooldowns.insert(center_id, cd);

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
        state.explosion_cooldowns.insert(id, cd);

        if snap.solidified || !allow_consume {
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

/// Advance the entire Elemental Reaction & Brush simulation by `dt` seconds (uniform global wind helper).
pub fn step_elemental_world<F>(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    dt: f32,
    global_wind: Vec3,
    raycast_fn: F,
) -> ElementalStepOutput
where
    F: FnMut(&GameWorld, Vec3, Vec3, f32, Option<EntityId>) -> Option<ElementalRayHit>,
{
    let empty_skip = HashSet::new();
    step_elemental_world_spatial(
        world,
        state,
        dt,
        |_| global_wind,
        &empty_skip,
        raycast_fn,
    )
}

/// Advance the entire Elemental Reaction & Brush simulation with a true 3D spatial Wind Field sampler
/// and a skip-set for entities whose wind physics are driven by `engine-physics::SoftStrandRuntime`.
pub fn step_elemental_world_spatial<W, F>(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    dt: f32,
    mut wind_field_sampler: W,
    skip_procedural_sway: &HashSet<EntityId>,
    mut raycast_fn: F,
) -> ElementalStepOutput
where
    W: FnMut(Vec3) -> Vec3,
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
    state.reaction_cooldowns.retain(|_, v| {
        *v -= dt;
        *v > 0.0
    });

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

        let local_wind = sample_wind_at(p.pos, &wind_sources, wind_field_sampler(p.pos));
        if local_wind.length_squared() > 1e-4 {
            p.vel += local_wind * (dt * 1.4);
        }
        let motion_style = state.skill_config.profile_for(p.element).motion;
        // Generic in-flight micro-forces driven by the project's `ProjectileMotionStyle`
        if !p.is_diffuse_ember {
            match motion_style {
                ProjectileMotionStyle::FlameFlicker => {
                    p.vel.y += 1.2 * dt * (p.age * 9.0 + p.spin_phase).sin().abs();
                }
                ProjectileMotionStyle::WindSwirl => {
                    let fwd = p.vel.normalize_or_zero();
                    let side = fwd.cross(Vec3::Y).normalize_or_zero();
                    let up_n = side.cross(fwd).normalize_or_zero();
                    let phase = p.age * 9.5 + p.spin_phase;
                    p.vel += (side * phase.cos() + up_n * phase.sin()) * (2.2 * dt);
                }
                ProjectileMotionStyle::LeafFlutter => {
                    let fwd = p.vel.normalize_or_zero();
                    let side = fwd.cross(Vec3::Y).normalize_or_zero();
                    p.vel += side * ((p.age * 10.5 + p.spin_phase).sin() * 2.8 * dt);
                }
                _ => {}
            }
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
            if p.element == ElementType::Water {
                out.water_splashes.push(ElementalWaterSplashEmit {
                    pos: hit_pos.to_array(),
                    vel: p.vel.to_array(),
                    volume: 0.085,
                    radius: 0.62,
                });
            }
            pending_hits.push((hit_id, p.element, hit_pos, p.caster_entity, p.wind_dir));
        } else {
            p.pos = next_pos;
            if let Some(vis) = p.visual_entity {
                let (rot_deg, scale) = compute_projectile_flight_pose(
                    motion_style,
                    p.vel,
                    p.age,
                    p.spin_phase,
                    p.tumble_axis,
                    p.variant,
                );
                if let Some(mut tr) = world.get_comp_mut::<Transform>(vis) {
                    tr.pos = p.pos.to_array();
                    tr.rot_deg = rot_deg;
                    tr.scale = scale;
                    out.dirty_visual_entities.push(vis);
                }
            }
            surviving_projectiles.push(p);
        }
    }
    state.projectiles = surviving_projectiles;

    // Step tactile Dip Absorption orbs curving straight into the caster's brush tip
    let mut surviving_dip_orbs = Vec::with_capacity(state.dip_orbs.len());
    for mut orb in std::mem::take(&mut state.dip_orbs) {
        orb.age += dt;
        let t_norm = (orb.age / orb.duration.max(0.05)).clamp(0.0, 1.0);
        if t_norm >= 1.0 {
            let _ = world.despawn(orb.entity);
            out.topology_changed = true;
            continue;
        }
        let target_pos = orb
            .tip_entity
            .map(|tid| entity_world_pos(world, tid))
            .unwrap_or_else(|| {
                entity_world_pos(world, orb.caster_entity) + Vec3::new(0.0, 0.88, 0.0)
            });
        let ctrl = (orb.start_pos + target_pos) * 0.5 + orb.ctrl_offset;
        // Ease-in quadratic Bezier so orbs accelerate crisply into the brush bristles!
        let u = t_norm * t_norm * (3.0 - 2.0 * t_norm);
        let omt = 1.0 - u;
        let pos = orb.start_pos * (omt * omt) + ctrl * (2.0 * omt * u) + target_pos * (u * u);
        let tangent = (ctrl - orb.start_pos) * (2.0 * omt) + (target_pos - ctrl) * (2.0 * u);
        let s = (1.15 - 0.72 * u).clamp(0.28, 1.25);
        if let Some(mut tr) = world.get_comp_mut::<Transform>(orb.entity) {
            tr.pos = pos.to_array();
            let tan_dir = if tangent.length_squared() > 1e-6 {
                tangent.normalize()
            } else {
                Vec3::Y
            };
            let q = Quat::from_axis_angle(tan_dir, orb.age * 10.0 + orb.spin_phase)
                * align_y_to_dir(tan_dir);
            tr.rot_deg = quat_to_transform_rot_deg(q);
            tr.scale = [s, s * 1.35, s];
            out.dirty_visual_entities.push(orb.entity);
        }
        surviving_dip_orbs.push(orb);
    }
    state.dip_orbs = surviving_dip_orbs;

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

    let burn1_spec = state.skill_config.reaction_spec(ReactionKind::BurnLevel1);
    let burn2_spec = state.skill_config.reaction_spec(ReactionKind::BurnLevel2);
    let diffuse_spec = state.skill_config.reaction_spec(ReactionKind::Diffuse);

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
                let bspec = if burn_lvl >= 2 { &burn2_spec } else { &burn1_spec };
                let speed_mul = if burn_lvl >= 2 { 1.8 } else { 1.0 };
                let should_consume = bspec.consume_target
                    && !e.solidified
                    && (e.primary != ElementType::Fire || e.fire_self_consumes);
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
                        e.spread_cooldown_sec = if burn_lvl >= 2 { 0.45 } else { 0.78 };
                        if bspec.chain_enabled {
                            let r = (e.fire_spread_radius.clamp(0.35, 3.0)
                                * if burn_lvl >= 2 { 1.28 } else { 1.0 }
                                * bspec.radius_mul.clamp(0.1, 5.0))
                                .clamp(0.3, 15.0);
                            trigger_spread = Some((burn_lvl, r));
                        }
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
                recipe: "dust_puff".into(),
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

            // Emit physical thermal embers rising from burning grass & active fires!
            out.spark_emits.push(ElementalSparkEmit {
                pos: pos.to_array(),
                burn_level: lvl,
                count: if lvl >= 2 { 3 } else { 2 },
                source_entity: *id,
            });

            // Only strong wind sources or strong gusts (> 2.4 m/s) trigger Diffuse leaping embers
            let wind_vec = sample_wind_at(pos, &wind_sources, wind_field_sampler(pos) * 0.45);
            if wind_vec.length_squared() > 1.8 {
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
            // Line-of-sight occlusion guard: fire cannot jump straight through solid non-target walls!
            let delta = tpos - src_pos;
            let dist = delta.length();
            if dist > 0.35 {
                let dir = delta / dist;
                let probe_orig = src_pos + Vec3::new(0.0, 0.25, 0.0);
                if let Some(hit) = raycast_fn(world, probe_orig, dir, dist - 0.18, Some(src_id)) {
                    if hit.entity != tid && hit.distance + 0.22 < dist {
                        let blocker_combustible = world
                            .get_comp::<ElementalComp>(hit.entity)
                            .map(|e| e.combustible || e.is_actively_burning())
                            .unwrap_or(false);
                        if !blocker_combustible {
                            continue;
                        }
                    }
                }
            }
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
                let dur_mul = burn2_spec.duration_mul.clamp(0.1, 10.0);
                ignite_entity(world, state, tid, 2, dur_mul, Some(src_id), &mut out);
            }
        }
    }

    if diffuse_spec.enabled && diffuse_spec.chain_enabled {
        let diff_rad_mul = diffuse_spec.radius_mul.clamp(0.1, 5.0);
        for (src_id, src_pos, wind_dir) in burn_diffuse_events {
            run_fire_diffuse(
                world,
                state,
                src_id,
                src_pos,
                wind_dir,
                diff_rad_mul,
                &diffuse_spec,
                &mut out,
            );
        }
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
            let wind = sample_wind_at(pos, &wind_sources, wind_field_sampler(pos));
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

    apply_wind_procedural_animation(
        world,
        state,
        &wind_sources,
        &mut wind_field_sampler,
        skip_procedural_sway,
        dt,
        &mut out,
    );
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

fn apply_wind_procedural_animation<W>(
    world: &mut GameWorld,
    state: &mut ElementalRuntimeState,
    wind_sources: &[(EntityId, Vec3, Vec3, f32, f32)],
    wind_field_sampler: &mut W,
    skip_procedural_sway: &HashSet<EntityId>,
    dt: f32,
    out: &mut ElementalStepOutput,
) where
    W: FnMut(Vec3) -> Vec3,
{
    let light_entities: Vec<(EntityId, f32, bool)> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|id| is_entity_active(world, *id) && !skip_procedural_sway.contains(id))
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
        let wind = sample_wind_at(pos, wind_sources, wind_field_sampler(pos));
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
