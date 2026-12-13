//! Spatial Trigger Volumes (ECS Component #28: `TriggerVolumeComp`).
//!
//! Pure Luau-callback sensor architecture (zero declarative action bloat):
//! - 4 analytical local-space shapes (`Box`, `Sphere`, `Capsule`, `Cylinder`) with full
//!   `GlobalTransform` rotation/scale support.
//! - Deterministic `Enter` / `Stay` / `Exit` state machine with tag filtering, `one_shot`,
//!   `cooldown`, `max_triggers`, and automatic `Exit` cleanup when either the trigger or an
//!   overlapping entity is deactivated/despawned.
//! - Dispatches directly to Luau `on_trigger_enter`, `on_trigger_stay`, and `on_trigger_exit`
//!   callbacks in `engine-script`.

use crate::collision::safe_f32;
use glam::{Mat4, Vec2, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

fn default_true() -> bool {
    true
}

/// Analytical local-space sensor volume shape (standard externally-tagged enum for RON 0.8 + JSON).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum TriggerShape {
    Box { half_extents: [f32; 3] },
    Sphere { radius: f32 },
    Capsule { radius: f32, half_height: f32 },
    Cylinder { radius: f32, half_height: f32 },
}

impl Default for TriggerShape {
    fn default() -> Self {
        Self::Box {
            half_extents: [0.85, 0.75, 0.85],
        }
    }
}

impl TriggerShape {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Box { .. } => "Box",
            Self::Sphere { .. } => "Sphere",
            Self::Capsule { .. } => "Capsule",
            Self::Cylinder { .. } => "Cylinder",
        }
    }

    pub fn local_half_extents(&self) -> Vec3 {
        match *self {
            Self::Box { half_extents } => Vec3::new(
                safe_f32(half_extents[0], 0.85).clamp(0.05, 50.0),
                safe_f32(half_extents[1], 0.75).clamp(0.05, 50.0),
                safe_f32(half_extents[2], 0.85).clamp(0.05, 50.0),
            ),
            Self::Sphere { radius } => {
                let r = safe_f32(radius, 1.0).clamp(0.05, 50.0);
                Vec3::splat(r)
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                let r = safe_f32(radius, 0.6).clamp(0.05, 50.0);
                let hh = safe_f32(half_height, 0.8).clamp(0.0, 50.0);
                Vec3::new(r, hh + r, r)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let r = safe_f32(radius, 0.8).clamp(0.05, 50.0);
                let hh = safe_f32(half_height, 0.8).clamp(0.05, 50.0);
                Vec3::new(r, hh, r)
            }
        }
    }

    /// Exact local-space signed distance to the volume (`<= 0` means inside).
    pub fn signed_distance_local(&self, p: Vec3) -> f32 {
        if !p.is_finite() {
            return 1.0e6;
        }
        match *self {
            Self::Box { half_extents } => {
                let b = Vec3::new(
                    safe_f32(half_extents[0], 0.85).clamp(0.05, 50.0),
                    safe_f32(half_extents[1], 0.75).clamp(0.05, 50.0),
                    safe_f32(half_extents[2], 0.85).clamp(0.05, 50.0),
                );
                let q = p.abs() - b;
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            }
            Self::Sphere { radius } => p.length() - safe_f32(radius, 1.0).clamp(0.05, 50.0),
            Self::Capsule {
                radius,
                half_height,
            } => {
                let r = safe_f32(radius, 0.6).clamp(0.05, 50.0);
                let hh = safe_f32(half_height, 0.8).clamp(0.0, 50.0);
                let mut q = p;
                q.y -= q.y.clamp(-hh, hh);
                q.length() - r
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let r = safe_f32(radius, 0.8).clamp(0.05, 50.0);
                let hh = safe_f32(half_height, 0.8).clamp(0.05, 50.0);
                let d = Vec2::new(Vec2::new(p.x, p.z).length() - r, p.y.abs() - hh);
                d.x.max(d.y).min(0.0) + d.max(Vec2::ZERO).length()
            }
        }
    }
}

/// Transient Play-mode state of a `TriggerVolumeComp` (cleared cleanly on `Stop`).
#[derive(Clone, Debug, Default)]
pub struct TriggerRuntimeState {
    pub overlapping: BTreeSet<u64>,
    pub trigger_count: u32,
    pub cooldown_remaining: f32,
    pub fired_once: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct TriggerInspectSnapshot {
    pub overlapping_entities: Vec<u64>,
    pub trigger_count: u32,
    pub cooldown_remaining: f32,
    pub exhausted: bool,
}

/// ECS Component #28: Spatial Trigger Sensor Volume (dispatches Luau `on_trigger_enter/stay/exit`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TriggerVolumeComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub shape: TriggerShape,
    /// Optional case-insensitive filter against candidate entity `Tags` or GAS `GameplayTag`s.
    /// When empty, matches any dynamic actor (`CharacterController`, `NavAgent`, `MpmBody`, `AbilitySystem`).
    #[serde(default)]
    pub filter_tags: Vec<String>,
    /// If true (and `filter_tags` is empty), detects ALL active entities regardless of components.
    #[serde(default)]
    pub detect_all_entities: bool,
    /// Fire `Enter` at most once per Play session (still emits clean `Exit` when occupant leaves).
    #[serde(default)]
    pub one_shot: bool,
    /// Minimum seconds between successive `Enter` fires (`0.0` = no cooldown).
    #[serde(default)]
    pub cooldown: f32,
    /// Optional cap on total `Enter` firings (`None` = unlimited).
    #[serde(default)]
    pub max_triggers: Option<u32>,
    #[serde(skip)]
    pub runtime: TriggerRuntimeState,
}

impl Default for TriggerVolumeComp {
    fn default() -> Self {
        Self {
            enabled: true,
            shape: TriggerShape::default(),
            filter_tags: Vec::new(),
            detect_all_entities: false,
            one_shot: false,
            cooldown: 0.0,
            max_triggers: None,
            runtime: TriggerRuntimeState::default(),
        }
    }
}

impl TriggerVolumeComp {
    pub fn sanitize(&mut self) {
        self.cooldown = safe_f32(self.cooldown, 0.0).clamp(0.0, 3600.0);
        match &mut self.shape {
            TriggerShape::Box { half_extents } => {
                for c in half_extents.iter_mut() {
                    *c = safe_f32(*c, 0.85).clamp(0.05, 50.0);
                }
            }
            TriggerShape::Sphere { radius } => {
                *radius = safe_f32(*radius, 1.0).clamp(0.05, 50.0);
            }
            TriggerShape::Capsule {
                radius,
                half_height,
            } => {
                *radius = safe_f32(*radius, 0.6).clamp(0.05, 50.0);
                *half_height = safe_f32(*half_height, 0.8).clamp(0.0, 50.0);
            }
            TriggerShape::Cylinder {
                radius,
                half_height,
            } => {
                *radius = safe_f32(*radius, 0.8).clamp(0.05, 50.0);
                *half_height = safe_f32(*half_height, 0.8).clamp(0.05, 50.0);
            }
        }
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = TriggerRuntimeState::default();
    }

    pub fn is_exhausted(&self) -> bool {
        if self.one_shot && self.runtime.fired_once {
            return true;
        }
        if let Some(max) = self.max_triggers {
            if self.runtime.trigger_count >= max {
                return true;
            }
        }
        false
    }

    pub fn inspect_snapshot(&self) -> TriggerInspectSnapshot {
        TriggerInspectSnapshot {
            overlapping_entities: self.runtime.overlapping.iter().copied().collect(),
            trigger_count: self.runtime.trigger_count,
            cooldown_remaining: self.runtime.cooldown_remaining,
            exhausted: self.is_exhausted(),
        }
    }

    /// Compute tight world-space AABB `(min, max)` enclosing this trigger shape under `trigger_global`.
    pub fn world_aabb(&self, trigger_global: Mat4) -> Option<(Vec3, Vec3)> {
        if !trigger_global.is_finite() || trigger_global.determinant().abs() <= 1e-8 {
            return None;
        }
        let he = self.shape.local_half_extents();
        let center = trigger_global.w_axis.truncate();
        let world_he = Vec3::new(
            trigger_global.x_axis.x.abs() * he.x
                + trigger_global.y_axis.x.abs() * he.y
                + trigger_global.z_axis.x.abs() * he.z,
            trigger_global.x_axis.y.abs() * he.x
                + trigger_global.y_axis.y.abs() * he.y
                + trigger_global.z_axis.y.abs() * he.z,
            trigger_global.x_axis.z.abs() * he.x
                + trigger_global.y_axis.z.abs() * he.y
                + trigger_global.z_axis.z.abs() * he.z,
        );
        if !center.is_finite() || !world_he.is_finite() {
            return None;
        }
        Some((center - world_he, center + world_he))
    }

    /// Fast overlap check using precomputed `inv_global` and `world_aabb` so callers
    /// never invert `Mat4` or evaluate local SDFs for out-of-range candidates.
    pub fn overlaps_actor_with_inv(
        &self,
        trigger_global: Mat4,
        inv_global: Mat4,
        world_aabb: (Vec3, Vec3),
        foot_pos: Vec3,
        actor_radius: f32,
        actor_height: f32,
    ) -> bool {
        if !foot_pos.is_finite() {
            return false;
        }
        let r = safe_f32(actor_radius, 0.25).clamp(0.0, 4.0);
        let h = safe_f32(actor_height, 0.0).clamp(0.0, 12.0);

        // World-space AABB broadphase early rejection (6 float comparisons)
        let (tmin, tmax) = world_aabb;
        let pad = r + 1e-3;
        if foot_pos.x + pad < tmin.x
            || foot_pos.x - pad > tmax.x
            || foot_pos.z + pad < tmin.z
            || foot_pos.z - pad > tmax.z
            || foot_pos.y + h + pad < tmin.y
            || foot_pos.y - pad > tmax.y
        {
            return false;
        }

        let y0 = r.min(h * 0.5);
        let y1 = (h - r).max(y0);
        let span_y = (y1 - y0).max(0.0);
        let num_samples = if h <= 0.05 {
            1usize
        } else {
            ((span_y / (r.max(0.2) * 1.5)).ceil() as usize + 1).clamp(3, 8)
        };

        for i in 0..num_samples {
            let t = if num_samples == 1 {
                0.0
            } else {
                i as f32 / (num_samples - 1) as f32
            };
            let wp = foot_pos + Vec3::Y * (y0 + span_y * t);
            let lp = inv_global.transform_point3(wp);
            if !lp.is_finite() {
                continue;
            }
            let d = self.shape.signed_distance_local(lp);
            if d <= 0.0 {
                return true;
            }
            if r > 1e-4 && d.is_finite() {
                // Project `lp` onto the local trigger boundary and measure TRUE world distance!
                let eps = 1e-3;
                let gx = self.shape.signed_distance_local(lp + Vec3::X * eps)
                    - self.shape.signed_distance_local(lp - Vec3::X * eps);
                let gy = self.shape.signed_distance_local(lp + Vec3::Y * eps)
                    - self.shape.signed_distance_local(lp - Vec3::Y * eps);
                let gz = self.shape.signed_distance_local(lp + Vec3::Z * eps)
                    - self.shape.signed_distance_local(lp - Vec3::Z * eps);
                let n = Vec3::new(gx, gy, gz).normalize_or_zero();
                if n.is_finite() && n.length_squared() > 0.25 {
                    let local_delta = n * d;
                    let world_dist = trigger_global.transform_vector3(local_delta).length();
                    if world_dist <= r {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Test if a world-space actor capsule (`foot_pos`, `actor_radius`, `actor_height`) overlaps this trigger.
    /// Uses true world-space surface distance so thin/non-uniformly scaled triggers never inflate horizontally!
    pub fn overlaps_actor(
        &self,
        trigger_global: Mat4,
        foot_pos: Vec3,
        actor_radius: f32,
        actor_height: f32,
    ) -> bool {
        let Some(aabb) = self.world_aabb(trigger_global) else {
            return false;
        };
        let inv = trigger_global.inverse();
        self.overlaps_actor_with_inv(trigger_global, inv, aabb, foot_pos, actor_radius, actor_height)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerEventKind {
    Enter,
    Stay,
    Exit,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TriggerEvent {
    pub trigger_id: u64,
    pub other_id: u64,
    pub kind: TriggerEventKind,
    pub dt: f32,
}

#[derive(Clone, Debug)]
pub struct TriggerCandidate {
    pub entity_id: u64,
    pub pos: Vec3,
    pub radius: f32,
    pub height: f32,
    /// Combined ECS `Tags` + GAS `GameplayTag` strings.
    pub tags: Vec<String>,
    pub is_dynamic_actor: bool,
}

/// Evaluate one `TriggerVolumeComp` against all active candidates for a tick, emitting deterministic
/// `Enter` / `Stay` / `Exit` transitions.
pub fn step_trigger_volume(
    trigger_id: u64,
    comp: &mut TriggerVolumeComp,
    trigger_global: Mat4,
    candidates: &[TriggerCandidate],
    dt: f32,
) -> Vec<TriggerEvent> {
    comp.sanitize();
    let dt = if dt.is_finite() && dt > 0.0 {
        dt.clamp(1e-4, 10.0)
    } else {
        1.0 / 60.0
    };
    comp.runtime.cooldown_remaining = (comp.runtime.cooldown_remaining - dt).max(0.0);

    let mut events = Vec::new();

    // If disabled, emit clean Exit for all currently tracked occupants and stop tracking
    if !comp.enabled {
        let prev: Vec<u64> = comp.runtime.overlapping.iter().copied().collect();
        comp.runtime.overlapping.clear();
        for other_id in prev {
            events.push(TriggerEvent {
                trigger_id,
                other_id,
                kind: TriggerEventKind::Exit,
                dt,
            });
        }
        return events;
    }

    let mut current_inside = BTreeSet::new();
    if let Some(world_aabb) = comp.world_aabb(trigger_global) {
        let inv_global = trigger_global.inverse();
        let (tmin, tmax) = world_aabb;
        for cand in candidates {
            if cand.entity_id == trigger_id {
                continue;
            }
            if comp.filter_tags.is_empty() && !comp.detect_all_entities && !cand.is_dynamic_actor {
                continue;
            }
            // Fast world-AABB broadphase reject BEFORE tag string scan and local SDF sampling!
            let r = safe_f32(cand.radius, 0.25).clamp(0.0, 4.0);
            let h = safe_f32(cand.height, 0.0).clamp(0.0, 12.0);
            let pad = r + 1e-3;
            if !cand.pos.is_finite()
                || cand.pos.x + pad < tmin.x
                || cand.pos.x - pad > tmax.x
                || cand.pos.z + pad < tmin.z
                || cand.pos.z - pad > tmax.z
                || cand.pos.y + h + pad < tmin.y
                || cand.pos.y - pad > tmax.y
            {
                continue;
            }
            if !comp.filter_tags.is_empty() {
                let matches = comp.filter_tags.iter().any(|ft| {
                    cand.tags
                        .iter()
                        .any(|ct| ct.eq_ignore_ascii_case(ft))
                });
                if !matches {
                    continue;
                }
            }

            if comp.overlaps_actor_with_inv(
                trigger_global,
                inv_global,
                world_aabb,
                cand.pos,
                cand.radius,
                cand.height,
            ) {
                current_inside.insert(cand.entity_id);
            }
        }
    }

    // 1. Exits (previously inside, no longer inside or despawned)
    let exited: Vec<u64> = comp
        .runtime
        .overlapping
        .difference(&current_inside)
        .copied()
        .collect();
    for other_id in exited {
        comp.runtime.overlapping.remove(&other_id);
        events.push(TriggerEvent {
            trigger_id,
            other_id,
            kind: TriggerEventKind::Exit,
            dt,
        });
    }

    // 2. Stays (still inside)
    let stayed: Vec<u64> = comp
        .runtime
        .overlapping
        .intersection(&current_inside)
        .copied()
        .collect();
    for other_id in stayed {
        events.push(TriggerEvent {
            trigger_id,
            other_id,
            kind: TriggerEventKind::Stay,
            dt,
        });
    }

    // 3. Enters (newly inside, gated by one_shot / max_triggers / cooldown)
    let entered: Vec<u64> = current_inside
        .difference(&comp.runtime.overlapping)
        .copied()
        .collect();
    for other_id in entered {
        if comp.is_exhausted() || comp.runtime.cooldown_remaining > 0.0 {
            continue;
        }
        comp.runtime.overlapping.insert(other_id);
        comp.runtime.trigger_count = comp.runtime.trigger_count.saturating_add(1);
        comp.runtime.fired_once = true;
        if comp.cooldown > 0.0 {
            comp.runtime.cooldown_remaining = comp.cooldown;
        }
        events.push(TriggerEvent {
            trigger_id,
            other_id,
            kind: TriggerEventKind::Enter,
            dt,
        });
    }

    events
}
