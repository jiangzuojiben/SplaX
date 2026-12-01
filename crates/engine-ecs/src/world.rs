use crate::components::*;
use glam::Mat4;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SceneMeta {
    pub name: String,
    pub default_res: f32,
    pub default_palette: Option<String>,
    pub background: [f32; 3],
}

impl Default for SceneMeta {
    fn default() -> Self {
        Self {
            name: "Untitled Scene".to_string(),
            default_res: 0.105,
            default_palette: Some("Endesga-32".to_string()),
            background: [0.11, 0.15, 0.26],
        }
    }
}

fn default_active_true() -> bool {
    true
}

/// Complete serializable blueprint for spawning/cloning/patching an ECS entity.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EntityBlueprint {
    #[serde(default)]
    pub id: Option<EntityId>,
    pub name: String,
    #[serde(default = "default_active_true")]
    pub active: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub transform: Transform,
    #[serde(default)]
    pub parent: Option<EntityId>,
    #[serde(default)]
    pub solid: Option<engine_splat::scene_script::SolidNode>,
    #[serde(default)]
    pub emitter: Option<engine_splat::scene_script::ParticleVolume>,
    #[serde(default)]
    pub mpm_body: Option<MpmBodyComp>,
    #[serde(default)]
    pub cloth: Option<ClothSheetComp>,
    #[serde(default)]
    pub force_field: Option<ForceFieldComp>,
}

/// Partial update patch applied to an existing entity (used by CLI `entity patch` & Inspector).
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct EntityPatch {
    pub name: Option<String>,
    pub active: Option<bool>,
    pub tags: Option<Vec<String>>,
    pub transform: Option<Transform>,
    pub parent: Option<Option<EntityId>>,
    pub solid: Option<Option<engine_splat::scene_script::SolidNode>>,
    pub emitter: Option<Option<engine_splat::scene_script::ParticleVolume>>,
    pub mpm_body: Option<Option<MpmBodyComp>>,
    pub cloth: Option<Option<ClothSheetComp>>,
    pub force_field: Option<Option<ForceFieldComp>>,
}

/// Lightweight structured summary returned by `query entities` and `scene inspect`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EntitySummary {
    pub id: EntityId,
    pub name: String,
    pub active: bool,
    pub active_in_hierarchy: bool,
    pub tags: Vec<String>,
    pub transform: Transform,
    pub parent: Option<EntityId>,
    pub kind_id: Option<u16>,
    pub components: Vec<String>,
}

/// Authoritative `hecs`-backed ECS world with stable persistent `EntityId` mapping,
/// hierarchy transform propagation, and O(N) lossless Edit<->Play snapshot cloning.
pub struct GameWorld {
    pub meta: SceneMeta,
    pub ecs: hecs::World,
    id_to_entity: HashMap<EntityId, hecs::Entity>,
    order: Vec<EntityId>,
    next_id: u64,
}

impl Default for GameWorld {
    fn default() -> Self {
        Self::new(SceneMeta::default())
    }
}

impl GameWorld {
    pub fn new(meta: SceneMeta) -> Self {
        Self {
            meta,
            ecs: hecs::World::new(),
            id_to_entity: HashMap::new(),
            order: Vec::new(),
            next_id: 1,
        }
    }

    pub fn entity_count(&self) -> usize {
        self.order.len()
    }

    pub fn entity_ids(&self) -> &[EntityId] {
        &self.order
    }

    pub fn hecs_entity(&self, id: EntityId) -> Option<hecs::Entity> {
        self.id_to_entity.get(&id).copied()
    }

    pub fn spawn_blueprint(&mut self, bp: EntityBlueprint) -> EntityId {
        let id = self.spawn_blueprint_deferred(bp);
        self.rebuild_children_and_transforms();
        id
    }

    fn spawn_blueprint_deferred(&mut self, mut bp: EntityBlueprint) -> EntityId {
        let id = match bp.id {
            Some(existing) if !self.id_to_entity.contains_key(&existing) => {
                self.next_id = self.next_id.max(existing.0.saturating_add(1));
                existing
            }
            _ => {
                let id = EntityId(self.next_id);
                self.next_id = self.next_id.saturating_add(1);
                id
            }
        };
        bp.id = Some(id);

        let e = self.ecs.spawn((
            id,
            Name(bp.name),
            Active(bp.active),
            EffectiveActive(bp.active),
            Tags(bp.tags),
            bp.transform,
            GlobalTransform(bp.transform.to_mat4()),
            Children::default(),
        ));
        if let Some(p) = bp.parent {
            let _ = self.ecs.insert_one(e, Parent(p));
        }
        if let Some(solid) = bp.solid {
            let _ = self.ecs.insert_one(e, SdfSolidComp(solid));
        }
        if let Some(emitter) = bp.emitter {
            let _ = self.ecs.insert_one(e, ParticleEmitterComp(emitter));
        }
        if let Some(mpm) = bp.mpm_body {
            let _ = self.ecs.insert_one(e, mpm);
        }
        if let Some(cloth) = bp.cloth {
            let _ = self.ecs.insert_one(e, cloth);
        }
        if let Some(ff) = bp.force_field {
            let _ = self.ecs.insert_one(e, ff);
        }

        self.id_to_entity.insert(id, e);
        self.order.push(id);
        id
    }

    pub fn despawn(&mut self, id: EntityId) -> Option<EntityBlueprint> {
        let bp = self.export_blueprint(id)?;
        if let Some(e) = self.id_to_entity.remove(&id) {
            let _ = self.ecs.despawn(e);
        }
        self.order.retain(|x| *x != id);
        // Clean up orphaned Parent references pointing to the deleted entity
        let orphans: Vec<hecs::Entity> = self
            .order
            .iter()
            .filter_map(|oid| self.id_to_entity.get(oid).copied())
            .filter(|&e| self.ecs.get::<&Parent>(e).map(|p| p.0 == id).unwrap_or(false))
            .collect();
        for oe in orphans {
            let _ = self.ecs.remove_one::<Parent>(oe);
        }
        self.rebuild_children_and_transforms();
        Some(bp)
    }

    pub fn patch_entity(&mut self, id: EntityId, patch: EntityPatch) -> Result<EntityBlueprint, String> {
        let before = self
            .export_blueprint(id)
            .ok_or_else(|| format!("Entity {} not found", id.0))?;
        let e = self.id_to_entity[&id];

        if let Some(name) = patch.name {
            let _ = self.ecs.insert_one(e, Name(name));
        }
        if let Some(active) = patch.active {
            let _ = self.ecs.insert_one(e, Active(active));
        }
        if let Some(tags) = patch.tags {
            let _ = self.ecs.insert_one(e, Tags(tags));
        }
        if let Some(tr) = patch.transform {
            let _ = self.ecs.insert_one(e, tr);
            // Keep SdfSolidComp position/rotation/scale synchronized when transform is patched
            if let Ok(mut solid) = self.ecs.get::<&mut SdfSolidComp>(e) {
                solid.0.pos = tr.pos;
                solid.0.rot_deg = tr.rot_deg;
                solid.0.scale = tr.scale;
            }
            if let Ok(mut em) = self.ecs.get::<&mut ParticleEmitterComp>(e) {
                em.0.center = tr.pos;
            }
        }
        if let Some(parent_opt) = patch.parent {
            match parent_opt {
                Some(p) if p != id => {
                    let _ = self.ecs.insert_one(e, Parent(p));
                }
                _ => {
                    let _ = self.ecs.remove_one::<Parent>(e);
                }
            }
        }
        if let Some(solid_opt) = patch.solid {
            match solid_opt {
                Some(s) => {
                    let tr = Transform {
                        pos: s.pos,
                        rot_deg: s.rot_deg,
                        scale: s.scale,
                    };
                    let _ = self.ecs.insert_one(e, tr);
                    let _ = self.ecs.insert_one(e, SdfSolidComp(s));
                }
                None => {
                    let _ = self.ecs.remove_one::<SdfSolidComp>(e);
                }
            }
        }
        if let Some(em_opt) = patch.emitter {
            match em_opt {
                Some(em) => {
                    let _ = self.ecs.insert_one(e, ParticleEmitterComp(em));
                }
                None => {
                    let _ = self.ecs.remove_one::<ParticleEmitterComp>(e);
                }
            }
        }
        if let Some(mpm_opt) = patch.mpm_body {
            match mpm_opt {
                Some(mpm) => {
                    let _ = self.ecs.insert_one(e, mpm);
                }
                None => {
                    let _ = self.ecs.remove_one::<MpmBodyComp>(e);
                }
            }
        }
        if let Some(cloth_opt) = patch.cloth {
            match cloth_opt {
                Some(c) => {
                    let _ = self.ecs.insert_one(e, c);
                }
                None => {
                    let _ = self.ecs.remove_one::<ClothSheetComp>(e);
                }
            }
        }
        if let Some(ff_opt) = patch.force_field {
            match ff_opt {
                Some(ff) => {
                    let _ = self.ecs.insert_one(e, ff);
                }
                None => {
                    let _ = self.ecs.remove_one::<ForceFieldComp>(e);
                }
            }
        }

        self.rebuild_children_and_transforms();
        Ok(before)
    }

    pub fn export_blueprint(&self, id: EntityId) -> Option<EntityBlueprint> {
        let e = *self.id_to_entity.get(&id)?;
        let name = self.ecs.get::<&Name>(e).map(|n| n.0.clone()).unwrap_or_default();
        let active = self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
        let tags = self.ecs.get::<&Tags>(e).map(|t| t.0.clone()).unwrap_or_default();
        let transform = self.ecs.get::<&Transform>(e).map(|t| *t).unwrap_or_default();
        let parent = self.ecs.get::<&Parent>(e).ok().map(|p| p.0);
        let solid = self.ecs.get::<&SdfSolidComp>(e).ok().map(|s| s.0.clone());
        let emitter = self.ecs.get::<&ParticleEmitterComp>(e).ok().map(|em| em.0.clone());
        let mpm_body = self.ecs.get::<&MpmBodyComp>(e).ok().map(|m| (*m).clone());
        let cloth = self.ecs.get::<&ClothSheetComp>(e).ok().map(|c| (*c).clone());
        let force_field = self.ecs.get::<&ForceFieldComp>(e).ok().map(|f| (*f).clone());

        Some(EntityBlueprint {
            id: Some(id),
            name,
            active,
            tags,
            transform,
            parent,
            solid,
            emitter,
            mpm_body,
            cloth,
            force_field,
        })
    }

    pub fn is_self_active(&self, id: EntityId) -> bool {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&Active>(e).ok().map(|a| a.0))
            .unwrap_or(true)
    }

    pub fn is_effective_active(&self, id: EntityId) -> bool {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&EffectiveActive>(e).ok().map(|a| a.0))
            .unwrap_or(true)
    }

    pub fn children_of(&self, id: EntityId) -> Vec<EntityId> {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&Children>(e).ok().map(|c| c.0.clone()))
            .unwrap_or_default()
    }

    /// Returns true if `candidate` is `ancestor` itself or any descendant of `ancestor` (cycle guard).
    pub fn is_same_or_descendant(&self, candidate: EntityId, ancestor: EntityId) -> bool {
        if candidate == ancestor {
            return true;
        }
        let mut cur = candidate;
        for _ in 0..64 {
            let Some(&e) = self.id_to_entity.get(&cur) else {
                break;
            };
            let Ok(p) = self.ecs.get::<&Parent>(e) else {
                break;
            };
            if p.0 == ancestor {
                return true;
            }
            cur = p.0;
        }
        false
    }

    pub fn export_all_blueprints(&self) -> Vec<EntityBlueprint> {
        self.order
            .iter()
            .filter_map(|&id| self.export_blueprint(id))
            .collect()
    }

    /// Exact lossless O(N) clone for Edit -> Play snapshotting.
    pub fn clone_snapshot(&self) -> Self {
        let mut cloned = Self::new(self.meta.clone());
        for bp in self.export_all_blueprints() {
            cloned.spawn_blueprint_deferred(bp);
        }
        cloned.next_id = self.next_id;
        cloned.rebuild_children_and_transforms();
        cloned
    }

    pub fn spawn_batch(&mut self, blueprints: impl IntoIterator<Item = EntityBlueprint>) {
        for bp in blueprints {
            self.spawn_blueprint_deferred(bp);
        }
        self.rebuild_children_and_transforms();
    }

    pub fn entity_summary(&self, id: EntityId) -> Option<EntitySummary> {
        let bp = self.export_blueprint(id)?;
        let mut components = vec!["Transform".to_string()];
        let mut kind_id = None;
        if let Some(ref s) = bp.solid {
            components.push("SdfSolid".to_string());
            kind_id = Some(s.kind_id);
        }
        if let Some(ref em) = bp.emitter {
            components.push("ParticleEmitter".to_string());
            kind_id = kind_id.or(Some(em.kind_id));
        }
        if let Some(ref m) = bp.mpm_body {
            components.push(format!("MpmBody({:?})", m.material));
        }
        if let Some(ref c) = bp.cloth {
            components.push("ClothSheet".to_string());
            kind_id = kind_id.or(Some(c.kind_id));
        }
        if bp.force_field.is_some() {
            components.push("ForceField".to_string());
        }
        let active_in_hierarchy = self.is_effective_active(id);
        Some(EntitySummary {
            id,
            name: bp.name,
            active: bp.active,
            active_in_hierarchy,
            tags: bp.tags,
            transform: bp.transform,
            parent: bp.parent,
            kind_id,
            components,
        })
    }

    pub fn list_entities(&self, tag_filter: Option<&str>) -> Vec<EntitySummary> {
        self.order
            .iter()
            .filter_map(|&id| self.entity_summary(id))
            .filter(|s| {
                tag_filter
                    .map(|t| s.tags.iter().any(|x| x.eq_ignore_ascii_case(t)))
                    .unwrap_or(true)
            })
            .collect()
    }

    pub fn find_by_kind_id(&self, kind_id: u16) -> Option<EntitySummary> {
        self.order
            .iter()
            .filter_map(|&id| self.entity_summary(id))
            .find(|s| s.kind_id == Some(kind_id))
    }

    /// Recompute `Children` links and propagate `Transform` -> `GlobalTransform` and `Active` -> `EffectiveActive` top-down (cycle-safe).
    pub fn rebuild_children_and_transforms(&mut self) {
        let mut child_map: HashMap<EntityId, Vec<EntityId>> = HashMap::new();
        let mut local_map: HashMap<EntityId, Mat4> = HashMap::new();
        let mut active_map: HashMap<EntityId, bool> = HashMap::new();
        let mut parent_map: HashMap<EntityId, EntityId> = HashMap::new();

        for &id in &self.order {
            if let Some(&e) = self.id_to_entity.get(&id) {
                let local = self
                    .ecs
                    .get::<&Transform>(e)
                    .map(|t| t.to_mat4())
                    .unwrap_or(Mat4::IDENTITY);
                local_map.insert(id, local);
                let act = self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
                active_map.insert(id, act);
                if let Ok(p) = self.ecs.get::<&Parent>(e) {
                    if self.id_to_entity.contains_key(&p.0) && p.0 != id {
                        parent_map.insert(id, p.0);
                        child_map.entry(p.0).or_default().push(id);
                    }
                }
            }
        }

        let mut global_map: HashMap<EntityId, Mat4> = HashMap::new();
        let mut eff_active_map: HashMap<EntityId, bool> = HashMap::new();
        for &id in &self.order {
            let mut chain = vec![id];
            let mut cur = id;
            let mut depth = 0;
            while let Some(&p) = parent_map.get(&cur) {
                if depth > 64 || chain.contains(&p) {
                    break;
                }
                chain.push(p);
                cur = p;
                depth += 1;
            }
            let mut m = Mat4::IDENTITY;
            let mut eff_active = true;
            for node in chain.into_iter().rev() {
                if let Some(&lm) = local_map.get(&node) {
                    m *= lm;
                }
                if !active_map.get(&node).copied().unwrap_or(true) {
                    eff_active = false;
                }
            }
            global_map.insert(id, m);
            eff_active_map.insert(id, eff_active);
        }

        for &id in &self.order {
            if let Some(&e) = self.id_to_entity.get(&id) {
                if let Ok(mut g) = self.ecs.get::<&mut GlobalTransform>(e) {
                    g.0 = global_map.get(&id).copied().unwrap_or(Mat4::IDENTITY);
                }
                if let Ok(mut ea) = self.ecs.get::<&mut EffectiveActive>(e) {
                    ea.0 = eff_active_map.get(&id).copied().unwrap_or(true);
                }
                if let Ok(mut ch) = self.ecs.get::<&mut Children>(e) {
                    ch.0 = child_map.remove(&id).unwrap_or_default();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn hierarchy_propagates_global_transform_and_snapshot_is_lossless() {
        let mut world = GameWorld::default();
        let parent = world.spawn_blueprint(EntityBlueprint {
            id: None,
            name: "Parent".into(),
            active: true,
            tags: vec!["root".into()],
            transform: Transform {
                pos: [2.0, 0.0, 0.0],
                ..Default::default()
            },
            parent: None,
            solid: None,
            emitter: None,
            mpm_body: None,
            cloth: None,
            force_field: None,
        });
        let child = world.spawn_blueprint(EntityBlueprint {
            id: None,
            name: "Child".into(),
            active: true,
            tags: vec!["prop".into()],
            transform: Transform {
                pos: [0.0, 3.0, 0.0],
                ..Default::default()
            },
            parent: Some(parent),
            solid: None,
            emitter: None,
            mpm_body: None,
            cloth: None,
            force_field: None,
        });

        let ce = world.hecs_entity(child).unwrap();
        let g = world.ecs.get::<&GlobalTransform>(ce).unwrap().0;
        let world_pos = g.transform_point3(Vec3::ZERO);
        assert!((world_pos - Vec3::new(2.0, 3.0, 0.0)).length() < 1e-5);

        // Disabling parent cascades effective_active to child while preserving child.active == true
        world
            .patch_entity(
                parent,
                EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!world.is_self_active(parent));
        assert!(!world.is_effective_active(parent));
        assert!(world.is_self_active(child));
        assert!(!world.is_effective_active(child));

        // Re-enabling parent restores child automatically
        world
            .patch_entity(
                parent,
                EntityPatch {
                    active: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(world.is_effective_active(child));

        // Snapshot clone + mutate play copy without affecting edit world
        let mut play = world.clone_snapshot();
        play.patch_entity(
            child,
            EntityPatch {
                transform: Some(Transform {
                    pos: [10.0, 0.0, 0.0],
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(world.export_blueprint(child).unwrap().transform.pos, [0.0, 3.0, 0.0]);
        assert_eq!(play.export_blueprint(child).unwrap().transform.pos, [10.0, 0.0, 0.0]);
    }
}
