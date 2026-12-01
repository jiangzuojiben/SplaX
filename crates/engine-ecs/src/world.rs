use crate::components::*;
use crate::registry::ComponentData;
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

/// Complete serializable blueprint for spawning/cloning/patching an ECS entity using orthogonal components.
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splat_asset: Option<SplatAssetRefComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sdf: Option<ProceduralSdfComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub csg_group: Option<CsgGroupComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub particle_volume: Option<ParticleVolumeComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloth: Option<ClothSheetComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<PixelMaterialComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim: Option<ProceduralAnimComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mpm_body: Option<MpmBodyComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_field: Option<ForceFieldComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directional_light: Option<DirectionalLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_light: Option<PointLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spot_light: Option<SpotLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rect_light: Option<RectLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_light: Option<SkyLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<CameraComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ability_system: Option<AbilitySystemComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<ScriptComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume: Option<VolumeComp>,
    /// Optional dynamic tagged component list (merged automatically on spawn so scenes can use
    /// either concise tagged `components: [...]` or flat typed fields interchangeably).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<ComponentData>,
}

impl Default for EntityBlueprint {
    fn default() -> Self {
        Self {
            id: None,
            name: "Entity".to_string(),
            active: true,
            tags: Vec::new(),
            transform: Transform::default(),
            parent: None,
            splat_asset: None,
            sdf: None,
            csg_group: None,
            particle_volume: None,
            cloth: None,
            material: None,
            anim: None,
            mpm_body: None,
            force_field: None,
            directional_light: None,
            point_light: None,
            spot_light: None,
            rect_light: None,
            sky_light: None,
            camera: None,
            ability_system: None,
            script: None,
            volume: None,
            components: Vec::new(),
        }
    }
}

/// Partial update patch applied to an existing entity (used by CLI `entity patch` & Inspector).
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct EntityPatch {
    pub name: Option<String>,
    pub active: Option<bool>,
    pub tags: Option<Vec<String>>,
    pub transform: Option<Transform>,
    pub parent: Option<Option<EntityId>>,
    pub splat_asset: Option<Option<SplatAssetRefComp>>,
    pub sdf: Option<Option<ProceduralSdfComp>>,
    pub csg_group: Option<Option<CsgGroupComp>>,
    pub particle_volume: Option<Option<ParticleVolumeComp>>,
    pub cloth: Option<Option<ClothSheetComp>>,
    pub material: Option<Option<PixelMaterialComp>>,
    pub anim: Option<Option<ProceduralAnimComp>>,
    pub mpm_body: Option<Option<MpmBodyComp>>,
    pub force_field: Option<Option<ForceFieldComp>>,
    pub directional_light: Option<Option<DirectionalLightComp>>,
    pub point_light: Option<Option<PointLightComp>>,
    pub spot_light: Option<Option<SpotLightComp>>,
    pub rect_light: Option<Option<RectLightComp>>,
    pub sky_light: Option<Option<SkyLightComp>>,
    pub camera: Option<Option<CameraComp>>,
    pub ability_system: Option<Option<AbilitySystemComp>>,
    pub script: Option<Option<ScriptComp>>,
    pub volume: Option<Option<VolumeComp>>,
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
/// hierarchy transform & activation propagation, and O(N) lossless Edit<->Play snapshot cloning.
pub struct GameWorld {
    pub meta: SceneMeta,
    pub volumetric_fog: Option<engine_core::render_settings::VolumetricFogSettings>,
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
            volumetric_fog: None,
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
        if !bp.components.is_empty() {
            let dyn_comps = std::mem::take(&mut bp.components);
            bp.apply_components(dyn_comps);
        }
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
        if let Some(sa) = bp.splat_asset {
            let _ = self.ecs.insert_one(e, sa);
        }
        if let Some(sdf) = bp.sdf {
            let _ = self.ecs.insert_one(e, sdf);
        }
        if let Some(cg) = bp.csg_group {
            let _ = self.ecs.insert_one(e, cg);
        }
        if let Some(pv) = bp.particle_volume {
            let _ = self.ecs.insert_one(e, pv);
        }
        if let Some(cloth) = bp.cloth {
            let _ = self.ecs.insert_one(e, cloth);
        }
        if let Some(mat) = bp.material {
            let _ = self.ecs.insert_one(e, mat);
        }
        if let Some(anim) = bp.anim {
            let _ = self.ecs.insert_one(e, anim);
        }
        if let Some(mpm) = bp.mpm_body {
            let _ = self.ecs.insert_one(e, mpm);
        }
        if let Some(ff) = bp.force_field {
            let _ = self.ecs.insert_one(e, ff);
        }
        if let Some(dl) = bp.directional_light {
            let _ = self.ecs.insert_one(e, dl);
        }
        if let Some(pl) = bp.point_light {
            let _ = self.ecs.insert_one(e, pl);
        }
        if let Some(sl) = bp.spot_light {
            let _ = self.ecs.insert_one(e, sl);
        }
        if let Some(rl) = bp.rect_light {
            let _ = self.ecs.insert_one(e, rl);
        }
        if let Some(sky) = bp.sky_light {
            let _ = self.ecs.insert_one(e, sky);
        }
        if let Some(cam) = bp.camera {
            let _ = self.ecs.insert_one(e, cam);
        }
        if let Some(asc) = bp.ability_system {
            let _ = self.ecs.insert_one(e, asc);
        }
        if let Some(sc) = bp.script {
            let _ = self.ecs.insert_one(e, sc);
        }
        if let Some(vol) = bp.volume {
            let _ = self.ecs.insert_one(e, vol);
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
        }
        if let Some(parent_opt) = patch.parent {
            match parent_opt {
                Some(p) if p != id && !self.is_same_or_descendant(p, id) => {
                    let _ = self.ecs.insert_one(e, Parent(p));
                }
                None => {
                    let _ = self.ecs.remove_one::<Parent>(e);
                }
                _ => {}
            }
        }
        apply_opt_comp(&mut self.ecs, e, patch.splat_asset);
        apply_opt_comp(&mut self.ecs, e, patch.sdf);
        apply_opt_comp(&mut self.ecs, e, patch.csg_group);
        apply_opt_comp(&mut self.ecs, e, patch.particle_volume);
        apply_opt_comp(&mut self.ecs, e, patch.cloth);
        apply_opt_comp(&mut self.ecs, e, patch.material);
        apply_opt_comp(&mut self.ecs, e, patch.anim);
        apply_opt_comp(&mut self.ecs, e, patch.mpm_body);
        apply_opt_comp(&mut self.ecs, e, patch.force_field);
        apply_opt_comp(&mut self.ecs, e, patch.directional_light);
        apply_opt_comp(&mut self.ecs, e, patch.point_light);
        apply_opt_comp(&mut self.ecs, e, patch.spot_light);
        apply_opt_comp(&mut self.ecs, e, patch.rect_light);
        apply_opt_comp(&mut self.ecs, e, patch.sky_light);
        apply_opt_comp(&mut self.ecs, e, patch.camera);
        apply_opt_comp(&mut self.ecs, e, patch.ability_system);
        apply_opt_comp(&mut self.ecs, e, patch.script);
        apply_opt_comp(&mut self.ecs, e, patch.volume);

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
        let splat_asset = self.ecs.get::<&SplatAssetRefComp>(e).ok().map(|c| (*c).clone());
        let sdf = self.ecs.get::<&ProceduralSdfComp>(e).ok().map(|c| (*c).clone());
        let csg_group = self.ecs.get::<&CsgGroupComp>(e).ok().map(|c| (*c).clone());
        let particle_volume = self.ecs.get::<&ParticleVolumeComp>(e).ok().map(|c| (*c).clone());
        let cloth = self.ecs.get::<&ClothSheetComp>(e).ok().map(|c| (*c).clone());
        let material = self.ecs.get::<&PixelMaterialComp>(e).ok().map(|c| (*c).clone());
        let anim = self.ecs.get::<&ProceduralAnimComp>(e).ok().map(|c| *c);
        let mpm_body = self.ecs.get::<&MpmBodyComp>(e).ok().map(|c| (*c).clone());
        let force_field = self.ecs.get::<&ForceFieldComp>(e).ok().map(|c| (*c).clone());
        let directional_light = self
            .ecs
            .get::<&DirectionalLightComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let point_light = self.ecs.get::<&PointLightComp>(e).ok().map(|c| (*c).clone());
        let spot_light = self.ecs.get::<&SpotLightComp>(e).ok().map(|c| (*c).clone());
        let rect_light = self.ecs.get::<&RectLightComp>(e).ok().map(|c| (*c).clone());
        let sky_light = self.ecs.get::<&SkyLightComp>(e).ok().map(|c| (*c).clone());
        let camera = self.ecs.get::<&CameraComp>(e).ok().map(|c| (*c).clone());
        let ability_system = self
            .ecs
            .get::<&AbilitySystemComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let script = self.ecs.get::<&ScriptComp>(e).ok().map(|c| (*c).clone());
        let volume = self.ecs.get::<&VolumeComp>(e).ok().map(|c| (*c).clone());

        Some(EntityBlueprint {
            id: Some(id),
            name,
            active,
            tags,
            transform,
            parent,
            splat_asset,
            sdf,
            csg_group,
            particle_volume,
            cloth,
            material,
            anim,
            mpm_body,
            force_field,
            directional_light,
            point_light,
            spot_light,
            rect_light,
            sky_light,
            camera,
            ability_system,
            script,
            volume,
            components: Vec::new(),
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

    pub fn parent_of(&self, id: EntityId) -> Option<EntityId> {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&Parent>(e).ok().map(|p| p.0))
    }

    /// Returns true if this entity's direct parent is a `CsgGroupComp` container.
    pub fn has_csg_group_parent(&self, id: EntityId) -> bool {
        self.parent_of(id)
            .and_then(|pid| self.hecs_entity(pid))
            .map(|pe| self.ecs.get::<&CsgGroupComp>(pe).is_ok())
            .unwrap_or(false)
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
        cloned.volumetric_fog = self.volumetric_fog.clone();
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
        if bp.splat_asset.is_some() {
            components.push("SplatAsset".to_string());
        }
        if bp.csg_group.is_some() {
            components.push("CsgGroup".to_string());
        }
        if bp.sdf.is_some() {
            components.push("ProceduralSdf".to_string());
        }
        if bp.particle_volume.is_some() {
            components.push("ParticleVolume".to_string());
        }
        if bp.cloth.is_some() {
            components.push("ClothSheet".to_string());
        }
        if bp.material.is_some() {
            components.push("PixelMaterial".to_string());
        }
        if bp.anim.is_some() {
            components.push("ProceduralAnim".to_string());
        }
        if let Some(ref m) = bp.mpm_body {
            components.push(format!("MpmBody({:?})", m.material));
        }
        if bp.force_field.is_some() {
            components.push("ForceField".to_string());
        }
        if bp.directional_light.is_some() {
            components.push("DirectionalLight".to_string());
        }
        if bp.point_light.is_some() {
            components.push("PointLight".to_string());
        }
        if bp.spot_light.is_some() {
            components.push("SpotLight".to_string());
        }
        if bp.rect_light.is_some() {
            components.push("RectLight".to_string());
        }
        if bp.sky_light.is_some() {
            components.push("SkyLight".to_string());
        }
        if bp.camera.is_some() {
            components.push("Camera".to_string());
        }
        if bp.ability_system.is_some() {
            components.push("AbilitySystem".to_string());
        }
        if bp.script.is_some() {
            components.push("Script".to_string());
        }
        if bp.volume.is_some() {
            components.push("Volume".to_string());
        }
        let kind_id = bp.material.as_ref().map(|m| m.outline_group_id);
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

    /// CPU Beer-Lambert volumetric density query at `world_pos` across all active `VolumeComp` entities.
    pub fn sample_volume_density(&self, world_pos: glam::Vec3) -> f32 {
        let vols: Vec<(EntityId, Mat4, VolumeComp)> = self
            .entity_ids()
            .iter()
            .filter(|&&id| self.is_effective_active(id))
            .filter_map(|&id| {
                let e = self.hecs_entity(id)?;
                let vc = self.ecs.get::<&VolumeComp>(e).ok()?;
                if !vc.enabled {
                    return None;
                }
                let model = self
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                Some((id, model, (*vc).clone()))
            })
            .collect();
        sample_volumes_density_cpu(&vols, world_pos)
    }

    /// CPU Beer-Lambert line-of-sight transmittance raycast between `from` and `to` across all active
    /// `VolumeComp` entities (007-style stealth smoke LOS blocking, Smolder Slide 24).
    /// Returns `(transmittance_0_to_1, total_optical_depth, densest_hit_entity)`.
    pub fn raycast_volume_transmittance(
        &self,
        from: glam::Vec3,
        to: glam::Vec3,
    ) -> (f32, f32, Option<EntityId>) {
        let vols: Vec<(EntityId, Mat4, VolumeComp)> = self
            .entity_ids()
            .iter()
            .filter(|&&id| self.is_effective_active(id))
            .filter_map(|&id| {
                let e = self.hecs_entity(id)?;
                let vc = self.ecs.get::<&VolumeComp>(e).ok()?;
                if !vc.enabled {
                    return None;
                }
                let model = self
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                Some((id, model, (*vc).clone()))
            })
            .collect();
        raycast_volumes_transmittance_cpu(&vols, from, to)
    }
}

/// Evaluate smooth analytical CPU density in `[0, 1]` inside a volume's local `[-0.5, 0.5]^3` OBB.
pub fn eval_volume_local_density_cpu(vc: &VolumeComp, lp: glam::Vec3) -> f32 {
    if lp.x.abs() > 0.5 || lp.y.abs() > 0.5 || lp.z.abs() > 0.5 {
        return 0.0;
    }
    match &vc.source {
        VolumeSourceKind::Procedural {
            shape,
            edge_softness,
            ..
        } => {
            let soft = edge_softness.clamp(0.02, 0.48);
            let sdf = match shape {
                VolumeProceduralShape::Sphere => lp.length() - 0.46,
                VolumeProceduralShape::Box => {
                    let q = lp.abs() - glam::Vec3::splat(0.45);
                    q.max(glam::Vec3::ZERO).length() + q.max_element().min(0.0)
                }
                VolumeProceduralShape::Cylinder => {
                    let r = glam::Vec2::new(lp.x, lp.z).length() - 0.44;
                    let y = lp.y.abs() - 0.46;
                    r.max(y)
                }
                VolumeProceduralShape::Plume => {
                    let h = (lp.y + 0.5).clamp(0.0, 1.0);
                    let r_max = 0.46 * (1.0 - 0.72 * h);
                    glam::Vec2::new(lp.x, lp.z).length() - r_max
                }
            };
            let t = ((-sdf) / soft).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        VolumeSourceKind::SparseAsset { .. }
        | VolumeSourceKind::FluidSim { .. }
        | VolumeSourceKind::MpmInject { .. } => {
            let r = (lp.length() / 0.48).clamp(0.0, 1.0);
            let falloff = 1.0 - r * r;
            falloff * falloff
        }
    }
}

/// Sample total volumetric density at `world_pos` across a list of `(EntityId, ModelMatrix, VolumeComp)`.
pub fn sample_volumes_density_cpu(
    vols: &[(EntityId, Mat4, VolumeComp)],
    world_pos: glam::Vec3,
) -> f32 {
    let mut total = 0.0f32;
    for (_, model, vc) in vols {
        if !vc.enabled || vc.density_scale <= 1e-5 || model.determinant().abs() <= 1e-8 {
            continue;
        }
        let lp = model.inverse().transform_point3(world_pos);
        total += eval_volume_local_density_cpu(vc, lp) * vc.density_scale;
    }
    total
}

/// Integrate Beer-Lambert transmittance `T = exp(-tau)` along segment `from -> to` across active volumes.
pub fn raycast_volumes_transmittance_cpu(
    vols: &[(EntityId, Mat4, VolumeComp)],
    from: glam::Vec3,
    to: glam::Vec3,
) -> (f32, f32, Option<EntityId>) {
    let delta = to - from;
    let seg_len = delta.length();
    if seg_len <= 1e-5 {
        return (1.0, 0.0, None);
    }
    let rd = delta / seg_len;
    let mut total_tau = 0.0f32;
    let mut max_tau = 0.0f32;
    let mut hit_entity = None;

    for (eid, model, vc) in vols {
        if !vc.enabled || vc.density_scale <= 1e-5 || model.determinant().abs() <= 1e-8 {
            continue;
        }
        let inv = model.inverse();
        let l_ro = inv.transform_point3(from);
        let l_rd = inv.transform_vector3(rd);

        let safe = glam::Vec3::new(
            if l_rd.x.abs() < 1e-7 { 1e-7 } else { l_rd.x },
            if l_rd.y.abs() < 1e-7 { 1e-7 } else { l_rd.y },
            if l_rd.z.abs() < 1e-7 { 1e-7 } else { l_rd.z },
        );
        let inv_rd = glam::Vec3::ONE / safe;
        let t0 = (glam::Vec3::splat(-0.5) - l_ro) * inv_rd;
        let t1 = (glam::Vec3::splat(0.5) - l_ro) * inv_rd;
        let tmin = t0.min(t1).max_element().max(0.0);
        let tmax = t0.max(t1).min_element().min(seg_len);
        if tmax <= tmin + 1e-4 {
            continue;
        }
        let steps = 24usize;
        let dt = (tmax - tmin) / (steps as f32);
        let sigma_mul = vc.density_scale * vc.absorption_scale.max(0.2);
        let mut tau = 0.0f32;
        for s in 0..steps {
            let t = tmin + (s as f32 + 0.5) * dt;
            let lp = l_ro + l_rd * t;
            tau += eval_volume_local_density_cpu(vc, lp) * sigma_mul * dt;
        }
        if tau > 1e-4 {
            total_tau += tau;
            if tau > max_tau {
                max_tau = tau;
                hit_entity = Some(*eid);
            }
        }
    }

    ((-total_tau).exp().clamp(0.0, 1.0), total_tau, hit_entity)
}

fn apply_opt_comp<T: hecs::Component>(ecs: &mut hecs::World, e: hecs::Entity, opt: Option<Option<T>>) {
    if let Some(inner) = opt {
        match inner {
            Some(val) => {
                let _ = ecs.insert_one(e, val);
            }
            None => {
                let _ = ecs.remove_one::<T>(e);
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
            name: "Parent".into(),
            tags: vec!["root".into()],
            transform: Transform {
                pos: [2.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let child = world.spawn_blueprint(EntityBlueprint {
            name: "Child".into(),
            tags: vec!["prop".into()],
            transform: Transform {
                pos: [0.0, 3.0, 0.0],
                ..Default::default()
            },
            parent: Some(parent),
            ..Default::default()
        });

        let ce = world.hecs_entity(child).unwrap();
        let g = world.ecs.get::<&GlobalTransform>(ce).unwrap().0;
        let world_pos = g.transform_point3(Vec3::ZERO);
        assert!((world_pos - Vec3::new(2.0, 3.0, 0.0)).length() < 1e-5);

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

    #[test]
    fn dynamic_component_registry_and_tagged_components_roundtrip() {
        use crate::registry::{COMPONENT_REGISTRY, ComponentData, ComponentKind, component_meta};

        assert_eq!(COMPONENT_REGISTRY.len(), 18);
        for meta in COMPONENT_REGISTRY {
            let def = ComponentData::default_for(meta.kind);
            assert_eq!(def.kind(), meta.kind);
            assert_eq!(component_meta(meta.kind).type_id, meta.type_id);
            // Verify exact serde_json tag parity + deserialize roundtrip for every registered component!
            let val = serde_json::to_value(&def).expect("serialize ComponentData");
            assert_eq!(
                val["type"].as_str(),
                Some(meta.type_id),
                "COMPONENT_REGISTRY type_id must match ComponentData serde tag for {:?}",
                meta.kind
            );
            let rt: ComponentData =
                serde_json::from_value(val).expect("deserialize ComponentData");
            assert_eq!(rt.kind(), meta.kind);
        }

        // Verify JSON roundtrip of an EntityBlueprint authored with tagged `components: [...]`
        let bp_json = serde_json::json!({
            "name": "TaggedLightCam",
            "components": [
                { "type": "directional_light", "intensity": 1.1, "ambient": 0.28 },
                { "type": "camera", "fov_y_deg": 45.0, "is_primary": true }
            ]
        });
        let bp_parsed: EntityBlueprint =
            serde_json::from_value(bp_json).expect("parse tagged EntityBlueprint");
        let mut world = GameWorld::new(SceneMeta::default());
        let id = world.spawn_blueprint(bp_parsed);
        let exported = world.export_blueprint(id).unwrap();
        assert!(exported.directional_light.is_some());
        assert!(exported.camera.is_some());
        assert!((exported.directional_light.as_ref().unwrap().intensity - 1.1).abs() < 1e-4);
        assert!((exported.camera.as_ref().unwrap().fov_y_deg - 45.0).abs() < 1e-4);
        let comps = exported.to_components();
        assert_eq!(comps.len(), 2);
        assert!(comps.iter().any(|c| c.kind() == ComponentKind::DirectionalLight));
        assert!(comps.iter().any(|c| c.kind() == ComponentKind::Camera));

        // Dynamic remove_component via EntityPatch
        world
            .patch_entity(id, EntityPatch::remove_component(ComponentKind::Camera))
            .unwrap();
        assert!(world.export_blueprint(id).unwrap().camera.is_none());
    }

    #[test]
    fn ability_system_snapshot_isolation_and_serde_strips_runtime_state() {
        use engine_gas::{DurationPolicy, GameplayEffectDef, GameplayTag};
        use std::collections::BTreeMap;

        let mut edit_world = GameWorld::new(SceneMeta::default());
        let hero = edit_world.spawn_blueprint(EntityBlueprint {
            name: "Hero".into(),
            ability_system: Some(AbilitySystemComp::combat_starter(100.0, 50.0, 20.0)),
            script: Some(ScriptComp::default()),
            ..Default::default()
        });

        let play_world = edit_world.clone_snapshot();
        {
            let e = play_world.hecs_entity(hero).unwrap();
            let mut asc = play_world.ecs.get::<&mut AbilitySystemComp>(e).unwrap();
            asc.add_loose_tag(&GameplayTag::new("State.Debuff.Stun"));
            asc.apply_effect(
                GameplayEffectDef {
                    id: "GE.TempBuff".into(),
                    duration_policy: DurationPolicy::Duration(5.0),
                    granted_tags: vec![GameplayTag::new("State.Buff.Haste")],
                    ..Default::default()
                },
                hero.0,
                hero.0,
                None,
                BTreeMap::new(),
                &[],
            );
            assert!(asc.has_tag(&GameplayTag::new("State.Debuff.Stun")));
            assert_eq!(asc.active_effects.len(), 1);
        }

        // Authoritative Edit world must remain completely untouched
        let edit_asc = edit_world.export_blueprint(hero).unwrap().ability_system.unwrap();
        assert!(!edit_asc.has_tag(&GameplayTag::new("State.Debuff.Stun")));
        assert!(edit_asc.active_effects.is_empty());

        // Serializing a blueprint with live Play state strips transient runtime fields via #[serde(skip)]
        let play_bp = play_world.export_blueprint(hero).unwrap();
        let json = serde_json::to_string(&play_bp).unwrap();
        let rt: EntityBlueprint = serde_json::from_str(&json).unwrap();
        let rt_asc = rt.ability_system.unwrap();
        assert!(rt_asc.active_effects.is_empty());
        assert!(rt_asc.active_abilities.is_empty());
    }
}
