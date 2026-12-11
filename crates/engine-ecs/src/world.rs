use crate::components::*;
use crate::registry::{ComponentRegistry, global_component_registry};
use glam::Mat4;
use schemars::JsonSchema;
use serde::de::{DeserializeOwned, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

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

/// Open, plugin-extensible serializable blueprint for spawning/cloning/exporting any ECS entity.
/// Core spatial/scene-graph fields are first-class; ALL domain & plugin components live in the
/// open `components: BTreeMap<String, serde_json::Value>` map so closed-source plugins and user
/// extensions require ZERO edits to `engine-ecs`.
///
/// Backward-compatible `Deserialize`: transparently accepts BOTH modern `{ components: { "sdf": ... } }`
/// AND legacy flat JSON/RON keys (`sdf: Some(...)`, `audio_source: Some(...)`, etc.)!
#[derive(Clone, Debug)]
pub struct EntityBlueprint {
    pub id: Option<EntityId>,
    pub name: String,
    pub active: bool,
    pub tags: Vec<String>,
    pub transform: Transform,
    pub parent: Option<EntityId>,
    pub components: BTreeMap<String, serde_json::Value>,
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
            components: BTreeMap::new(),
        }
    }
}

impl EntityBlueprint {
    pub fn with_comp<T: Serialize>(mut self, type_id: &str, value: &T) -> Self {
        self.set_comp(type_id, value);
        self
    }

    pub fn set_comp<T: Serialize>(&mut self, type_id: &str, value: &T) {
        if let Ok(v) = serde_json::to_value(value) {
            self.components.insert(type_id.to_string(), v);
        }
    }

    pub fn get_comp<T: DeserializeOwned>(&self, type_id: &str) -> Option<T> {
        let v = self.components.get(type_id)?;
        serde_json::from_value(v.clone()).ok()
    }

    pub fn has_comp(&self, type_id: &str) -> bool {
        self.components.contains_key(type_id)
    }

    pub fn remove_comp(&mut self, type_id: &str) -> Option<serde_json::Value> {
        self.components.remove(type_id)
    }
}

impl Serialize for EntityBlueprint {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut count = 5; // name, active, tags, transform, components
        if self.id.is_some() {
            count += 1;
        }
        if self.parent.is_some() {
            count += 1;
        }
        let mut map = serializer.serialize_map(Some(count))?;
        if self.id.is_some() {
            map.serialize_entry("id", &self.id)?;
        }
        map.serialize_entry("name", &self.name)?;
        map.serialize_entry("active", &self.active)?;
        map.serialize_entry("tags", &self.tags)?;
        map.serialize_entry("transform", &self.transform)?;
        if self.parent.is_some() {
            map.serialize_entry("parent", &self.parent)?;
        }
        map.serialize_entry("components", &self.components)?;
        map.end()
    }
}

impl<'de> Deserialize<'de> for EntityBlueprint {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BpVisitor;
        impl<'de> Visitor<'de> for BpVisitor {
            type Value = EntityBlueprint;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "an EntityBlueprint map")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut bp = EntityBlueprint::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "id" => bp.id = map.next_value()?,
                        "name" => bp.name = map.next_value()?,
                        "active" => bp.active = map.next_value()?,
                        "tags" => bp.tags = map.next_value()?,
                        "transform" => bp.transform = map.next_value()?,
                        "parent" => bp.parent = map.next_value()?,
                        "components" => {
                            // Supports both modern map `{ "sdf": {...} }` and legacy Vec<TaggedComponent>
                            let val: serde_json::Value = map.next_value()?;
                            match val {
                                serde_json::Value::Object(obj) => {
                                    for (k, v) in obj {
                                        if !v.is_null() {
                                            bp.components.insert(k, v);
                                        }
                                    }
                                }
                                serde_json::Value::Array(arr) => {
                                    for item in arr {
                                        if let serde_json::Value::Object(mut obj) = item {
                                            if let Some(t) = obj
                                                .remove("type")
                                                .and_then(|v| v.as_str().map(str::to_string))
                                            {
                                                if let Some(inner) = obj.remove("value") {
                                                    bp.components.insert(t, inner);
                                                } else {
                                                    bp.components
                                                        .insert(t, serde_json::Value::Object(obj));
                                                }
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        other => {
                            // Backward-compatible flat field absorption (`"sdf": {...}`, ignoring null)
                            let val: serde_json::Value = map.next_value()?;
                            if !val.is_null() {
                                bp.components.insert(other.to_string(), val);
                            }
                        }
                    }
                }
                Ok(bp)
            }
        }
        deserializer.deserialize_any(BpVisitor)
    }
}

impl JsonSchema for EntityBlueprint {
    fn schema_name() -> String {
        "EntityBlueprint".to_string()
    }
    fn json_schema(g: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct EntityBlueprintSchema {
            id: Option<EntityId>,
            name: String,
            active: bool,
            tags: Vec<String>,
            transform: Transform,
            parent: Option<EntityId>,
            components: BTreeMap<String, serde_json::Value>,
        }
        EntityBlueprintSchema::json_schema(g)
    }
}

/// Open partial update patch applied to an existing entity (used by CLI `entity patch`, RPC & Inspector).
/// Any key in `components` with `Some(value)` inserts/replaces that component; `None` removes it!
/// Backward-compatible `Deserialize`: accepts BOTH modern `{ components: { "sdf": ... } }` AND
/// legacy flat JSON (`{ "sdf": {...} }` / `{ "sdf": null }`).
#[derive(Clone, Debug, Default)]
pub struct EntityPatch {
    pub name: Option<String>,
    pub active: Option<bool>,
    pub tags: Option<Vec<String>>,
    pub transform: Option<Transform>,
    pub parent: Option<Option<EntityId>>,
    pub components: BTreeMap<String, Option<serde_json::Value>>,
    /// When true, component updates merge into the entity's existing component JSON (RFC-7396)
    /// instead of replacing the entire component struct with defaults.
    pub merge_components: bool,
}

impl EntityPatch {
    pub fn with_set<T: Serialize>(mut self, type_id: &str, value: &T) -> Self {
        self.set_comp(type_id, value);
        self
    }

    pub fn with_remove(mut self, type_id: &str) -> Self {
        self.remove_comp(type_id);
        self
    }

    pub fn set_comp<T: Serialize>(&mut self, type_id: &str, value: &T) {
        if let Ok(v) = serde_json::to_value(value) {
            self.components.insert(type_id.to_string(), Some(v));
        }
    }

    pub fn remove_comp(&mut self, type_id: &str) {
        self.components.insert(type_id.to_string(), None);
    }

    pub fn has_component_key(&self, type_id: &str) -> bool {
        self.components.contains_key(type_id)
    }

    pub fn get_set_comp<T: DeserializeOwned>(&self, type_id: &str) -> Option<T> {
        let opt = self.components.get(type_id)?;
        let val = opt.as_ref()?;
        serde_json::from_value(val.clone()).ok()
    }

    pub fn get_patch<T: DeserializeOwned>(&self, type_id: &str) -> Option<Option<T>> {
        let opt = self.components.get(type_id)?;
        match opt {
            Some(val) => Some(serde_json::from_value(val.clone()).ok()),
            None => Some(None),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.name.is_none()
            && self.active.is_none()
            && self.tags.is_none()
            && self.transform.is_none()
            && self.parent.is_none()
            && self.components.is_empty()
    }
}

impl Serialize for EntityPatch {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        if let Some(ref n) = self.name {
            map.serialize_entry("name", n)?;
        }
        if let Some(a) = self.active {
            map.serialize_entry("active", &a)?;
        }
        if let Some(ref t) = self.tags {
            map.serialize_entry("tags", t)?;
        }
        if let Some(ref tr) = self.transform {
            map.serialize_entry("transform", tr)?;
        }
        if let Some(ref p) = self.parent {
            map.serialize_entry("parent", p)?;
        }
        if !self.components.is_empty() {
            map.serialize_entry("components", &self.components)?;
        }
        if self.merge_components {
            map.serialize_entry("merge_components", &true)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for EntityPatch {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PatchVisitor;
        impl<'de> Visitor<'de> for PatchVisitor {
            type Value = EntityPatch;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "an EntityPatch map")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut patch = EntityPatch::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "name" => patch.name = map.next_value()?,
                        "active" => patch.active = map.next_value()?,
                        "tags" => patch.tags = map.next_value()?,
                        "transform" => patch.transform = map.next_value()?,
                        "parent" => patch.parent = Some(map.next_value()?),
                        "components" => {
                            let inner: BTreeMap<String, Option<serde_json::Value>> =
                                map.next_value()?;
                            for (k, v) in inner {
                                patch.components.insert(k, v);
                            }
                        }
                        "merge_components" => {
                            patch.merge_components = map.next_value()?;
                        }
                        other => {
                            // Legacy flat patch support: `{"audio_source": {...}}` or `{"audio_source": null}`
                            let v: Option<serde_json::Value> = map.next_value()?;
                            patch.components.insert(other.to_string(), v);
                        }
                    }
                }
                Ok(patch)
            }
        }
        deserializer.deserialize_any(PatchVisitor)
    }
}

impl JsonSchema for EntityPatch {
    fn schema_name() -> String {
        "EntityPatch".to_string()
    }
    fn json_schema(g: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct EntityPatchSchema {
            name: Option<String>,
            active: Option<bool>,
            tags: Option<Vec<String>>,
            transform: Option<Transform>,
            parent: Option<Option<EntityId>>,
            components: BTreeMap<String, Option<serde_json::Value>>,
            merge_components: bool,
        }
        EntityPatchSchema::json_schema(g)
    }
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
/// open `ComponentRegistry` reflection, hierarchy transform & activation propagation,
/// and O(N) lossless Edit<->Play snapshot cloning.
pub struct GameWorld {
    pub meta: SceneMeta,
    pub volumetric_fog: Option<engine_core::render_settings::VolumetricFogSettings>,
    pub ecs: hecs::World,
    pub registry: Arc<ComponentRegistry>,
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
        Self::with_registry(meta, global_component_registry())
    }

    pub fn with_registry(meta: SceneMeta, registry: Arc<ComponentRegistry>) -> Self {
        Self {
            meta,
            volumetric_fog: None,
            ecs: hecs::World::new(),
            registry,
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

    pub fn is_self_active(&self, id: EntityId) -> bool {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&Active>(e).ok().map(|a| a.0))
            .unwrap_or(false)
    }

    pub fn get_comp<T: hecs::Component>(&self, id: EntityId) -> Option<hecs::Ref<'_, T>> {
        let e = self.hecs_entity(id)?;
        self.ecs.get::<&T>(e).ok()
    }

    pub fn get_comp_mut<T: hecs::Component>(&self, id: EntityId) -> Option<hecs::RefMut<'_, T>> {
        let e = self.hecs_entity(id)?;
        self.ecs.get::<&mut T>(e).ok()
    }

    pub fn insert_comp<T: hecs::Component>(&mut self, id: EntityId, comp: T) -> bool {
        let Some(e) = self.hecs_entity(id) else {
            return false;
        };
        self.ecs.insert_one(e, comp).is_ok()
    }

    pub fn remove_comp<T: hecs::Component>(&mut self, id: EntityId) -> Option<T> {
        let e = self.hecs_entity(id)?;
        self.ecs.remove_one::<T>(e).ok()
    }

    pub fn spawn_blueprint(&mut self, bp: EntityBlueprint) -> EntityId {
        let id = self.spawn_blueprint_deferred(bp);
        self.rebuild_children_and_transforms();
        id
    }

    /// Fallible blueprint spawn supporting `ValidationMode::Strict` (First-Class Failure for Agent/CLI/RPC/MCP/PTC)
    /// and `ValidationMode::Lenient` (lossless disk scene loading). Atomic: on error the world is untouched.
    pub fn try_spawn_blueprint(
        &mut self,
        bp: EntityBlueprint,
        mode: crate::validation::ValidationMode,
    ) -> Result<EntityId, crate::validation::AgentDiagnostic> {
        if mode == crate::validation::ValidationMode::Strict {
            crate::validation::validate_transform(&bp.transform, "blueprint.transform")?;
            if let Some(pid) = bp.parent {
                if !self.id_to_entity.contains_key(&pid) {
                    return Err(crate::validation::AgentDiagnostic::new(
                        "PARENT_NOT_FOUND",
                        "blueprint.parent",
                        format!("Parent entity #{} does not exist in the world.", pid.0),
                        Vec::new(),
                        "Call splax_state_graph to list valid entity IDs before parenting.",
                    ));
                }
            }
            for (type_id, val) in &bp.components {
                self.registry.validate_component_value(
                    type_id,
                    val,
                    &format!("blueprint.components.{type_id}"),
                    mode,
                )?;
            }
        }
        Ok(self.spawn_blueprint(bp))
    }

    fn spawn_blueprint_deferred(&mut self, bp: EntityBlueprint) -> EntityId {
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

        // Open dynamic reflection loop: insert every registered component present in `bp.components`!
        let mut unknown_custom: BTreeMap<String, serde_json::Value> = BTreeMap::new();
        for (type_id, val) in bp.components {
            if let Some(refl) = self.registry.get(&type_id) {
                if let Err(err) = refl.insert_from_value(&mut self.ecs, e, val) {
                    log::warn!(
                        "Entity #{}: skipped malformed component '{type_id}': {err}",
                        id.0
                    );
                }
            } else {
                // Preserve unrecognized future/plugin components inside `CustomDataComp` so scenes never lose data!
                unknown_custom.insert(type_id, val);
            }
        }
        if !unknown_custom.is_empty() {
            if let Ok(mut existing) = self.ecs.get::<&mut CustomDataComp>(e) {
                for (k, v) in unknown_custom {
                    existing.values.entry(format!("__unregistered.{k}")).or_insert(v);
                }
            } else {
                let mut cd = CustomDataComp::default();
                for (k, v) in unknown_custom {
                    cd.values.insert(format!("__unregistered.{k}"), v);
                }
                let _ = self.ecs.insert_one(e, cd);
            }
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

    pub fn patch_entity(
        &mut self,
        id: EntityId,
        patch: EntityPatch,
    ) -> Result<EntityBlueprint, String> {
        self.try_patch_entity_with_mode(id, patch, crate::validation::ValidationMode::Strict)
            .map_err(|d| d.to_tagged_string())
    }

    /// Atomic entity patch with explicit `ValidationMode` and optional RFC-7396 component merge patch.
    /// Pre-validates all fields and component payloads before mutating ECS so errors leave entity untouched.
    pub fn try_patch_entity_with_mode(
        &mut self,
        id: EntityId,
        patch: EntityPatch,
        mode: crate::validation::ValidationMode,
    ) -> Result<EntityBlueprint, crate::validation::AgentDiagnostic> {
        let before = self.export_blueprint(id).ok_or_else(|| {
            crate::validation::AgentDiagnostic::new(
                "ENTITY_NOT_FOUND",
                "id",
                format!("Entity #{} not found.", id.0),
                Vec::new(),
                "Call splax_state_graph to inspect valid entity IDs.",
            )
        })?;
        let e = self.id_to_entity[&id];

        if let Some(ref tr) = patch.transform {
            if mode == crate::validation::ValidationMode::Strict {
                crate::validation::validate_transform(tr, "patch.transform")?;
            }
        }

        if let Some(Some(pid)) = patch.parent {
            if self.is_same_or_descendant(pid, id) {
                return Err(crate::validation::AgentDiagnostic::new(
                    "PARENT_CYCLE",
                    "patch.parent",
                    format!("Cannot set parent of Entity #{} to #{} (cycle detected).", id.0, pid.0),
                    Vec::new(),
                    "Choose a parent entity that is neither self nor a descendant.",
                ));
            }
            if !self.id_to_entity.contains_key(&pid) {
                return Err(crate::validation::AgentDiagnostic::new(
                    "PARENT_NOT_FOUND",
                    "patch.parent",
                    format!("Parent entity #{} not found.", pid.0),
                    Vec::new(),
                    "Call splax_state_graph to inspect valid entity IDs.",
                ));
            }
        }

        // Pre-validate & materialize component payloads before any mutation so failure is 100% atomic.
        let mut resolved_components: Vec<(String, Option<serde_json::Value>)> =
            Vec::with_capacity(patch.components.len());
        for (type_id, opt_val) in patch.components {
            let Some(refl) = self.registry.get(&type_id) else {
                return Err(crate::validation::AgentDiagnostic::unknown_component(
                    format!("patch.components.{type_id}"),
                    &type_id,
                    self.registry.type_ids(),
                ));
            };
            match opt_val {
                Some(val) => {
                    let path = format!("patch.components.{type_id}");
                    if mode == crate::validation::ValidationMode::Strict {
                        let root_schema = refl.json_schema();
                        crate::validation::validate_json_unknown_fields(
                            &root_schema,
                            &val,
                            &path,
                            Some(&type_id),
                        )?;
                    }
                    let effective_val = if patch.merge_components {
                        if let Some(mut existing) = refl.serialize_value(&self.ecs, e) {
                            crate::validation::apply_merge_patch(&mut existing, &val);
                            existing
                        } else {
                            let mut base = refl.default_value();
                            if base.is_object() && val.is_object() {
                                crate::validation::apply_merge_patch(&mut base, &val);
                                base
                            } else {
                                val
                            }
                        }
                    } else {
                        val
                    };
                    refl.validate_value(&effective_val).map_err(|err| {
                        crate::validation::AgentDiagnostic::invalid_component(&path, &type_id, err)
                    })?;
                    resolved_components.push((type_id, Some(effective_val)));
                }
                None => {
                    resolved_components.push((type_id, None));
                }
            }
        }

        // Apply all validated mutations cleanly.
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
                Some(pid) => {
                    let _ = self.ecs.insert_one(e, Parent(pid));
                }
                None => {
                    let _ = self.ecs.remove_one::<Parent>(e);
                }
            }
        }
        for (type_id, opt_val) in resolved_components {
            if let Some(refl) = self.registry.get(&type_id) {
                match opt_val {
                    Some(val) => {
                        let _ = refl.insert_from_value(&mut self.ecs, e, val);
                    }
                    None => {
                        refl.remove(&mut self.ecs, e);
                    }
                }
            }
        }

        self.rebuild_children_and_transforms();
        Ok(before)
    }

    pub fn export_blueprint(&self, id: EntityId) -> Option<EntityBlueprint> {
        let &e = self.id_to_entity.get(&id)?;
        let name = self
            .ecs
            .get::<&Name>(e)
            .map(|n| n.0.clone())
            .unwrap_or_else(|_| format!("Entity_{}", id.0));
        let active = self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
        let tags = self
            .ecs
            .get::<&Tags>(e)
            .map(|t| t.0.clone())
            .unwrap_or_default();
        let transform = self
            .ecs
            .get::<&Transform>(e)
            .map(|t| *t)
            .unwrap_or_default();
        let parent = self.ecs.get::<&Parent>(e).ok().map(|p| p.0);

        let mut components = BTreeMap::new();
        for refl in self.registry.iter() {
            if let Some(val) = refl.serialize_value(&self.ecs, e) {
                components.insert(refl.meta().type_id.to_string(), val);
            }
        }

        Some(EntityBlueprint {
            id: Some(id),
            name,
            active,
            tags,
            transform,
            parent,
            components,
        })
    }

    pub fn is_effective_active(&self, id: EntityId) -> bool {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&EffectiveActive>(e).ok().map(|ea| ea.0))
            .unwrap_or(false)
    }

    pub fn parent_of(&self, id: EntityId) -> Option<EntityId> {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&Parent>(e).ok().map(|p| p.0))
    }

    pub fn children_of(&self, id: EntityId) -> Vec<EntityId> {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&Children>(e).ok().map(|c| c.0.clone()))
            .unwrap_or_default()
    }

    pub fn has_csg_group_parent(&self, id: EntityId) -> bool {
        self.parent_of(id)
            .and_then(|pid| self.hecs_entity(pid))
            .map(|pe| self.ecs.get::<&CsgGroupComp>(pe).is_ok())
            .unwrap_or(false)
    }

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
    /// Invokes every registered component's `clone_into(..., reset_runtime = true)` directly on `hecs::World`
    /// without JSON roundtrip overhead!
    pub fn clone_snapshot(&self) -> Self {
        let mut cloned = Self::with_registry(self.meta.clone(), Arc::clone(&self.registry));
        cloned.volumetric_fog = self.volumetric_fog.clone();
        for &id in &self.order {
            let Some(&se) = self.id_to_entity.get(&id) else {
                continue;
            };
            let name = self
                .ecs
                .get::<&Name>(se)
                .map(|n| n.0.clone())
                .unwrap_or_default();
            let active = self.ecs.get::<&Active>(se).map(|a| a.0).unwrap_or(true);
            let tags = self
                .ecs
                .get::<&Tags>(se)
                .map(|t| t.0.clone())
                .unwrap_or_default();
            let tr = self
                .ecs
                .get::<&Transform>(se)
                .map(|t| *t)
                .unwrap_or_default();
            let de = cloned.ecs.spawn((
                id,
                Name(name),
                Active(active),
                EffectiveActive(active),
                Tags(tags),
                tr,
                GlobalTransform(tr.to_mat4()),
                Children::default(),
            ));
            if let Ok(p) = self.ecs.get::<&Parent>(se) {
                let _ = cloned.ecs.insert_one(de, *p);
            }
            for refl in self.registry.iter() {
                refl.clone_component_into(&self.ecs, se, &mut cloned.ecs, de, true);
            }
            cloned.id_to_entity.insert(id, de);
            cloned.order.push(id);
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
        let &e = self.id_to_entity.get(&id)?;
        let name = self
            .ecs
            .get::<&Name>(e)
            .map(|n| n.0.clone())
            .unwrap_or_else(|_| format!("Entity_{}", id.0));
        let active = self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
        let tags = self
            .ecs
            .get::<&Tags>(e)
            .map(|t| t.0.clone())
            .unwrap_or_default();
        let transform = self
            .ecs
            .get::<&Transform>(e)
            .map(|t| *t)
            .unwrap_or_default();
        let parent = self.ecs.get::<&Parent>(e).ok().map(|p| p.0);

        let mut components = vec!["Transform".to_string()];
        let mut kind_id = None;
        for refl in self.registry.iter() {
            if let Some(lbl) = refl.summary_label(&self.ecs, e) {
                components.push(lbl);
                if refl.meta().type_id == "material" {
                    if let Some(v) = refl.serialize_value(&self.ecs, e) {
                        kind_id = v
                            .get("outline_group_id")
                            .and_then(|x| x.as_u64())
                            .map(|n| n as u16);
                    }
                }
            }
        }
        let active_in_hierarchy = self.is_effective_active(id);
        Some(EntitySummary {
            id,
            name,
            active,
            active_in_hierarchy,
            tags,
            transform,
            parent,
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
            let Some(&e) = self.id_to_entity.get(&id) else {
                continue;
            };
            let tr = self
                .ecs
                .get::<&Transform>(e)
                .map(|t| t.to_mat4())
                .unwrap_or(Mat4::IDENTITY);
            local_map.insert(id, tr);
            let act = self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
            active_map.insert(id, act);
            if let Ok(p) = self.ecs.get::<&Parent>(e) {
                if self.id_to_entity.contains_key(&p.0) && p.0 != id {
                    parent_map.insert(id, p.0);
                    child_map.entry(p.0).or_default().push(id);
                }
            }
        }

        let mut global_map: HashMap<EntityId, Mat4> = HashMap::with_capacity(self.order.len());
        let mut eff_active_map: HashMap<EntityId, bool> = HashMap::with_capacity(self.order.len());

        fn resolve_node(
            id: EntityId,
            parent_map: &HashMap<EntityId, EntityId>,
            local_map: &HashMap<EntityId, Mat4>,
            active_map: &HashMap<EntityId, bool>,
            global_map: &mut HashMap<EntityId, Mat4>,
            eff_active_map: &mut HashMap<EntityId, bool>,
            depth: usize,
        ) -> (Mat4, bool) {
            if let (Some(&g), Some(&ea)) = (global_map.get(&id), eff_active_map.get(&id)) {
                return (g, ea);
            }
            let local = local_map.get(&id).copied().unwrap_or(Mat4::IDENTITY);
            let self_act = active_map.get(&id).copied().unwrap_or(true);
            if depth >= 64 {
                global_map.insert(id, local);
                eff_active_map.insert(id, self_act);
                return (local, self_act);
            }
            let (g, ea) = if let Some(&pid) = parent_map.get(&id) {
                let (pg, pea) = resolve_node(
                    pid,
                    parent_map,
                    local_map,
                    active_map,
                    global_map,
                    eff_active_map,
                    depth + 1,
                );
                (pg * local, pea && self_act)
            } else {
                (local, self_act)
            };
            global_map.insert(id, g);
            eff_active_map.insert(id, ea);
            (g, ea)
        }

        for &id in &self.order {
            let (g, ea) = resolve_node(
                id,
                &parent_map,
                &local_map,
                &active_map,
                &mut global_map,
                &mut eff_active_map,
                0,
            );
            if let Some(&e) = self.id_to_entity.get(&id) {
                if let Ok(mut gt) = self.ecs.get::<&mut GlobalTransform>(e) {
                    gt.0 = g;
                }
                if let Ok(mut eac) = self.ecs.get::<&mut EffectiveActive>(e) {
                    eac.0 = ea;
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
    use crate::plugin::{EngineHookRegistry, EngineLifecycleEvent, EnginePlugin, PluginRegistry, Resources};
    use crate::registry::TypedComponent;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
    struct MockPluginComp {
        pub label: String,
        #[serde(skip)]
        pub transient_counter: u32,
    }

    impl MockPluginComp {
        fn sanitize(&mut self) {
            if self.label.is_empty() {
                self.label = "sanitized".to_string();
            }
        }
        fn reset_runtime(&mut self) {
            self.transient_counter = 0;
        }
    }

    struct MockPlugin;
    impl EnginePlugin for MockPlugin {
        fn name(&self) -> &'static str {
            "mock_plugin"
        }
        fn register_components(&self, reg: &mut ComponentRegistry) {
            reg.register(
                TypedComponent::<MockPluginComp>::new("mock_plugin", "MockPlugin", "Test", "🧪")
                    .with_sanitize(MockPluginComp::sanitize)
                    .with_reset_runtime(MockPluginComp::reset_runtime),
            );
        }
        fn register_resources(&self, res: &mut Resources) {
            res.insert(42u64);
        }
    }

    #[test]
    fn open_l1_ecs_plugin_registration_snapshot_reset_and_ron_json_roundtrip() {
        let mut reg = ComponentRegistry::with_core_components();
        let mut res = Resources::new();
        let mut hooks = EngineHookRegistry::new();
        let mut plugins = PluginRegistry::new();
        plugins.add_plugin(MockPlugin);
        plugins.apply_all(&mut reg, &mut res, &mut hooks);

        assert_eq!(res.get::<u64>(), Some(&42));
        assert!(reg.contains("mock_plugin"));
        assert!(reg.contains("custom_data"));
        assert!(reg.contains("prefab_ref"));
        assert!(reg.contains("collider_layer"));

        let mut world = GameWorld::with_registry(SceneMeta::default(), Arc::new(reg));
        let bp = EntityBlueprint {
            name: "PluginActor".into(),
            transform: Transform {
                pos: [1.0, 2.0, 3.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "mock_plugin",
            &MockPluginComp {
                label: "".into(), // triggers sanitize -> "sanitized"
                transient_counter: 99,
            },
        )
        .with_comp("camera", &CameraComp::default());

        let id = world.spawn_blueprint(bp);
        {
            let mut m = world.get_comp_mut::<MockPluginComp>(id).unwrap();
            assert_eq!(m.label, "sanitized");
            m.transient_counter = 777;
        }

        // Edit -> Play snapshot resets transient runtime state without touching Edit world
        let play_world = world.clone_snapshot();
        assert_eq!(
            play_world.get_comp::<MockPluginComp>(id).unwrap().transient_counter,
            0
        );
        assert_eq!(
            world.get_comp::<MockPluginComp>(id).unwrap().transient_counter,
            777
        );

        // RON 0.8 + JSON roundtrip + legacy flat JSON backward compatibility
        let exported = world.export_blueprint(id).unwrap();
        let json = serde_json::to_string(&exported).unwrap();
        let from_json: EntityBlueprint = serde_json::from_str(&json).unwrap();
        assert_eq!(
            from_json.get_comp::<MockPluginComp>("mock_plugin").unwrap().label,
            "sanitized"
        );

        let ron_txt = ron::ser::to_string_pretty(&exported, Default::default()).unwrap();
        let from_ron: EntityBlueprint = ron::from_str(&ron_txt).unwrap();
        assert_eq!(
            from_ron.get_comp::<MockPluginComp>("mock_plugin").unwrap().label,
            "sanitized"
        );

        // Legacy flat JSON patch & blueprint compatibility
        let legacy_bp: EntityBlueprint = serde_json::from_str(
            r#"{"name":"Legacy","camera":{"fov_y_deg":55.0,"is_primary":true}}"#,
        )
        .unwrap();
        assert!(legacy_bp.has_comp("camera"));

        let legacy_patch: EntityPatch =
            serde_json::from_str(r#"{"mock_plugin":{"label":"patched"},"camera":null}"#).unwrap();
        world.patch_entity(id, legacy_patch).unwrap();
        assert_eq!(
            world.get_comp::<MockPluginComp>(id).unwrap().label,
            "patched"
        );
        assert!(world.get_comp::<CameraComp>(id).is_none());

        // Godot-style EngineHookRegistry dispatch
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cl = Arc::clone(&hits);
        hooks.subscribe(
            "test",
            Arc::new(move |ev| {
                if matches!(ev, EngineLifecycleEvent::EnterPlay) {
                    hits_cl.fetch_add(1, Ordering::Relaxed);
                }
            }),
        );
        hooks.emit(&EngineLifecycleEvent::EnterPlay);
        assert_eq!(hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn cyclic_parent_chain_is_safe_and_patch_rejects_cycles() {
        let reg = Arc::new(ComponentRegistry::with_core_components());
        let mut world = GameWorld::with_registry(SceneMeta::default(), reg);

        // Spawn a 3-node cycle (1 -> 2 -> 3 -> 1) and a self-parent (4 -> 4) via spawn_batch
        world.spawn_batch(vec![
            EntityBlueprint {
                id: Some(EntityId(1)),
                name: "CycleA".into(),
                parent: Some(EntityId(3)),
                transform: Transform {
                    pos: [1.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            },
            EntityBlueprint {
                id: Some(EntityId(2)),
                name: "CycleB".into(),
                parent: Some(EntityId(1)),
                transform: Transform {
                    pos: [0.0, 1.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            },
            EntityBlueprint {
                id: Some(EntityId(3)),
                name: "CycleC".into(),
                parent: Some(EntityId(2)),
                transform: Transform {
                    pos: [0.0, 0.0, 1.0],
                    ..Default::default()
                },
                ..Default::default()
            },
            EntityBlueprint {
                id: Some(EntityId(4)),
                name: "SelfCycle".into(),
                parent: Some(EntityId(4)),
                transform: Transform {
                    pos: [2.0, 3.0, 4.0],
                    ..Default::default()
                },
                ..Default::default()
            },
        ]);

        // rebuild_children_and_transforms must terminate cleanly with finite GlobalTransforms
        for id in [EntityId(1), EntityId(2), EntityId(3), EntityId(4)] {
            let gt = world.get_comp::<GlobalTransform>(id).unwrap().0;
            assert!(gt.is_finite(), "Entity #{} GlobalTransform must be finite", id.0);
        }
        // Self-parent is ignored in parent_map so SelfCycle preserves its own local transform
        let self_pos = world
            .get_comp::<GlobalTransform>(EntityId(4))
            .unwrap()
            .0
            .w_axis
            .truncate();
        assert!((self_pos - glam::Vec3::new(2.0, 3.0, 4.0)).length() < 1e-4);

        // Acyclic chain: patch_entity must reject self-cycle and descendant-cycle
        let root = world.spawn_blueprint(EntityBlueprint {
            name: "Root".into(),
            ..Default::default()
        });
        let child = world.spawn_blueprint(EntityBlueprint {
            name: "Child".into(),
            parent: Some(root),
            ..Default::default()
        });
        let grand = world.spawn_blueprint(EntityBlueprint {
            name: "Grand".into(),
            parent: Some(child),
            ..Default::default()
        });

        assert!(
            world
                .patch_entity(
                    root,
                    EntityPatch {
                        parent: Some(Some(root)),
                        ..Default::default()
                    },
                )
                .is_err(),
            "self-parenting must be rejected"
        );
        assert!(
            world
                .patch_entity(
                    root,
                    EntityPatch {
                        parent: Some(Some(grand)),
                        ..Default::default()
                    },
                )
                .is_err(),
            "parenting root under descendant must be rejected"
        );
    }

    #[test]
    fn deep_effective_active_cascade_and_reactivation() {
        let reg = Arc::new(ComponentRegistry::with_core_components());
        let mut world = GameWorld::with_registry(SceneMeta::default(), reg);

        let l0 = world.spawn_blueprint(EntityBlueprint {
            name: "L0".into(),
            active: true,
            ..Default::default()
        });
        let l1 = world.spawn_blueprint(EntityBlueprint {
            name: "L1".into(),
            active: true,
            parent: Some(l0),
            ..Default::default()
        });
        let l2 = world.spawn_blueprint(EntityBlueprint {
            name: "L2".into(),
            active: false,
            parent: Some(l1),
            ..Default::default()
        });
        let l3 = world.spawn_blueprint(EntityBlueprint {
            name: "L3".into(),
            active: true,
            parent: Some(l2),
            ..Default::default()
        });
        let l4 = world.spawn_blueprint(EntityBlueprint {
            name: "L4".into(),
            active: true,
            parent: Some(l3),
            ..Default::default()
        });

        assert!(world.is_effective_active(l0));
        assert!(world.is_effective_active(l1));
        assert!(!world.is_effective_active(l2));
        assert!(!world.is_effective_active(l3));
        assert!(!world.is_effective_active(l4));
        assert!(world.is_self_active(l4));

        // Re-activating L2 cascades EffectiveActive = true down to L3 & L4
        world
            .patch_entity(
                l2,
                EntityPatch {
                    active: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(world.is_effective_active(l2));
        assert!(world.is_effective_active(l3));
        assert!(world.is_effective_active(l4));
    }

    #[test]
    fn entity_patch_partial_set_remove_resources_and_hook_registry() {
        let reg = Arc::new(ComponentRegistry::with_core_components());
        let mut world = GameWorld::with_registry(SceneMeta::default(), reg);

        assert!(EntityPatch::default().is_empty());

        let id = world.spawn_blueprint(
            EntityBlueprint {
                name: "Actor".into(),
                tags: vec!["initial".into()],
                ..Default::default()
            }
            .with_comp("camera", &CameraComp::default())
            .with_comp(
                "collider_layer",
                &ColliderLayerComp {
                    layer_bits: 0x2,
                    mask_bits: 0xFF,
                    solid: true,
                    trigger_only: false,
                    affects_nav: true,
                },
            ),
        );

        let mut cd = CustomDataComp::default();
        cd.values
            .insert("quest_stage".into(), serde_json::json!(3));
        let patch = EntityPatch {
            name: Some("RenamedActor".into()),
            tags: Some(vec!["updated".into()]),
            transform: Some(Transform {
                pos: [3.0, 1.0, -2.0],
                ..Default::default()
            }),
            ..Default::default()
        }
        .with_set("custom_data", &cd)
        .with_remove("camera");

        assert!(!patch.is_empty());
        assert!(patch.has_component_key("custom_data"));
        assert!(patch.has_component_key("camera"));
        assert_eq!(patch.get_set_comp::<CustomDataComp>("custom_data"), Some(cd.clone()));
        assert!(matches!(patch.get_patch::<CameraComp>("camera"), Some(None)));

        let before = world.patch_entity(id, patch).unwrap();
        assert_eq!(before.name, "Actor");
        assert!(world.get_comp::<CameraComp>(id).is_none());
        assert_eq!(*world.get_comp::<CustomDataComp>(id).unwrap(), cd);
        // Untouched component remains intact
        assert_eq!(world.get_comp::<ColliderLayerComp>(id).unwrap().layer_bits, 0x2);

        // Unknown component key returns Err
        assert!(
            world
                .patch_entity(
                    id,
                    EntityPatch::default().with_set("nonexistent_comp", &serde_json::json!({})),
                )
                .is_err()
        );

        // Resources insert/get/get_mut/contains/remove lifecycle
        let mut res = Resources::new();
        assert!(res.is_empty());
        assert_eq!(res.insert(10u32), None);
        assert!(res.contains::<u32>());
        assert_eq!(res.len(), 1);
        *res.get_mut::<u32>().unwrap() = 25;
        assert_eq!(res.get::<u32>(), Some(&25));
        assert_eq!(res.insert(99u32), Some(25));
        assert_eq!(res.remove::<u32>(), Some(99));
        assert!(!res.contains::<u32>());
        assert!(res.is_empty());

        // EngineHookRegistry multi-subscriber dispatch
        let mut hooks = EngineHookRegistry::new();
        let count_a = Arc::new(AtomicUsize::new(0));
        let count_b = Arc::new(AtomicUsize::new(0));
        let a_cl = Arc::clone(&count_a);
        let b_cl = Arc::clone(&count_b);
        hooks.subscribe(
            "sub_a",
            Arc::new(move |ev| {
                if matches!(ev, EngineLifecycleEvent::SceneLoaded { .. }) {
                    a_cl.fetch_add(1, Ordering::Relaxed);
                }
            }),
        );
        hooks.subscribe(
            "sub_b",
            Arc::new(move |ev| {
                if matches!(ev, EngineLifecycleEvent::CustomTopic { .. }) {
                    b_cl.fetch_add(1, Ordering::Relaxed);
                }
            }),
        );
        assert_eq!(hooks.hook_count(), 2);
        hooks.emit(&EngineLifecycleEvent::SceneLoaded {
            name: "infra_lab".into(),
        });
        hooks.emit(&EngineLifecycleEvent::CustomTopic {
            topic: "ping".into(),
            payload_json: "{}".into(),
        });
        assert_eq!(count_a.load(Ordering::Relaxed), 1);
        assert_eq!(count_b.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn extensibility_components_and_render_settings_ron_json_roundtrip() {
        let mut custom = CustomDataComp::default();
        custom.values.insert("hp_bonus".into(), serde_json::json!(25));
        custom
            .values
            .insert("faction".into(), serde_json::json!("vanguard"));

        let mut prefab = PrefabRefComp {
            source_uri: "res://prefabs/guard.prefab.ron".into(),
            overrides: BTreeMap::new(),
        };
        prefab
            .overrides
            .insert("name".into(), serde_json::json!("Captain"));

        let layer = ColliderLayerComp {
            layer_bits: 0x0000_0008,
            mask_bits: 0x0000_00FF,
            solid: false,
            trigger_only: true,
            affects_nav: false,
        };

        // Standalone RON & JSON roundtrip
        let custom_json = serde_json::to_string(&custom).unwrap();
        assert_eq!(serde_json::from_str::<CustomDataComp>(&custom_json).unwrap(), custom);
        let custom_ron = ron::ser::to_string_pretty(&custom, Default::default()).unwrap();
        assert_eq!(ron::from_str::<CustomDataComp>(&custom_ron).unwrap(), custom);

        let prefab_json = serde_json::to_string(&prefab).unwrap();
        assert_eq!(serde_json::from_str::<PrefabRefComp>(&prefab_json).unwrap(), prefab);
        let prefab_ron = ron::ser::to_string_pretty(&prefab, Default::default()).unwrap();
        assert_eq!(ron::from_str::<PrefabRefComp>(&prefab_ron).unwrap(), prefab);

        let layer_json = serde_json::to_string(&layer).unwrap();
        assert_eq!(serde_json::from_str::<ColliderLayerComp>(&layer_json).unwrap(), layer);
        let layer_ron = ron::ser::to_string_pretty(&layer, Default::default()).unwrap();
        assert_eq!(ron::from_str::<ColliderLayerComp>(&layer_ron).unwrap(), layer);

        // Embedded inside EntityBlueprint & GameWorld export
        let reg = Arc::new(ComponentRegistry::with_core_components());
        let mut world = GameWorld::with_registry(SceneMeta::default(), reg);
        let id = world.spawn_blueprint(
            EntityBlueprint {
                name: "ExtEntity".into(),
                ..Default::default()
            }
            .with_comp("custom_data", &custom)
            .with_comp("prefab_ref", &prefab)
            .with_comp("collider_layer", &layer),
        );
        let exported = world.export_blueprint(id).unwrap();
        let bp_ron = ron::ser::to_string_pretty(&exported, Default::default()).unwrap();
        let bp_back: EntityBlueprint = ron::from_str(&bp_ron).unwrap();
        assert_eq!(bp_back.get_comp::<CustomDataComp>("custom_data"), Some(custom));
        assert_eq!(bp_back.get_comp::<PrefabRefComp>("prefab_ref"), Some(prefab));
        assert_eq!(bp_back.get_comp::<ColliderLayerComp>("collider_layer"), Some(layer));

        // RenderSettings RON & JSON roundtrip across all 4 style presets
        let mut presets = [
            engine_core::render_settings::RenderSettings::default(),
            engine_core::render_settings::RenderSettings::default(),
            engine_core::render_settings::RenderSettings::default(),
            engine_core::render_settings::RenderSettings::default(),
        ];
        presets[0].apply_stylized_pbr_pixel_preset();
        presets[1].apply_painterly_oil_preset();
        presets[2].apply_painterly_impasto_preset();
        presets[3].apply_painterly_watercolor_preset();
        for rs in &presets {
            let j = serde_json::to_string(rs).unwrap();
            let j_back: engine_core::render_settings::RenderSettings =
                serde_json::from_str(&j).unwrap();
            assert_eq!(j_back.pipeline_mode, rs.pipeline_mode);
            assert_eq!(j_back.pixel_scale, rs.pixel_scale);
            assert_eq!(j_back.dither_mode, rs.dither_mode);
            assert_eq!(j_back.color, rs.color);
            assert_eq!(j_back.post, rs.post);
            assert_eq!(j_back.painterly, rs.painterly);

            let r = ron::ser::to_string_pretty(rs, Default::default()).unwrap();
            let r_back: engine_core::render_settings::RenderSettings =
                ron::from_str(&r).unwrap();
            assert_eq!(r_back.pipeline_mode, rs.pipeline_mode);
            assert_eq!(r_back.pixel_scale, rs.pixel_scale);
            assert_eq!(r_back.lighting, rs.lighting);
            assert_eq!(r_back.volume, rs.volume);
            assert_eq!(r_back.painterly, rs.painterly);
        }
    }
}
