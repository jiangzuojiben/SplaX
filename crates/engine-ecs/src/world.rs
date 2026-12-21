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

/// Reusable persistent scratch buffers & cached dense topological hierarchy order for
/// zero-allocation `GameWorld::rebuild_children_and_transforms()`.
#[derive(Default)]
struct HierarchyScratch {
    topology_valid: bool,
    dense_ids: Vec<EntityId>,
    entities: Vec<hecs::Entity>,
    id_to_dense: HashMap<EntityId, usize>,
    cached_parents: Vec<Option<EntityId>>,
    parent_idx: Vec<usize>,
    eval_parent_idx: Vec<usize>,
    topo_order: Vec<usize>,
    locals: Vec<Mat4>,
    self_active: Vec<bool>,
    globals: Vec<Mat4>,
    eff_active: Vec<bool>,
    child_counts: Vec<usize>,
    child_offsets: Vec<usize>,
    child_cursor: Vec<usize>,
    children_flat: Vec<usize>,
    visit_state: Vec<u8>,
    dfs_stack: Vec<usize>,
    /// Pre-order DFS entry timestamp `[dfs_in, dfs_out)` per dense entity index (O(1) subtree test).
    dfs_in: Vec<u32>,
    dfs_out: Vec<u32>,
    /// Pre-order DFS entity IDs so any entity's subtree is a contiguous slice `&dfs_order[tin..tout]`.
    dfs_order: Vec<EntityId>,
    dfs_iter_stack: Vec<(usize, usize)>,
}

/// Authoritative `hecs`-backed ECS world with stable persistent `EntityId` mapping,
/// open `ComponentRegistry` reflection, hierarchy transform & activation propagation,
/// and O(N) lossless Edit<->Play snapshot cloning.
pub struct GameWorld {
    pub meta: SceneMeta,
    pub volumetric_fog: Option<engine_core::render_settings::VolumetricFogSettings>,
    /// Optional scene-level HLOD manifest URI (`res://hlod/<scene>/manifest.hlod.ron`).
    pub hlod_manifest_uri: Option<String>,
    pub ecs: hecs::World,
    pub registry: Arc<ComponentRegistry>,
    id_to_entity: HashMap<EntityId, hecs::Entity>,
    order: Vec<EntityId>,
    next_id: u64,
    metadata_version: u64,
    hierarchy: HierarchyScratch,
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
            hlod_manifest_uri: None,
            ecs: hecs::World::new(),
            registry,
            id_to_entity: HashMap::new(),
            order: Vec::new(),
            next_id: 1,
            metadata_version: 1,
            hierarchy: HierarchyScratch::default(),
        }
    }

    /// Monotonic counter bumped on entity spawn, despawn, and parent/name/active/tag/component edits
    /// (not bumped on pure transform drags) so Outliner & runtime caches can skip unchanged frames in O(1).
    #[inline]
    pub fn metadata_version(&self) -> u64 {
        self.metadata_version
    }

    /// Manually bump `metadata_version` after direct external `world.ecs` metadata mutations.
    #[inline]
    pub fn bump_metadata_version(&mut self) {
        self.metadata_version = self.metadata_version.wrapping_add(1);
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

    #[inline]
    pub fn is_entity_self_active(&self, e: hecs::Entity) -> bool {
        self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(false)
    }

    pub fn is_self_active(&self, id: EntityId) -> bool {
        self.id_to_entity
            .get(&id)
            .map(|&e| self.is_entity_self_active(e))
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
        if self.ecs.insert_one(e, comp).is_ok() {
            let tid = std::any::TypeId::of::<T>();
            if tid == std::any::TypeId::of::<Parent>() {
                self.hierarchy.topology_valid = false;
            }
            if tid != std::any::TypeId::of::<Transform>()
                && tid != std::any::TypeId::of::<GlobalTransform>()
            {
                self.bump_metadata_version();
            }
            true
        } else {
            false
        }
    }

    pub fn remove_comp<T: hecs::Component>(&mut self, id: EntityId) -> Option<T> {
        let e = self.hecs_entity(id)?;
        let removed = self.ecs.remove_one::<T>(e).ok()?;
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<Parent>() {
            self.hierarchy.topology_valid = false;
        }
        self.bump_metadata_version();
        Some(removed)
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
        self.hierarchy.topology_valid = false;
        self.bump_metadata_version();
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
        self.hierarchy.topology_valid = false;
        self.bump_metadata_version();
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
        let parent_changed = patch.parent.is_some();
        let metadata_changed = patch.name.is_some()
            || patch.active.is_some()
            || patch.tags.is_some()
            || parent_changed
            || !resolved_components.is_empty();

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

        if parent_changed {
            self.hierarchy.topology_valid = false;
        }
        if metadata_changed {
            self.bump_metadata_version();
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

    /// Fast-path effective-active check when the `hecs::Entity` handle is already in hand
    /// (avoids redundant `id_to_entity` HashMap lookup).
    #[inline]
    pub fn is_entity_effective_active(&self, e: hecs::Entity) -> bool {
        self.ecs
            .get::<&EffectiveActive>(e)
            .map(|ea| ea.0)
            .unwrap_or(false)
    }

    pub fn is_effective_active(&self, id: EntityId) -> bool {
        self.id_to_entity
            .get(&id)
            .map(|&e| self.is_entity_effective_active(e))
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

    #[inline]
    fn has_valid_hierarchy_euler(&self) -> bool {
        self.hierarchy.topology_valid
            && self.hierarchy.dense_ids.len() == self.order.len()
            && self.hierarchy.dfs_order.len() == self.hierarchy.dense_ids.len()
    }

    /// O(1) pre-order DFS half-open interval `[tin, tout)` for `root` and all its descendants
    /// when hierarchy topology is up-to-date (`rebuild_children_and_transforms()`).
    /// Returns `None` if `root` does not exist or topology needs rebuilding.
    #[inline]
    pub fn subtree_dfs_range(&self, root: EntityId) -> Option<(u32, u32)> {
        if !self.has_valid_hierarchy_euler() {
            return None;
        }
        let &idx = self.hierarchy.id_to_dense.get(&root)?;
        let tin = self.hierarchy.dfs_in[idx];
        let tout = self.hierarchy.dfs_out[idx];
        (tin < tout && (tout as usize) <= self.hierarchy.dfs_order.len()).then_some((tin, tout))
    }

    /// O(1) pre-order DFS timestamp `tin` for `id` when hierarchy topology is up-to-date.
    /// An entity `x` belongs to `root`'s subtree iff `root_tin <= x_tin && x_tin < root_tout`.
    #[inline]
    pub fn entity_dfs_in(&self, id: EntityId) -> Option<u32> {
        if !self.has_valid_hierarchy_euler() {
            return None;
        }
        let &idx = self.hierarchy.id_to_dense.get(&id)?;
        let tin = self.hierarchy.dfs_in[idx];
        (tin != u32::MAX).then_some(tin)
    }

    /// O(1) zero-allocation contiguous slice containing `root` and all recursive descendants
    /// in deterministic pre-order DFS order (cycle-safe). Returns `None` if `root` does not exist
    /// or hierarchy topology has not been rebuilt yet.
    #[inline]
    pub fn subtree_slice(&self, root: EntityId) -> Option<&[EntityId]> {
        let (tin, tout) = self.subtree_dfs_range(root)?;
        Some(&self.hierarchy.dfs_order[tin as usize..tout as usize])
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
        cloned.hlod_manifest_uri = self.hlod_manifest_uri.clone();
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
        cloned.metadata_version = self.metadata_version.wrapping_add(1);
        cloned.rebuild_children_and_transforms();
        cloned
    }

    pub fn spawn_batch(&mut self, blueprints: impl IntoIterator<Item = EntityBlueprint>) {
        for bp in blueprints {
            self.spawn_blueprint_deferred(bp);
        }
        self.rebuild_children_and_transforms();
    }

    fn entity_outline_group_id(&self, e: hecs::Entity) -> Option<u16> {
        for refl in self.registry.iter() {
            if let Some(ogid) = refl.outline_group_id(&self.ecs, e) {
                return Some(ogid);
            }
            if refl.meta().type_id == "material" && refl.has(&self.ecs, e) {
                if let Some(v) = refl.serialize_value(&self.ecs, e) {
                    return v
                        .get("outline_group_id")
                        .and_then(|x| x.as_u64())
                        .map(|n| n as u16);
                }
            }
        }
        None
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

        let mut components = Vec::with_capacity(4);
        components.push("Transform".to_string());
        let mut kind_id = None;
        for refl in self.registry.iter() {
            if let Some(lbl) = refl.summary_label(&self.ecs, e) {
                components.push(lbl);
                if kind_id.is_none() {
                    if let Some(ogid) = refl.outline_group_id(&self.ecs, e) {
                        kind_id = Some(ogid);
                    } else if refl.meta().type_id == "material" {
                        // Legacy fallback until all plugin wrappers delegate `outline_group_id`
                        // and `PixelMaterialComp` registers `.with_outline_group_id(...)`.
                        if let Some(v) = refl.serialize_value(&self.ecs, e) {
                            kind_id = v
                                .get("outline_group_id")
                                .and_then(|x| x.as_u64())
                                .map(|n| n as u16);
                        }
                    }
                }
            }
        }
        let active_in_hierarchy = self.is_entity_effective_active(e);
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
        if let Some(tag) = tag_filter {
            let mut out = Vec::new();
            for &id in &self.order {
                let Some(&e) = self.id_to_entity.get(&id) else {
                    continue;
                };
                let matches_tag = self
                    .ecs
                    .get::<&Tags>(e)
                    .map(|tags| tags.0.iter().any(|x| x.eq_ignore_ascii_case(tag)))
                    .unwrap_or(false);
                if matches_tag {
                    if let Some(summary) = self.entity_summary(id) {
                        out.push(summary);
                    }
                }
            }
            out
        } else {
            self.order
                .iter()
                .filter_map(|&id| self.entity_summary(id))
                .collect()
        }
    }

    pub fn find_by_kind_id(&self, kind_id: u16) -> Option<EntitySummary> {
        for &id in &self.order {
            let Some(&e) = self.id_to_entity.get(&id) else {
                continue;
            };
            if self.entity_outline_group_id(e) == Some(kind_id) {
                return self.entity_summary(id);
            }
        }
        None
    }

    /// Recompute `Children` links and propagate `Transform` -> `GlobalTransform` and `Active` -> `EffectiveActive` top-down (cycle-safe, zero-allocation steady state).
    pub fn rebuild_children_and_transforms(&mut self) {
        let mut eff_active_changed = false;
        let mut topology_rebuilt_from_ecs = false;

        let mut need_topology_rebuild =
            !self.hierarchy.topology_valid || self.hierarchy.dense_ids.len() != self.order.len();

        // Fast path: when topology is valid, gather local transforms/active flags directly from
        // cached `hecs::Entity` handles while verifying no direct `world.ecs` `Parent` edits occurred.
        if !need_topology_rebuild {
            let h = &mut self.hierarchy;
            let n = h.entities.len();
            h.locals.resize(n, Mat4::IDENTITY);
            h.self_active.resize(n, true);
            for i in 0..n {
                let e = h.entities[i];
                let cur_parent = self.ecs.get::<&Parent>(e).ok().map(|p| p.0);
                if cur_parent != h.cached_parents[i] {
                    need_topology_rebuild = true;
                    topology_rebuilt_from_ecs = true;
                    break;
                }
                h.locals[i] = self
                    .ecs
                    .get::<&Transform>(e)
                    .map(|t| t.to_mat4())
                    .unwrap_or(Mat4::IDENTITY);
                h.self_active[i] = self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
            }
        }

        if need_topology_rebuild {
            let h = &mut self.hierarchy;
            h.dense_ids.clear();
            h.entities.clear();
            h.id_to_dense.clear();
            h.cached_parents.clear();
            h.locals.clear();
            h.self_active.clear();

            for &id in &self.order {
                let Some(&e) = self.id_to_entity.get(&id) else {
                    continue;
                };
                let idx = h.dense_ids.len();
                h.dense_ids.push(id);
                h.entities.push(e);
                h.id_to_dense.insert(id, idx);
                let tr = self
                    .ecs
                    .get::<&Transform>(e)
                    .map(|t| t.to_mat4())
                    .unwrap_or(Mat4::IDENTITY);
                h.locals.push(tr);
                let act = self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
                h.self_active.push(act);
                let p_opt = self.ecs.get::<&Parent>(e).ok().map(|p| p.0);
                h.cached_parents.push(p_opt);
            }

            let n = h.dense_ids.len();
            h.parent_idx.clear();
            h.parent_idx.resize(n, usize::MAX);
            h.child_counts.clear();
            h.child_counts.resize(n, 0);

            for i in 0..n {
                if let Some(pid) = h.cached_parents[i] {
                    if pid != h.dense_ids[i] {
                        if let Some(&pi) = h.id_to_dense.get(&pid) {
                            h.parent_idx[i] = pi;
                            h.child_counts[pi] += 1;
                        }
                    }
                }
            }

            // Build flat CSR child lists preserving exact `self.order` ordering with zero per-parent Vec allocs.
            h.child_offsets.clear();
            h.child_offsets.reserve(n + 1);
            let mut acc = 0usize;
            for &cnt in &h.child_counts {
                h.child_offsets.push(acc);
                acc += cnt;
            }
            h.child_offsets.push(acc);

            h.child_cursor.clear();
            h.child_cursor.extend_from_slice(&h.child_offsets[..n]);
            h.children_flat.clear();
            h.children_flat.resize(acc, 0);
            for i in 0..n {
                let pi = h.parent_idx[i];
                if pi != usize::MAX {
                    let pos = h.child_cursor[pi];
                    h.children_flat[pos] = i;
                    h.child_cursor[pi] = pos + 1;
                }
            }

            // Compute dense topological order (parents strictly before children), breaking any cycles safely.
            h.eval_parent_idx.clear();
            h.eval_parent_idx.extend_from_slice(&h.parent_idx);
            h.topo_order.clear();
            h.topo_order.reserve(n);
            h.visit_state.clear();
            h.visit_state.resize(n, 0);

            for i in 0..n {
                if h.parent_idx[i] == usize::MAX {
                    h.visit_state[i] = 2;
                    h.topo_order.push(i);
                }
            }
            let mut head = 0usize;
            while head < h.topo_order.len() {
                let p = h.topo_order[head];
                head += 1;
                let start = h.child_offsets[p];
                let end = h.child_offsets[p + 1];
                for &c in &h.children_flat[start..end] {
                    if h.visit_state[c] == 0 {
                        h.visit_state[c] = 2;
                        h.topo_order.push(c);
                    }
                }
            }

            if h.topo_order.len() < n {
                for start_node in 0..n {
                    if h.visit_state[start_node] != 0 {
                        continue;
                    }
                    h.dfs_stack.clear();
                    let mut cur = start_node;
                    loop {
                        h.visit_state[cur] = 1;
                        h.dfs_stack.push(cur);
                        let p = h.parent_idx[cur];
                        if p == usize::MAX || h.visit_state[p] == 2 {
                            break;
                        }
                        if h.visit_state[p] == 1 {
                            h.eval_parent_idx[cur] = usize::MAX;
                            break;
                        }
                        cur = p;
                    }
                    while let Some(u) = h.dfs_stack.pop() {
                        h.visit_state[u] = 2;
                        h.topo_order.push(u);
                    }
                }
            }

            // Build pre-order DFS Euler-tour intervals `[dfs_in, dfs_out)` and contiguous `dfs_order`
            // over the cycle-free spanning forest (`eval_parent_idx`) for O(1) zero-alloc subtree queries.
            h.dfs_in.clear();
            h.dfs_in.resize(n, u32::MAX);
            h.dfs_out.clear();
            h.dfs_out.resize(n, 0);
            h.dfs_order.clear();
            h.dfs_order.reserve(n);
            h.dfs_iter_stack.clear();

            for root_idx in 0..n {
                if h.eval_parent_idx[root_idx] != usize::MAX || h.dfs_in[root_idx] != u32::MAX {
                    continue;
                }
                let tin = h.dfs_order.len() as u32;
                h.dfs_in[root_idx] = tin;
                h.dfs_order.push(h.dense_ids[root_idx]);
                h.dfs_iter_stack.push((root_idx, h.child_offsets[root_idx]));

                while let Some((u, cursor)) = h.dfs_iter_stack.last_mut() {
                    let u_node = *u;
                    let end = h.child_offsets[u_node + 1];
                    let mut pushed_child = false;
                    while *cursor < end {
                        let c = h.children_flat[*cursor];
                        *cursor += 1;
                        if h.eval_parent_idx[c] == u_node && h.dfs_in[c] == u32::MAX {
                            let c_tin = h.dfs_order.len() as u32;
                            h.dfs_in[c] = c_tin;
                            h.dfs_order.push(h.dense_ids[c]);
                            h.dfs_iter_stack.push((c, h.child_offsets[c]));
                            pushed_child = true;
                            break;
                        }
                    }
                    if !pushed_child {
                        h.dfs_out[u_node] = h.dfs_order.len() as u32;
                        h.dfs_iter_stack.pop();
                    }
                }
            }

            // Populate `Children` components in place (reusing existing Vec allocations).
            for i in 0..n {
                let e = h.entities[i];
                if let Ok(mut ch) = self.ecs.get::<&mut Children>(e) {
                    ch.0.clear();
                    let start = h.child_offsets[i];
                    let end = h.child_offsets[i + 1];
                    if start < end {
                        ch.0.reserve(end - start);
                        for &ci in &h.children_flat[start..end] {
                            ch.0.push(h.dense_ids[ci]);
                        }
                    }
                }
            }

            h.topology_valid = h.dense_ids.len() == self.order.len();
        }

        // Single flat O(N) top-down propagation pass over `topo_order` (zero HashMap lookups, zero allocs).
        let h = &mut self.hierarchy;
        let n = h.dense_ids.len();
        h.globals.resize(n, Mat4::IDENTITY);
        h.eff_active.resize(n, true);
        for &i in &h.topo_order {
            let pi = h.eval_parent_idx[i];
            if pi == usize::MAX {
                h.globals[i] = h.locals[i];
                h.eff_active[i] = h.self_active[i];
            } else {
                let pg = h.globals[pi];
                let pea = h.eff_active[pi];
                h.globals[i] = pg * h.locals[i];
                h.eff_active[i] = pea && h.self_active[i];
            }
        }

        for i in 0..n {
            let e = h.entities[i];
            if let Ok(mut gt) = self.ecs.get::<&mut GlobalTransform>(e) {
                gt.0 = h.globals[i];
            }
            if let Ok(mut eac) = self.ecs.get::<&mut EffectiveActive>(e) {
                if eac.0 != h.eff_active[i] {
                    eac.0 = h.eff_active[i];
                    eff_active_changed = true;
                }
            }
        }

        if topology_rebuilt_from_ecs || eff_active_changed {
            self.bump_metadata_version();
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
    }

    #[test]
    fn metadata_version_cached_hierarchy_and_zero_json_outline_group_id() {
        #[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
        struct MockMatComp {
            pub outline_group_id: u16,
        }

        let mut reg = ComponentRegistry::with_core_components();
        reg.register(
            TypedComponent::<MockMatComp>::new("material", "MockMat", "Rendering", "🎨")
                .with_outline_group_id(|m| m.outline_group_id),
        );
        let mut world = GameWorld::with_registry(SceneMeta::default(), Arc::new(reg));
        let v0 = world.metadata_version();

        let root = world.spawn_blueprint(EntityBlueprint {
            name: "Root".into(),
            transform: Transform {
                pos: [1.0, 2.0, 3.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let v1 = world.metadata_version();
        assert!(v1 > v0, "spawn must bump metadata_version");

        let child_a = world.spawn_blueprint(
            EntityBlueprint {
                name: "ChildA".into(),
                parent: Some(root),
                transform: Transform {
                    pos: [2.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("material", &MockMatComp { outline_group_id: 77 }),
        );
        let child_b = world.spawn_blueprint(EntityBlueprint {
            name: "ChildB".into(),
            parent: Some(root),
            ..Default::default()
        });
        assert_eq!(world.children_of(root), vec![child_a, child_b]);

        // Zero-JSON outline_group_id fast-path & is_entity_effective_active
        let sum_a = world.entity_summary(child_a).unwrap();
        assert_eq!(sum_a.kind_id, Some(77));
        assert!(sum_a.active_in_hierarchy);
        let hecs_a = world.hecs_entity(child_a).unwrap();
        assert!(world.is_entity_effective_active(hecs_a));
        assert_eq!(world.find_by_kind_id(77).map(|s| s.id), Some(child_a));

        // Pure transform patch & steady-state rebuild must NOT bump metadata_version
        let v_before_move = world.metadata_version();
        world
            .patch_entity(
                root,
                EntityPatch {
                    transform: Some(Transform {
                        pos: [10.0, 2.0, 3.0],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(world.metadata_version(), v_before_move);
        world.rebuild_children_and_transforms();
        assert_eq!(world.metadata_version(), v_before_move);

        let child_pos = world
            .get_comp::<GlobalTransform>(child_a)
            .unwrap()
            .0
            .w_axis
            .truncate();
        assert!((child_pos - glam::Vec3::new(12.0, 2.0, 3.0)).length() < 1e-4);

        // Name / Active / Parent / Despawn edits MUST bump metadata_version
        world
            .patch_entity(
                child_b,
                EntityPatch {
                    name: Some("ChildB_Renamed".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        let v_renamed = world.metadata_version();
        assert!(v_renamed > v_before_move);

        // Direct ECS reparenting must still be detected on rebuild_children_and_transforms()
        let hecs_b = world.hecs_entity(child_b).unwrap();
        let _ = world.ecs.insert_one(hecs_b, Parent(child_a));
        world.rebuild_children_and_transforms();
        assert!(world.metadata_version() > v_renamed);
        assert_eq!(world.children_of(root), vec![child_a]);
        assert_eq!(world.children_of(child_a), vec![child_b]);

        let v_before_despawn = world.metadata_version();
        world.despawn(child_b);
        assert!(world.metadata_version() > v_before_despawn);
        assert!(world.children_of(child_a).is_empty());
    }

    #[test]
    fn hierarchy_euler_tour_supports_o1_subtree_range_slice_cycles_and_snapshot() {
        let mut world = GameWorld::new(SceneMeta::default());
        let root = world.spawn_blueprint(EntityBlueprint {
            name: "Root".into(),
            ..Default::default()
        });
        let branch_a = world.spawn_blueprint(EntityBlueprint {
            name: "BranchA".into(),
            parent: Some(root),
            ..Default::default()
        });
        let leaf_a1 = world.spawn_blueprint(EntityBlueprint {
            name: "LeafA1".into(),
            parent: Some(branch_a),
            ..Default::default()
        });
        let branch_b = world.spawn_blueprint(EntityBlueprint {
            name: "BranchB".into(),
            parent: Some(root),
            ..Default::default()
        });
        let isolated = world.spawn_blueprint(EntityBlueprint {
            name: "Isolated".into(),
            ..Default::default()
        });

        // Contiguous pre-order DFS slice & O(1) interval membership
        assert_eq!(
            world.subtree_slice(root),
            Some([root, branch_a, leaf_a1, branch_b].as_slice())
        );
        assert_eq!(
            world.subtree_slice(branch_a),
            Some([branch_a, leaf_a1].as_slice())
        );
        assert_eq!(world.subtree_slice(isolated), Some([isolated].as_slice()));

        let (a_in, a_out) = world.subtree_dfs_range(branch_a).unwrap();
        let leaf_tin = world.entity_dfs_in(leaf_a1).unwrap();
        let b_tin = world.entity_dfs_in(branch_b).unwrap();
        let iso_tin = world.entity_dfs_in(isolated).unwrap();
        assert!(leaf_tin >= a_in && leaf_tin < a_out);
        assert!(!(b_tin >= a_in && b_tin < a_out));
        assert!(!(iso_tin >= a_in && iso_tin < a_out));

        // Despawned / unknown entity returns None
        world.despawn(leaf_a1);
        assert_eq!(world.subtree_dfs_range(leaf_a1), None);
        assert_eq!(world.subtree_slice(leaf_a1), None);
        assert_eq!(world.subtree_slice(branch_a), Some([branch_a].as_slice()));
        assert_eq!(world.subtree_dfs_range(EntityId(999_999)), None);

        // Snapshot clone preserves valid Euler intervals
        let cloned = world.clone_snapshot();
        assert_eq!(
            cloned.subtree_slice(root),
            Some([root, branch_a, branch_b].as_slice())
        );

        // Cycle safety: introduce a mutual parent cycle A <-> B and rebuild
        let hecs_a = world.hecs_entity(branch_a).unwrap();
        let hecs_b = world.hecs_entity(branch_b).unwrap();
        let _ = world.ecs.insert_one(hecs_a, Parent(branch_b));
        let _ = world.ecs.insert_one(hecs_b, Parent(branch_a));
        world.rebuild_children_and_transforms();
        let slice_a = world.subtree_slice(branch_a).unwrap();
        let slice_b = world.subtree_slice(branch_b).unwrap();
        assert!(!slice_a.is_empty() && slice_a.len() <= 2);
        assert!(!slice_b.is_empty() && slice_b.len() <= 2);
    }
}
