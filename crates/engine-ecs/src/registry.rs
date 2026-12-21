use crate::components::*;
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock, RwLock};

/// Static metadata describing a registered ECS component (for Inspector, CLI, OpenRPC, and Schema).
#[derive(Clone, Debug)]
pub struct ComponentMeta {
    pub type_id: &'static str,
    pub display_name: &'static str,
    pub category: &'static str,
    pub badge: &'static str,
    pub triggers_asset_rebuild: bool,
    pub is_spatial_visual: bool,
}

/// Open type-erased reflection contract for ANY ECS component (core, domain plugin, or user extension).
/// Completely eliminates closed 34-variant component enums inside `engine-ecs`!
pub trait ReflectComponent: Send + Sync + 'static {
    fn meta(&self) -> &ComponentMeta;
    fn has(&self, ecs: &hecs::World, e: hecs::Entity) -> bool;
    fn serialize_value(&self, ecs: &hecs::World, e: hecs::Entity) -> Option<serde_json::Value>;
    fn insert_from_value(
        &self,
        ecs: &mut hecs::World,
        e: hecs::Entity,
        value: serde_json::Value,
    ) -> Result<(), String>;
    /// Dry-validate that a JSON payload deserializes cleanly into this component without mutating ECS.
    fn validate_value(&self, value: &serde_json::Value) -> Result<(), String> {
        let mut tmp = hecs::World::new();
        let e = tmp.spawn(());
        self.insert_from_value(&mut tmp, e, value.clone())
    }
    fn insert_default(&self, ecs: &mut hecs::World, e: hecs::Entity);
    fn remove(&self, ecs: &mut hecs::World, e: hecs::Entity);
    fn clone_component_into(
        &self,
        src: &hecs::World,
        se: hecs::Entity,
        dst: &mut hecs::World,
        de: hecs::Entity,
        reset_runtime: bool,
    );
    fn default_value(&self) -> serde_json::Value;
    fn json_schema(&self) -> schemars::schema::RootSchema;
    fn summary_label(&self, ecs: &hecs::World, e: hecs::Entity) -> Option<String> {
        if self.has(ecs, e) {
            Some(self.meta().display_name.to_string())
        } else {
            None
        }
    }
    /// Fast-path extraction of an entity's outline/pick group ID (e.g. `PixelMaterialComp::outline_group_id`)
    /// without allocating a `serde_json::Value` tree.
    fn outline_group_id(&self, _ecs: &hecs::World, _e: hecs::Entity) -> Option<u16> {
        None
    }
}

/// Zero-boilerplate generic `ReflectComponent` adapter for any `Clone + Default + Serialize + DeserializeOwned + JsonSchema` component.
pub struct TypedComponent<T> {
    meta: ComponentMeta,
    default_fn: fn() -> T,
    sanitize_fn: Option<fn(&mut T)>,
    reset_runtime_fn: Option<fn(&mut T)>,
    summary_fn: Option<fn(&T) -> String>,
    outline_group_id_fn: Option<fn(&T) -> u16>,
    _marker: PhantomData<fn() -> T>,
}

impl<T> TypedComponent<T>
where
    T: Clone + Default + Serialize + DeserializeOwned + JsonSchema + Send + Sync + 'static,
{
    pub fn new(
        type_id: &'static str,
        display_name: &'static str,
        category: &'static str,
        badge: &'static str,
    ) -> Self {
        Self {
            meta: ComponentMeta {
                type_id,
                display_name,
                category,
                badge,
                triggers_asset_rebuild: false,
                is_spatial_visual: false,
            },
            default_fn: T::default,
            sanitize_fn: None,
            reset_runtime_fn: None,
            summary_fn: None,
            outline_group_id_fn: None,
            _marker: PhantomData,
        }
    }

    pub fn with_default_fn(mut self, f: fn() -> T) -> Self {
        self.default_fn = f;
        self
    }

    pub fn with_sanitize(mut self, f: fn(&mut T)) -> Self {
        self.sanitize_fn = Some(f);
        self
    }

    pub fn with_reset_runtime(mut self, f: fn(&mut T)) -> Self {
        self.reset_runtime_fn = Some(f);
        self
    }

    pub fn with_summary_fn(mut self, f: fn(&T) -> String) -> Self {
        self.summary_fn = Some(f);
        self
    }

    pub fn with_outline_group_id(mut self, f: fn(&T) -> u16) -> Self {
        self.outline_group_id_fn = Some(f);
        self
    }

    pub fn with_asset_rebuild(mut self, yes: bool) -> Self {
        self.meta.triggers_asset_rebuild = yes;
        self
    }

    pub fn with_spatial_visual(mut self, yes: bool) -> Self {
        self.meta.is_spatial_visual = yes;
        self
    }
}

impl<T> ReflectComponent for TypedComponent<T>
where
    T: Clone + Default + Serialize + DeserializeOwned + JsonSchema + Send + Sync + 'static,
{
    fn meta(&self) -> &ComponentMeta {
        &self.meta
    }

    fn has(&self, ecs: &hecs::World, e: hecs::Entity) -> bool {
        ecs.get::<&T>(e).is_ok()
    }

    fn serialize_value(&self, ecs: &hecs::World, e: hecs::Entity) -> Option<serde_json::Value> {
        let comp = ecs.get::<&T>(e).ok()?;
        serde_json::to_value(&*comp).ok()
    }

    fn insert_from_value(
        &self,
        ecs: &mut hecs::World,
        e: hecs::Entity,
        value: serde_json::Value,
    ) -> Result<(), String> {
        let mut comp: T = serde_json::from_value(value)
            .map_err(|err| format!("Invalid component '{}': {err}", self.meta.type_id))?;
        if let Some(san) = self.sanitize_fn {
            san(&mut comp);
        }
        let _ = ecs.insert_one(e, comp);
        Ok(())
    }

    fn validate_value(&self, value: &serde_json::Value) -> Result<(), String> {
        let _: T = serde_json::from_value(value.clone())
            .map_err(|err| format!("Invalid component '{}': {err}", self.meta.type_id))?;
        Ok(())
    }

    fn insert_default(&self, ecs: &mut hecs::World, e: hecs::Entity) {
        let mut comp = (self.default_fn)();
        if let Some(san) = self.sanitize_fn {
            san(&mut comp);
        }
        let _ = ecs.insert_one(e, comp);
    }

    fn remove(&self, ecs: &mut hecs::World, e: hecs::Entity) {
        let _ = ecs.remove_one::<T>(e);
    }

    fn clone_component_into(
        &self,
        src: &hecs::World,
        se: hecs::Entity,
        dst: &mut hecs::World,
        de: hecs::Entity,
        reset_runtime: bool,
    ) {
        if let Ok(comp) = src.get::<&T>(se) {
            let mut cloned = (*comp).clone();
            if reset_runtime {
                if let Some(reset) = self.reset_runtime_fn {
                    reset(&mut cloned);
                }
            }
            let _ = dst.insert_one(de, cloned);
        }
    }

    fn default_value(&self) -> serde_json::Value {
        serde_json::to_value((self.default_fn)()).unwrap_or(serde_json::Value::Null)
    }

    fn json_schema(&self) -> schemars::schema::RootSchema {
        schemars::schema_for!(T)
    }

    fn summary_label(&self, ecs: &hecs::World, e: hecs::Entity) -> Option<String> {
        let comp = ecs.get::<&T>(e).ok()?;
        if let Some(f) = self.summary_fn {
            Some(f(&comp))
        } else {
            Some(self.meta.display_name.to_string())
        }
    }

    fn outline_group_id(&self, ecs: &hecs::World, e: hecs::Entity) -> Option<u16> {
        let f = self.outline_group_id_fn?;
        let comp = ecs.get::<&T>(e).ok()?;
        Some(f(&comp))
    }
}

/// Open, plugin-extensible registry of all reflected ECS components.
#[derive(Clone, Default)]
pub struct ComponentRegistry {
    entries: BTreeMap<&'static str, Arc<dyn ReflectComponent>>,
    order: Vec<&'static str>,
    ordered_entries: Vec<Arc<dyn ReflectComponent>>,
}

impl ComponentRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry pre-populated with all L1 core components owned directly by `engine-ecs`.
    pub fn with_core_components() -> Self {
        let mut reg = Self::new();
        reg.register(TypedComponent::<SplatAssetRefComp>::new("splat_asset", "SplatAsset", "Geometry", "📦").with_asset_rebuild(true).with_spatial_visual(true));
        reg.register(TypedComponent::<CsgGroupComp>::new("csg_group", "CsgGroup", "Geometry", "🧩").with_asset_rebuild(true).with_spatial_visual(true));
        reg.register(TypedComponent::<ParticleVolumeComp>::new("particle_volume", "ParticleVolume", "Geometry", "✦").with_asset_rebuild(true).with_spatial_visual(true));
        reg.register(TypedComponent::<ClothSheetComp>::new("cloth", "ClothSheet", "Physics", "⚑").with_asset_rebuild(true).with_spatial_visual(true));
        reg.register(TypedComponent::<ProceduralAnimComp>::new("anim", "ProceduralAnim", "Animation", "⟳").with_asset_rebuild(true));
        reg.register(
            TypedComponent::<MpmBodyComp>::new("mpm_body", "MpmBody", "Physics", "⚛")
                .with_asset_rebuild(true)
                .with_summary_fn(|m| format!("MpmBody({:?})", m.material)),
        );
        reg.register(TypedComponent::<ForceFieldComp>::new("force_field", "ForceField", "Physics", "〰").with_asset_rebuild(true));
        reg.register(TypedComponent::<DirectionalLightComp>::new("directional_light", "DirectionalLight", "Lighting", "☀"));
        reg.register(TypedComponent::<PointLightComp>::new("point_light", "PointLight", "Lighting", "💡"));
        reg.register(TypedComponent::<SpotLightComp>::new("spot_light", "SpotLight", "Lighting", "🔦"));
        reg.register(TypedComponent::<RectLightComp>::new("rect_light", "RectLight", "Lighting", "▭"));
        reg.register(TypedComponent::<SkyLightComp>::new("sky_light", "SkyLight", "Lighting", "🌤"));
        reg.register(TypedComponent::<CameraComp>::new("camera", "Camera", "Camera", "📷"));
        reg.register(TypedComponent::<ScriptComp>::new("script", "Script", "Scripting", "📜"));
        reg.register(TypedComponent::<CustomDataComp>::new("custom_data", "CustomData", "Logic", "🗂"));
        reg.register(TypedComponent::<PrefabRefComp>::new("prefab_ref", "PrefabRef", "Scene", "🧩"));
        reg.register(TypedComponent::<ColliderLayerComp>::new("collider_layer", "ColliderLayer", "Physics", "🛡"));
        reg.register(
            TypedComponent::<LodGroupComp>::new("lod_group", "LodGroup", "Rendering", "📶")
                .with_asset_rebuild(true)
                .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<HlodMemberComp>::new("hlod_member", "HlodMember", "Scene", "🧱")
                .with_spatial_visual(true),
        );
        reg
    }

    pub fn register<C: ReflectComponent>(&mut self, comp: C) {
        self.register_arc(Arc::new(comp));
    }

    pub fn register_arc(&mut self, comp: Arc<dyn ReflectComponent>) {
        let id = comp.meta().type_id;
        if let Some(pos) = self.order.iter().position(|&existing| existing == id) {
            self.ordered_entries[pos] = Arc::clone(&comp);
        } else {
            self.order.push(id);
            self.ordered_entries.push(Arc::clone(&comp));
        }
        self.entries.insert(id, comp);
    }

    pub fn get(&self, type_id: &str) -> Option<&Arc<dyn ReflectComponent>> {
        self.entries.get(type_id)
    }

    pub fn contains(&self, type_id: &str) -> bool {
        self.entries.contains_key(type_id)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<dyn ReflectComponent>> {
        self.ordered_entries.iter()
    }

    pub fn type_ids(&self) -> &[&'static str] {
        &self.order
    }

    pub fn default_for(&self, type_id: &str) -> Option<serde_json::Value> {
        self.entries.get(type_id).map(|c| c.default_value())
    }

    pub fn schema_for(&self, type_id: &str) -> Option<schemars::schema::RootSchema> {
        self.entries.get(type_id).map(|c| c.json_schema())
    }

    /// Return a minimal valid JSON example for a registered component (derived from its `Default`).
    pub fn minimal_example(&self, type_id: &str) -> Option<serde_json::Value> {
        self.default_for(type_id)
    }

    /// Validate a component JSON payload under the chosen `ValidationMode` without mutating any world.
    pub fn validate_component_value(
        &self,
        type_id: &str,
        value: &serde_json::Value,
        base_path: &str,
        mode: crate::validation::ValidationMode,
    ) -> Result<(), crate::validation::AgentDiagnostic> {
        let Some(refl) = self.entries.get(type_id) else {
            return Err(crate::validation::AgentDiagnostic::unknown_component(
                base_path,
                type_id,
                self.type_ids(),
            ));
        };
        if mode == crate::validation::ValidationMode::Strict {
            let root_schema = refl.json_schema();
            crate::validation::validate_json_unknown_fields(
                &root_schema,
                value,
                base_path,
                Some(type_id),
            )?;
        }
        refl.validate_value(value)
            .map_err(|err| crate::validation::AgentDiagnostic::invalid_component(base_path, type_id, err))
    }
}

static GLOBAL_REGISTRY: OnceLock<RwLock<ComponentRegistry>> = OnceLock::new();

fn global_lock() -> &'static RwLock<ComponentRegistry> {
    GLOBAL_REGISTRY.get_or_init(|| RwLock::new(ComponentRegistry::with_core_components()))
}

/// Register a plugin component into the process-wide default `ComponentRegistry`.
pub fn register_global_component<C: ReflectComponent>(comp: C) {
    if let Ok(mut guard) = global_lock().write() {
        guard.register(comp);
    }
}

/// Register a type-erased `Arc<dyn ReflectComponent>` directly into the process-wide default
/// `ComponentRegistry` without needing a manual delegate wrapper (preserves all default trait hooks).
pub fn register_global_component_arc(comp: Arc<dyn ReflectComponent>) {
    if let Ok(mut guard) = global_lock().write() {
        guard.register_arc(comp);
    }
}

/// Snapshot the process-wide `ComponentRegistry` (core + all registered domain plugins).
pub fn global_component_registry() -> Arc<ComponentRegistry> {
    let guard = global_lock().read().expect("ComponentRegistry RwLock poisoned");
    Arc::new(guard.clone())
}
