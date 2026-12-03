use crate::components::EntityId;
use crate::registry::ComponentRegistry;
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::Arc;

/// Type-erased runtime resource store (replaces hardcoded subsystem fields on `EngineHost`).
#[derive(Default)]
pub struct Resources {
    map: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
}

impl Resources {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert<T: Send + Sync + 'static>(&mut self, value: T) -> Option<T> {
        self.map
            .insert(TypeId::of::<T>(), Box::new(value))
            .and_then(|b| b.downcast::<T>().ok().map(|v| *v))
    }

    pub fn get<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.map
            .get(&TypeId::of::<T>())
            .and_then(|b| b.downcast_ref::<T>())
    }

    pub fn get_mut<T: Send + Sync + 'static>(&mut self) -> Option<&mut T> {
        self.map
            .get_mut(&TypeId::of::<T>())
            .and_then(|b| b.downcast_mut::<T>())
    }

    pub fn contains<T: Send + Sync + 'static>(&self) -> bool {
        self.map.contains_key(&TypeId::of::<T>())
    }

    pub fn remove<T: Send + Sync + 'static>(&mut self) -> Option<T> {
        self.map
            .remove(&TypeId::of::<T>())
            .and_then(|b| b.downcast::<T>().ok().map(|v| *v))
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// Deterministic ordered execution stages for plugin systems (mirrors Godot/Bevy MainLoop stages).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScheduleStage {
    PreUpdate = 0,
    Input = 1,
    Script = 2,
    Gameplay = 3,
    Physics = 4,
    PostPhysics = 5,
    Audio = 6,
    PreRender = 7,
    Ui = 8,
    Cleanup = 9,
}

impl ScheduleStage {
    pub const ALL: [Self; 10] = [
        Self::PreUpdate,
        Self::Input,
        Self::Script,
        Self::Gameplay,
        Self::Physics,
        Self::PostPhysics,
        Self::Audio,
        Self::PreRender,
        Self::Ui,
        Self::Cleanup,
    ];
}

/// Core plugin contract for decoupling engine domains (Audio, Gameplay, Anim, GAS, UI, Terrain, etc.)
/// into modular units that register components, resources, and lifecycle hooks into the kernel.
pub trait EnginePlugin: Send + Sync {
    fn name(&self) -> &'static str;
    fn register_components(&self, _registry: &mut ComponentRegistry) {}
    fn register_resources(&self, _resources: &mut Resources) {}
    fn register_hooks(&self, _hooks: &mut EngineHookRegistry) {}
}

/// Manages registered `EnginePlugin`s in deterministic order.
#[derive(Default)]
pub struct PluginRegistry {
    plugins: Vec<Arc<dyn EnginePlugin>>,
}

impl PluginRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_plugin<P: EnginePlugin + 'static>(&mut self, plugin: P) {
        let name = plugin.name();
        if !self.plugins.iter().any(|p| p.name() == name) {
            self.plugins.push(Arc::new(plugin));
        }
    }

    pub fn apply_all(
        &self,
        components: &mut ComponentRegistry,
        resources: &mut Resources,
        hooks: &mut EngineHookRegistry,
    ) {
        for p in &self.plugins {
            p.register_components(components);
            p.register_resources(resources);
            p.register_hooks(hooks);
        }
    }

    pub fn plugin_names(&self) -> Vec<&'static str> {
        self.plugins.iter().map(|p| p.name()).collect()
    }

    pub fn len(&self) -> usize {
        self.plugins.len()
    }

    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty()
    }
}

/// Godot-style engine lifecycle & extension hook events (dispatched to registered hooks,
/// Luau Autoload singletons, and optional C-ABI native extensions).
#[derive(Clone, Debug)]
pub enum EngineLifecycleEvent {
    EnterPlay,
    StopPlay,
    SceneChanging { from: String, to: String },
    SceneLoaded { name: String },
    EntitySpawned { entity: EntityId, name: String },
    EntityDestroyed { entity: EntityId },
    GameplayCue {
        tag: String,
        source: Option<EntityId>,
        target: Option<EntityId>,
        pos: [f32; 3],
        magnitude: f32,
    },
    ChemistryReaction {
        kind: String,
        pos: [f32; 3],
        intensity: f32,
    },
    DestructFracture {
        entity: EntityId,
        pos: [f32; 3],
        detached_voxels: usize,
    },
    CustomTopic {
        topic: String,
        payload_json: String,
    },
}

pub type LifecycleHookFn = Arc<dyn Fn(&EngineLifecycleEvent) + Send + Sync>;

/// Godot-style engine hook stub registry: allows both internal plugins and closed-source native
/// extensions to subscribe to engine lifecycle events without modifying the runtime loop.
#[derive(Default)]
pub struct EngineHookRegistry {
    hooks: Vec<(&'static str, LifecycleHookFn)>,
}

impl EngineHookRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn subscribe(&mut self, owner: &'static str, callback: LifecycleHookFn) {
        self.hooks.push((owner, callback));
    }

    pub fn emit(&self, event: &EngineLifecycleEvent) {
        for (_, cb) in &self.hooks {
            cb(event);
        }
    }

    pub fn hook_count(&self) -> usize {
        self.hooks.len()
    }
}

/// Abstract host interface for GDExtension-style C-ABI native plugins (`native/plugin_capi/`).
/// Concrete `libloading` loader lives in `engine-runtime` so L1 `engine-ecs` has zero OS dynamic-loader deps.
pub trait NativeExtensionHost: Send + Sync {
    fn loaded_plugin_names(&self) -> Vec<String>;
    fn tick_all(&mut self, dt_seconds: f32, is_playing: bool);
    fn dispatch_event(&self, topic: &str, json_payload: &str);
    fn drain_emitted_bus_events(&mut self) -> Vec<(String, String)>;
}
