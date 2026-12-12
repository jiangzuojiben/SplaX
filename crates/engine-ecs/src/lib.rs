pub mod components;
pub mod plugin;
pub mod registry;
pub mod validation;
pub mod world;

pub use hecs;

pub use components::{
    Active, AreaLightShadowMode, AreaLightShape, CameraComp, Children, ClothPinMode, ClothSheetComp,
    ColliderLayerComp, CsgGroupComp, CustomDataComp, DirectionalLightComp, EffectiveActive,
    EntityId, ForceFieldComp, ForceFieldKind, GlobalTransform, MpmBodyComp, MpmMaterialKind, Name,
    Parent, ParticleVolumeComp, PointLightComp, PrefabRefComp, ProceduralAnimComp, RectLightComp,
    ScriptComp, ScriptValue, SkyLightComp, SkyLightMode, SplatAssetRefComp, SpotLightComp, Tags,
    Transform,
};
pub use plugin::{
    EngineHookRegistry, EngineLifecycleEvent, EnginePlugin, NativeExtensionHost, PluginRegistry,
    Resources, ScheduleStage,
};
pub use registry::{
    ComponentMeta, ComponentRegistry, ReflectComponent, TypedComponent, global_component_registry,
    register_global_component,
};
pub use validation::{
    AgentDiagnostic, ValidationMode, apply_merge_patch, levenshtein, suggest_closest,
    validate_json_unknown_fields, validate_transform,
};
pub use world::{EntityBlueprint, EntityPatch, EntitySummary, GameWorld, SceneMeta};
