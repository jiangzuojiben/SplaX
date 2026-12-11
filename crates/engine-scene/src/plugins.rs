use engine_anim::{AnimPlayerComp, BoneSocketComp, SkeletonComp};
use engine_audio::{AudioBankComp, AudioListenerComp, AudioRoomComp, AudioSourceComp};
use engine_chemistry::EnvironmentFieldComp;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    CustomRenderPassComp, DynamicSplatComp, VideoSourceComp,
};
use engine_ecs::plugin::{EnginePlugin, PluginRegistry};
use engine_ecs::registry::{
    ComponentRegistry, TypedComponent, global_component_registry, register_global_component,
};
use engine_gameplay::{CharacterControllerComp, NavAgentComp, NavGridComp, TriggerVolumeComp};
use engine_gas::AbilitySystemComp;
use engine_pcg::PcgWorldComp;
use engine_splat::components::{
    CustomNormalMapComp, MaterialPaletteComp, PixelMaterialComp, ProceduralSdfComp,
    SemanticMotionComp,
};
use engine_splat::paint::SplatPaintLayerComp;
use engine_splat::proc_generators::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, VegetationComp,
};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_terrain::TerrainComp;
use engine_wind::{WindFieldComp, WindMotorComp, WindResponderComp};
use std::sync::{Arc, Once};

pub struct SplatPlugin;
impl EnginePlugin for SplatPlugin {
    fn name(&self) -> &'static str {
        "splat"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<ProceduralSdfComp>::new("sdf", "ProceduralSdf", "Geometry", "◆")
                .with_asset_rebuild(true)
                .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<PixelMaterialComp>::new("material", "PixelMaterial", "Rendering", "🎨")
                .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<MaterialPaletteComp>::new(
                "material_palette",
                "MaterialPalette",
                "Rendering",
                "🎨",
            )
            .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<CustomNormalMapComp>::new(
                "custom_normal_map",
                "CustomNormalMap",
                "Rendering",
                "🗺",
            )
            .with_asset_rebuild(true)
            .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<SemanticMotionComp>::new(
                "semantic_motion",
                "SemanticMotion",
                "Animation",
                "〜",
            )
            .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<SplatPaintLayerComp>::new(
                "splat_paint_layer",
                "SplatPaintLayer",
                "Authoring",
                "🖌",
            )
            .with_asset_rebuild(true)
            .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<SpriteExtrudeComp>::new(
                "sprite_extrude",
                "SpriteExtrude",
                "Authoring",
                "🖼",
            )
            .with_asset_rebuild(true)
            .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<VegetationComp>::new(
                "vegetation",
                "Vegetation",
                "Procedural",
                "🌿",
            )
            .with_asset_rebuild(true)
            .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<GeoFormComp>::new(
                "geo_form",
                "GeoForm",
                "Procedural",
                "🪨",
            )
            .with_asset_rebuild(true)
            .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<ArchBuildComp>::new(
                "arch_build",
                "ArchBuild",
                "Procedural",
                "🏛",
            )
            .with_asset_rebuild(true)
            .with_spatial_visual(true),
        );
        reg.register(
            TypedComponent::<CableAndClothComp>::new(
                "cable_cloth",
                "CableAndCloth",
                "Procedural",
                "🪢",
            )
            .with_asset_rebuild(true)
            .with_spatial_visual(true),
        );
        reg.register(TypedComponent::<VideoSourceComp>::new(
            "video_source",
            "VideoSource",
            "Rendering",
            "🎞",
        ));
        reg.register(TypedComponent::<CustomRenderPassComp>::new(
            "custom_render_pass",
            "CustomRenderPass",
            "Rendering",
            "✨",
        ));
        reg.register(
            TypedComponent::<DynamicSplatComp>::new(
                "dynamic_splat",
                "DynamicSplat",
                "Geometry",
                "✦",
            )
            .with_asset_rebuild(true)
            .with_spatial_visual(true),
        );
    }
}

pub struct GasPlugin;
impl EnginePlugin for GasPlugin {
    fn name(&self) -> &'static str {
        "gas"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(TypedComponent::<AbilitySystemComp>::new(
            "ability_system",
            "AbilitySystem",
            "Gameplay",
            "⚡",
        ));
    }
}

pub struct AnimPlugin;
impl EnginePlugin for AnimPlugin {
    fn name(&self) -> &'static str {
        "anim"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<SkeletonComp>::new("skeleton", "Skeleton", "Animation", "🦴")
                .with_reset_runtime(SkeletonComp::reset_runtime),
        );
        reg.register(
            TypedComponent::<AnimPlayerComp>::new("anim_player", "AnimPlayer", "Animation", "🎬")
                .with_reset_runtime(AnimPlayerComp::reset_runtime),
        );
        reg.register(TypedComponent::<BoneSocketComp>::new(
            "bone_socket",
            "BoneSocket",
            "Animation",
            "📌",
        ));
    }
}

pub struct TerrainPlugin;
impl EnginePlugin for TerrainPlugin {
    fn name(&self) -> &'static str {
        "terrain"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<TerrainComp>::new("terrain", "Terrain", "World", "🏔")
                .with_asset_rebuild(true)
                .with_spatial_visual(true)
                .with_reset_runtime(TerrainComp::reset_runtime_state),
        );
    }
}

pub struct PcgPlugin;
impl EnginePlugin for PcgPlugin {
    fn name(&self) -> &'static str {
        "pcg"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<PcgWorldComp>::new("pcg_world", "PcgWorld", "World", "PCG")
                .with_reset_runtime(PcgWorldComp::reset_runtime_state),
        );
    }
}

pub struct ChemistryPlugin;
impl EnginePlugin for ChemistryPlugin {
    fn name(&self) -> &'static str {
        "chemistry"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<EnvironmentFieldComp>::new(
                "environment_field",
                "EnvironmentField",
                "World",
                "CHEM",
            )
            .with_reset_runtime(EnvironmentFieldComp::reset_runtime_state),
        );
    }
}

pub struct DestructPlugin;
impl EnginePlugin for DestructPlugin {
    fn name(&self) -> &'static str {
        "destruct"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<DestructibleVoxelComp>::new(
                "destructible_voxel",
                "DestructibleVoxel",
                "World",
                "VOX",
            )
            .with_asset_rebuild(true)
            .with_spatial_visual(true)
            .with_reset_runtime(DestructibleVoxelComp::reset_runtime_state),
        );
    }
}

pub struct GameplayPlugin;
impl EnginePlugin for GameplayPlugin {
    fn name(&self) -> &'static str {
        "gameplay"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<CharacterControllerComp>::new(
                "character_controller",
                "CharacterController",
                "Gameplay",
                "🏃",
            )
            .with_sanitize(CharacterControllerComp::sanitize)
            .with_reset_runtime(CharacterControllerComp::reset_runtime),
        );
        reg.register(
            TypedComponent::<TriggerVolumeComp>::new(
                "trigger_volume",
                "TriggerVolume",
                "Gameplay",
                "🎯",
            )
            .with_sanitize(TriggerVolumeComp::sanitize)
            .with_reset_runtime(TriggerVolumeComp::reset_runtime),
        );
        reg.register(
            TypedComponent::<NavGridComp>::new("nav_grid", "NavGrid", "Gameplay", "🧭")
                .with_sanitize(NavGridComp::sanitize)
                .with_reset_runtime(NavGridComp::reset_runtime),
        );
        reg.register(
            TypedComponent::<NavAgentComp>::new("nav_agent", "NavAgent", "Gameplay", "🤖")
                .with_sanitize(NavAgentComp::sanitize)
                .with_reset_runtime(NavAgentComp::reset_runtime),
        );
    }
}

pub struct AudioPlugin;
impl EnginePlugin for AudioPlugin {
    fn name(&self) -> &'static str {
        "audio"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<AudioListenerComp>::new(
                "audio_listener",
                "AudioListener",
                "Audio",
                "👂",
            )
            .with_sanitize(AudioListenerComp::sanitize)
            .with_reset_runtime(AudioListenerComp::reset_runtime),
        );
        reg.register(
            TypedComponent::<AudioSourceComp>::new("audio_source", "AudioSource", "Audio", "🔊")
                .with_sanitize(AudioSourceComp::sanitize)
                .with_reset_runtime(AudioSourceComp::reset_runtime),
        );
        reg.register(
            TypedComponent::<AudioRoomComp>::new("audio_room", "AudioRoom", "Audio", "🏛")
                .with_sanitize(AudioRoomComp::sanitize)
                .with_reset_runtime(AudioRoomComp::reset_runtime),
        );
        reg.register(
            TypedComponent::<AudioBankComp>::new("audio_bank", "AudioBank", "Audio", "🎚")
                .with_sanitize(AudioBankComp::sanitize)
                .with_reset_runtime(AudioBankComp::reset_runtime),
        );
    }
}

pub struct VolumePlugin;
impl EnginePlugin for VolumePlugin {
    fn name(&self) -> &'static str {
        "volume"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(TypedComponent::<engine_volume::VolumeComp>::new(
            "volume",
            "Volume",
            "Volumetric",
            "☁",
        ));
    }
}

pub struct UiPlugin;
impl EnginePlugin for UiPlugin {
    fn name(&self) -> &'static str {
        "ui"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(TypedComponent::<engine_ui::UiCanvasComp>::new(
            "ui_canvas",
            "UI Canvas",
            "UI",
            "🖼",
        ));
    }
}

pub struct InputPlugin;
impl EnginePlugin for InputPlugin {
    fn name(&self) -> &'static str {
        "input"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(TypedComponent::<engine_input::PlayerInputComp>::new(
            "player_input",
            "PlayerInput",
            "Gameplay",
            "🎮",
        ));
    }
}

pub struct CurvePlugin;
impl EnginePlugin for CurvePlugin {
    fn name(&self) -> &'static str {
        "curve"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<engine_curve::SplineComp>::new(
                "spline",
                "Spline",
                "Geometry",
                "〰️",
            )
            .with_sanitize(|c| c.sanitize())
            .with_reset_runtime(|c| c.reset_runtime()),
        );
        reg.register(
            TypedComponent::<engine_curve::SplineFollowerComp>::new(
                "spline_follower",
                "SplineFollower",
                "Gameplay",
                "🚆",
            )
            .with_sanitize(|c| c.sanitize())
            .with_reset_runtime(|c| c.reset_runtime()),
        );
        reg.register(
            TypedComponent::<engine_curve::SplineSweepComp>::new(
                "spline_sweep",
                "SplineSweep",
                "Geometry",
                "🪢",
            )
            .with_sanitize(|c| c.sanitize()),
        );
    }
}

pub struct VfxPlugin;
impl EnginePlugin for VfxPlugin {
    fn name(&self) -> &'static str {
        "vfx"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<engine_vfx::VfxEmitterComp>::new(
                "vfx_emitter",
                "VFX Emitter",
                "VFX",
                "✨",
            )
            .with_sanitize(|c| c.sanitize())
            .with_reset_runtime(|c| c.reset_runtime()),
        );
        reg.register(
            TypedComponent::<engine_vfx::RibbonTrailComp>::new(
                "ribbon_trail",
                "Ribbon Trail",
                "VFX",
                "⚔",
            )
            .with_sanitize(|c| c.sanitize())
            .with_reset_runtime(|c| c.reset_runtime()),
        );
        reg.register(TypedComponent::<engine_vfx::SurfaceMaterialComp>::new(
            "surface_material",
            "Surface Material",
            "Physics",
            "🧱",
        ));
    }
}

pub struct CinematicsPlugin;
impl EnginePlugin for CinematicsPlugin {
    fn name(&self) -> &'static str {
        "cinematics"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<engine_cinematics::VirtualCameraComp>::new(
                "virtual_camera",
                "VirtualCamera",
                "Cinematics",
                "🎥",
            )
            .with_sanitize(|c| c.sanitize()),
        );
        reg.register(TypedComponent::<engine_cinematics::CameraBrainComp>::new(
            "camera_brain",
            "CameraBrain",
            "Cinematics",
            "🧠",
        ));
        reg.register(
            TypedComponent::<engine_cinematics::SequencerComp>::new(
                "sequencer",
                "Sequencer",
                "Cinematics",
                "🎬",
            )
            .with_sanitize(|c| c.sanitize())
            .with_reset_runtime(engine_cinematics::SequencerComp::reset_runtime),
        );
    }
}

pub struct WindPlugin;
impl EnginePlugin for WindPlugin {
    fn name(&self) -> &'static str {
        "wind"
    }
    fn register_components(&self, reg: &mut ComponentRegistry) {
        reg.register(
            TypedComponent::<WindFieldComp>::new("wind_field", "WindField", "World", "WIND")
                .with_sanitize(|c| c.sanitize())
                .with_reset_runtime(WindFieldComp::reset_runtime_state),
        );
        reg.register(
            TypedComponent::<WindMotorComp>::new("wind_motor", "WindMotor", "World", "WMTR")
                .with_sanitize(|c| c.sanitize()),
        );
        reg.register(
            TypedComponent::<WindResponderComp>::new(
                "wind_responder",
                "WindResponder",
                "World",
                "FOL",
            )
            .with_sanitize(|c| c.sanitize())
            .with_asset_rebuild(true),
        );
    }
}

/// Build the default `PluginRegistry` containing all standard SplaX engine domain plugins.
pub fn standard_plugin_registry() -> PluginRegistry {
    let mut reg = PluginRegistry::new();
    reg.add_plugin(SplatPlugin);
    reg.add_plugin(CurvePlugin);
    reg.add_plugin(VfxPlugin);
    reg.add_plugin(CinematicsPlugin);
    reg.add_plugin(GasPlugin);
    reg.add_plugin(AnimPlugin);
    reg.add_plugin(TerrainPlugin);
    reg.add_plugin(PcgPlugin);
    reg.add_plugin(ChemistryPlugin);
    reg.add_plugin(WindPlugin);
    reg.add_plugin(DestructPlugin);
    reg.add_plugin(GameplayPlugin);
    reg.add_plugin(AudioPlugin);
    reg.add_plugin(VolumePlugin);
    reg.add_plugin(UiPlugin);
    reg.add_plugin(InputPlugin);
    reg
}

/// Register all standard domain plugins into `engine_ecs`'s process-wide `ComponentRegistry` once.
pub fn ensure_builtin_components_registered() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let mut local = ComponentRegistry::new();
        let plugins = standard_plugin_registry();
        let mut res = engine_ecs::plugin::Resources::new();
        let mut hooks = engine_ecs::plugin::EngineHookRegistry::new();
        plugins.apply_all(&mut local, &mut res, &mut hooks);
        for comp in local.iter() {
            // Re-register each plugin component into global registry
            register_global_arc(Arc::clone(comp));
        }
    });
}

fn register_global_arc(comp: Arc<dyn engine_ecs::registry::ReflectComponent>) {
    use engine_ecs::hecs;
    // Wrap Arc in a thin delegate so `register_global_component` accepts Arc<dyn ReflectComponent>
    struct ArcComp(Arc<dyn engine_ecs::registry::ReflectComponent>);
    impl engine_ecs::registry::ReflectComponent for ArcComp {
        fn meta(&self) -> &engine_ecs::registry::ComponentMeta {
            self.0.meta()
        }
        fn has(&self, ecs: &hecs::World, e: hecs::Entity) -> bool {
            self.0.has(ecs, e)
        }
        fn serialize_value(&self, ecs: &hecs::World, e: hecs::Entity) -> Option<serde_json::Value> {
            self.0.serialize_value(ecs, e)
        }
        fn insert_from_value(
            &self,
            ecs: &mut hecs::World,
            e: hecs::Entity,
            value: serde_json::Value,
        ) -> Result<(), String> {
            self.0.insert_from_value(ecs, e, value)
        }
        fn insert_default(&self, ecs: &mut hecs::World, e: hecs::Entity) {
            self.0.insert_default(ecs, e)
        }
        fn remove(&self, ecs: &mut hecs::World, e: hecs::Entity) {
            self.0.remove(ecs, e)
        }
        fn clone_component_into(
            &self,
            src: &hecs::World,
            se: hecs::Entity,
            dst: &mut hecs::World,
            de: hecs::Entity,
            reset_runtime: bool,
        ) {
            self.0.clone_component_into(src, se, dst, de, reset_runtime)
        }
        fn default_value(&self) -> serde_json::Value {
            self.0.default_value()
        }
        fn json_schema(&self) -> schemars::schema::RootSchema {
            self.0.json_schema()
        }
        fn summary_label(&self, ecs: &hecs::World, e: hecs::Entity) -> Option<String> {
            self.0.summary_label(ecs, e)
        }
    }
    register_global_component(ArcComp(comp));
}

pub fn standard_component_registry() -> Arc<ComponentRegistry> {
    ensure_builtin_components_registered();
    global_component_registry()
}
