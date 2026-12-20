use crate::command::{EngineCommand, EngineQuery};
use engine_anim::{AnimPlayerComp, SkeletonComp};
use engine_audio::{AudioBankComp, AudioListenerComp, AudioRoomComp, AudioSourceComp};
use engine_chemistry::EnvironmentFieldComp;
use engine_core::camera::OrbitCamera;
use engine_render_config::render_settings::{RenderSettings, VolumeSettings, VolumetricFogSettings};
use engine_curve::{
    ColorGradient, ControlPoint, Curve1D, Easing, Spline3D, SplineComp, SplineFollowerComp,
    SplineSweepComp, SweepProfile,
};
use engine_contact::{
    ContactEvent, ContactMarkDef, ContactMatrixAsset, ContactRule, SurfaceMaterialComp,
};
use engine_vfx::{RibbonTrailComp, VfxEmitterComp, VfxRecipeAsset};
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::MpmBodyComp;
use engine_ecs::registry::global_component_registry;
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_gameplay::{CharacterControllerComp, NavAgentComp, NavGridComp, TriggerVolumeComp};
use engine_gas::AbilitySystemComp;
use engine_pcg::PcgWorldRecipe;
use engine_scene::scene_doc::SceneDoc;
use engine_splat::paint::SplatPaintLayerComp;
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_terrain::TerrainComp;
use engine_ui::UiCanvasComp;
use engine_input::{
    InputActionDef, InputConfigAsset, InputMappingContext, InputModifier, InputRebindOverrides,
    InputReplayTrack, InputTrigger, PlayerInputComp,
};
use engine_debug::{
    CVarEntry, CollapsedLogRecord, DebugPrimitive, LogAssertSpec, LogQuery, LogRecord, LogSummary,
    ProfilerStats,
};
use engine_vfs::ProjectManifest;
use engine_volume::VolumeComp;
use schemars::schema_for;

/// Canonical list of supported `splax schema dump <target>` names.
pub const SCHEMA_TARGETS: &[&str] = &[
    "all",
    "commands",
    "queries",
    "scene",
    "blueprint",
    "patch",
    "components",
    "settings",
    "camera",
    "project",
    "ui",
    "audio",
    "gameplay",
    "gas",
    "anim",
    "mpm",
    "terrain",
    "pcg",
    "chemistry",
    "destruct",
    "paint",
    "sprite",
    "volume",
    "input",
    "debug",
    "curve",
    "vfx",
    "contacts",
    "cinematics",
];

/// Fallible machine-readable JSON Schema dumper (returns `Err` on unknown target so CLI exits with code 2).
pub fn try_dump_schema(target: &str) -> Result<serde_json::Value, String> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let v = match target.to_ascii_lowercase().as_str() {
        "commands" | "command" => serde_json::to_value(schema_for!(EngineCommand)).unwrap(),
        "queries" | "query" => serde_json::to_value(schema_for!(EngineQuery)).unwrap(),
        "scene" => serde_json::to_value(schema_for!(SceneDoc)).unwrap(),
        "blueprint" | "entity" => serde_json::to_value(schema_for!(EntityBlueprint)).unwrap(),
        "patch" => serde_json::to_value(schema_for!(EntityPatch)).unwrap(),
        "components" => {
            let reg = global_component_registry();
            let items: Vec<serde_json::Value> = reg
                .iter()
                .map(|c| {
                    serde_json::json!({
                        "type_id": c.meta().type_id,
                        "display_name": c.meta().display_name,
                        "category": c.meta().category,
                        "schema": c.json_schema(),
                    })
                })
                .collect();
            serde_json::json!({ "component_count": items.len(), "components": items })
        }
        "settings" | "style" | "render_settings" => {
            serde_json::to_value(schema_for!(RenderSettings)).unwrap()
        }
        "camera" => serde_json::to_value(schema_for!(OrbitCamera)).unwrap(),
        "project" | "manifest" => serde_json::to_value(schema_for!(ProjectManifest)).unwrap(),
        "ui" | "hud" => serde_json::to_value(schema_for!(UiCanvasComp)).unwrap(),
        "audio" => serde_json::json!({
            "audio_listener": schema_for!(AudioListenerComp),
            "audio_source": schema_for!(AudioSourceComp),
            "audio_room": schema_for!(AudioRoomComp),
            "audio_bank": schema_for!(AudioBankComp),
        }),
        "gameplay" | "kcc" | "nav" | "trigger" => serde_json::json!({
            "character_controller": schema_for!(CharacterControllerComp),
            "trigger_volume": schema_for!(TriggerVolumeComp),
            "nav_grid": schema_for!(NavGridComp),
            "nav_agent": schema_for!(NavAgentComp),
        }),
        "gas" | "abilities" => serde_json::to_value(schema_for!(AbilitySystemComp)).unwrap(),
        "anim" | "skeleton" => serde_json::json!({
            "skeleton": schema_for!(SkeletonComp),
            "anim_player": schema_for!(AnimPlayerComp),
        }),
        "mpm" | "physics" => serde_json::to_value(schema_for!(MpmBodyComp)).unwrap(),
        "terrain" => serde_json::to_value(schema_for!(TerrainComp)).unwrap(),
        "pcg" => serde_json::to_value(schema_for!(PcgWorldRecipe)).unwrap(),
        "chemistry" | "chem" => serde_json::to_value(schema_for!(EnvironmentFieldComp)).unwrap(),
        "destruct" | "voxel" => serde_json::to_value(schema_for!(DestructibleVoxelComp)).unwrap(),
        "paint" => serde_json::to_value(schema_for!(SplatPaintLayerComp)).unwrap(),
        "sprite" => serde_json::to_value(schema_for!(SpriteExtrudeComp)).unwrap(),
        "volume" => serde_json::json!({
            "volume_comp": schema_for!(VolumeComp),
            "volume_settings": schema_for!(VolumeSettings),
            "volumetric_fog": schema_for!(VolumetricFogSettings),
        }),
        "input" | "enhanced_input" => serde_json::json!({
            "input_config_asset": schema_for!(InputConfigAsset),
            "input_action_def": schema_for!(InputActionDef),
            "input_mapping_context": schema_for!(InputMappingContext),
            "input_modifier": schema_for!(InputModifier),
            "input_trigger": schema_for!(InputTrigger),
            "player_input_comp": schema_for!(PlayerInputComp),
            "input_rebind_overrides": schema_for!(InputRebindOverrides),
            "input_replay_track": schema_for!(InputReplayTrack),
        }),
        "debug" | "log" | "profiler" => serde_json::json!({
            "log_record": schema_for!(LogRecord),
            "collapsed_log_record": schema_for!(CollapsedLogRecord),
            "log_query": schema_for!(LogQuery),
            "log_summary": schema_for!(LogSummary),
            "log_assert_spec": schema_for!(LogAssertSpec),
            "cvar_entry": schema_for!(CVarEntry),
            "debug_primitive": schema_for!(DebugPrimitive),
            "profiler_stats": schema_for!(ProfilerStats),
        }),
        "all" => serde_json::json!({
            "commands": schema_for!(EngineCommand),
            "queries": schema_for!(EngineQuery),
            "scene": schema_for!(SceneDoc),
            "blueprint": schema_for!(EntityBlueprint),
            "patch": schema_for!(EntityPatch),
            "settings": schema_for!(RenderSettings),
            "camera": schema_for!(OrbitCamera),
            "project": schema_for!(ProjectManifest),
            "ui_canvas": schema_for!(UiCanvasComp),
            "audio_source": schema_for!(AudioSourceComp),
            "character_controller": schema_for!(CharacterControllerComp),
            "ability_system": schema_for!(AbilitySystemComp),
            "anim_player": schema_for!(AnimPlayerComp),
            "mpm_body": schema_for!(MpmBodyComp),
            "terrain": schema_for!(TerrainComp),
            "pcg": schema_for!(PcgWorldRecipe),
            "chemistry": schema_for!(EnvironmentFieldComp),
            "destruct": schema_for!(DestructibleVoxelComp),
            "splat_paint_layer": schema_for!(SplatPaintLayerComp),
            "sprite_extrude": schema_for!(SpriteExtrudeComp),
            "volume": schema_for!(VolumeComp),
            "spline": schema_for!(SplineComp),
            "spline_follower": schema_for!(SplineFollowerComp),
            "spline_sweep": schema_for!(SplineSweepComp),
            "vfx_emitter": schema_for!(VfxEmitterComp),
            "ribbon_trail": schema_for!(RibbonTrailComp),
            "surface_material": schema_for!(SurfaceMaterialComp),
        }),
        "curve" | "spline" => serde_json::json!({
            "easing": schema_for!(Easing),
            "curve1d": schema_for!(Curve1D),
            "color_gradient": schema_for!(ColorGradient),
            "control_point": schema_for!(ControlPoint),
            "spline3d": schema_for!(Spline3D),
            "sweep_profile": schema_for!(SweepProfile),
            "spline_comp": schema_for!(SplineComp),
            "spline_follower_comp": schema_for!(SplineFollowerComp),
            "spline_sweep_comp": schema_for!(SplineSweepComp),
        }),
        "vfx" => serde_json::json!({
            "vfx_recipe": schema_for!(VfxRecipeAsset),
            "vfx_emitter": schema_for!(VfxEmitterComp),
            "ribbon_trail": schema_for!(RibbonTrailComp),
        }),
        "contacts" | "contact" => serde_json::json!({
            "contact_matrix": schema_for!(ContactMatrixAsset),
            "contact_rule": schema_for!(ContactRule),
            "contact_mark": schema_for!(ContactMarkDef),
            "contact_event": schema_for!(ContactEvent),
            "surface_material": schema_for!(SurfaceMaterialComp),
        }),
        "cinematics" | "sequencer" | "vcam" => serde_json::json!({
            "virtual_camera_comp": schema_for!(engine_cinematics::VirtualCameraComp),
            "camera_brain_comp": schema_for!(engine_cinematics::CameraBrainComp),
            "sequencer_comp": schema_for!(engine_cinematics::SequencerComp),
            "sequence_asset": schema_for!(engine_cinematics::SequenceAsset),
            "sequence_track": schema_for!(engine_cinematics::SequenceTrack),
            "resolved_camera_pose": schema_for!(engine_cinematics::ResolvedCameraPose),
        }),
        other => {
            return Err(format!(
                "Unknown schema target '{other}'. Valid targets: {}",
                SCHEMA_TARGETS.join(", ")
            ));
        }
    };
    Ok(v)
}

/// Dump machine-readable JSON Schema for agent self-discovery (`splax schema dump`).
pub fn dump_schema(target: &str) -> serde_json::Value {
    try_dump_schema(target).unwrap_or_else(|_| try_dump_schema("all").unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_dump_produces_valid_json_objects_and_rejects_unknown() {
        for target in SCHEMA_TARGETS {
            let v = try_dump_schema(target).expect(target);
            assert!(v.is_object(), "schema for {target} should be object");
        }
        assert!(try_dump_schema("nonexistent_xyz").is_err());
    }
}
