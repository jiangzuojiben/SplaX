use crate::command::{EngineCommand, EngineQuery};
use engine_chemistry::EnvironmentFieldComp;
use engine_core::camera::OrbitCamera;
use engine_core::render_settings::RenderSettings;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::MpmBodyComp;
use engine_pcg::PcgWorldRecipe;
use engine_scene::scene_doc::SceneDoc;
use engine_terrain::TerrainComp;
use schemars::schema_for;

/// Dump machine-readable JSON Schema for agent self-discovery (`claw schema dump`).
pub fn dump_schema(target: &str) -> serde_json::Value {
    match target.to_ascii_lowercase().as_str() {
        "commands" | "command" => serde_json::to_value(schema_for!(EngineCommand)).unwrap(),
        "queries" | "query" => serde_json::to_value(schema_for!(EngineQuery)).unwrap(),
        "scene" => serde_json::to_value(schema_for!(SceneDoc)).unwrap(),
        "settings" | "style" => serde_json::to_value(schema_for!(RenderSettings)).unwrap(),
        "camera" => serde_json::to_value(schema_for!(OrbitCamera)).unwrap(),
        "mpm" | "physics" => serde_json::to_value(schema_for!(MpmBodyComp)).unwrap(),
        "terrain" => serde_json::to_value(schema_for!(TerrainComp)).unwrap(),
        "pcg" => serde_json::to_value(schema_for!(PcgWorldRecipe)).unwrap(),
        "chemistry" | "chem" => serde_json::to_value(schema_for!(EnvironmentFieldComp)).unwrap(),
        "destruct" | "voxel" => serde_json::to_value(schema_for!(DestructibleVoxelComp)).unwrap(),
        _ => serde_json::json!({
            "commands": schema_for!(EngineCommand),
            "queries": schema_for!(EngineQuery),
            "scene": schema_for!(SceneDoc),
            "settings": schema_for!(RenderSettings),
            "camera": schema_for!(OrbitCamera),
            "mpm_body": schema_for!(MpmBodyComp),
            "terrain": schema_for!(TerrainComp),
            "pcg": schema_for!(PcgWorldRecipe),
            "chemistry": schema_for!(EnvironmentFieldComp),
            "destruct": schema_for!(DestructibleVoxelComp),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_dump_produces_valid_json_objects() {
        for target in [
            "commands", "queries", "scene", "settings", "camera", "mpm", "terrain", "pcg",
            "chemistry", "destruct", "all",
        ] {
            let v = dump_schema(target);
            assert!(v.is_object(), "schema for {target} should be object");
        }
    }
}
