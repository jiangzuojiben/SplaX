pub mod audio_preset;
pub mod blueprint;
pub mod demo_scripts;
pub mod gameplay_preset;
pub mod living_world_preset;
pub mod presets;

pub use audio_preset::preset_audio_showcase;
pub use blueprint::{SampleBlueprint, spawn_sample};
pub use demo_scripts::{
    FIRE_TRAP_LUAU, GATE_SENSOR_LUAU, HEAL_SHRINE_LUAU, sample_audio_cue_routes,
    sample_builtin_scripts, sample_rtpc_bindings,
};
pub use gameplay_preset::preset_gameplay_arena;
pub use living_world_preset::living_world_preset_world;
pub use presets::{
    preset_anim_showcase, preset_authoring_showcase, preset_gas_arena, preset_mpm_playground,
    preset_terrain_valley,
};

use engine_ecs::world::GameWorld;
use engine_scene::ink_studio::import_scene_script;
use engine_splat::baker::{
    preset_floating_island, preset_footprint_showcase, preset_retro_monolith,
};

/// Canonical list of optional showcase preset names (strictly outside the closed-source runtime core!).
pub const BUILTIN_PRESETS: &[&str] = &[
    "audio_showcase",
    "gameplay_arena",
    "authoring_showcase",
    "living_world",
    "terrain_valley",
    "anim_showcase",
    "gas_arena",
    "mpm_playground",
    "floating_island",
    "retro_monolith",
    "footprint_showcase",
];

pub fn builtin_world_by_name(name: &str) -> Option<GameWorld> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "audio_showcase" | "audio-showcase" | "audio" | "wwise_showcase" => {
            return Some(preset_audio_showcase());
        }
        "gameplay_arena" | "gameplay-arena" | "gameplay" | "kcc_arena" => {
            return Some(preset_gameplay_arena());
        }
        "authoring_showcase" | "authoring-showcase" | "authoring" | "ink_showcase" => {
            return Some(preset_authoring_showcase());
        }
        "living_world" | "living-world" | "living" => {
            return Some(living_world_preset_world());
        }
        "mpm_playground" | "mpm-playground" | "mpm" => return Some(preset_mpm_playground()),
        "gas_arena" | "gas-arena" | "gas" => return Some(preset_gas_arena()),
        "anim_showcase" | "anim-showcase" | "anim" | "animation" => {
            return Some(preset_anim_showcase());
        }
        "terrain_valley" | "terrain-valley" | "valley" | "terrain" => {
            return Some(preset_terrain_valley());
        }
        _ => {}
    }
    let script = match lower.as_str() {
        "floating_island" | "floating-island" | "island" => preset_floating_island(),
        "retro_monolith" | "retro-monolith" | "monolith" => preset_retro_monolith(),
        "footprint_showcase" | "footprint-showcase" | "footprints" => preset_footprint_showcase(),
        _ => return None,
    };
    Some(import_scene_script(&script))
}
