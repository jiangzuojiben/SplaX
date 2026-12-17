pub mod audio_preset;
pub mod blueprint;
pub mod curve_vfx_cinematics_presets;
pub mod demo_scripts;
pub mod diorama_micro_motion_preset;
pub mod gameplay_preset;
pub mod infra_debug_preset;
pub mod living_world_preset;
pub mod presets;
pub mod render_physics_presets;
pub mod snow_stoat_preset;
pub mod ui_input_preset;
pub mod water_presets;
pub mod wind_preset;
pub mod world_sim_presets;

pub use audio_preset::preset_audio_showcase;
pub use blueprint::{SampleBlueprint, spawn_sample};
pub use curve_vfx_cinematics_presets::{
    preset_cinematics_studio_lab, preset_curve_spline_lab, preset_vfx_contact_lab,
};
pub use demo_scripts::{
    FIRE_TRAP_LUAU, GATE_SENSOR_LUAU, HEAL_SHRINE_LUAU, sample_audio_cue_routes,
    sample_builtin_scripts, sample_rtpc_bindings,
};
pub use diorama_micro_motion_preset::preset_diorama_micro_motion_lab;
pub use gameplay_preset::preset_gameplay_arena;
pub use infra_debug_preset::{INFRA_DEBUG_PROBE_LUAU, preset_infra_debug_lab};
pub use living_world_preset::living_world_preset_world;
pub use presets::{
    preset_anim_showcase, preset_authoring_showcase, preset_gas_arena, preset_modeling_showcase,
    preset_mpm_playground, preset_terrain_valley,
};
pub use render_physics_presets::preset_mpm_stress_lab;
pub use snow_stoat_preset::{
    SNOW_STOAT_PAINTER_LUAU, SNOW_STOAT_PAINTER_MODULE, preset_snow_stoat_painter,
    snow_stoat_editor_camera, snow_stoat_render_settings, spawn_snow_stoat_rig,
};
pub use ui_input_preset::{
    UI_SANDBOX_HUD_LUAU, UI_SANDBOX_HUD_MODULE, preset_ui_input_sandbox,
};
pub use wind_preset::preset_wind_field_lab;
pub use water_presets::{
    preset_water_night_canal, preset_water_ocean_coast, preset_water_river_waterfall,
    water_showcase_editor_camera, water_showcase_render_settings,
};
pub use world_sim_presets::{
    chemistry_destruct_lab_editor_camera, chemistry_destruct_lab_render_settings,
    preset_chemistry_destruct_lab, preset_pcg_biomes_lab,
};

use engine_ecs::world::GameWorld;
use engine_scene::ink_studio::import_scene_script;
use engine_splat::baker::{
    preset_floating_island, preset_footprint_showcase, preset_retro_monolith,
};

/// Canonical list of optional showcase preset names (strictly outside the closed-source runtime core!).
pub const BUILTIN_PRESETS: &[&str] = &[
    "audio_showcase",
    "modeling_showcase",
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
    // Module test labs (Teamwork full-module matrix)
    "curve_spline_lab",
    "vfx_contact_lab",
    "cinematics_studio_lab",
    "ui_input_sandbox",
    "chemistry_destruct_lab",
    "pcg_biomes_lab",
    "mpm_stress_lab",
    "infra_debug_lab",
    "wind_field_lab",
    "diorama_micro_motion_lab",
    "water_ocean_coast",
    "water_river_waterfall",
    "water_night_canal",
    "snow_stoat_painter",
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
        "modeling_showcase" | "modeling-showcase" | "modeling" => {
            return Some(preset_modeling_showcase());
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
        "curve_spline_lab" | "curve-spline-lab" | "curve" | "spline" => {
            return Some(preset_curve_spline_lab());
        }
        "vfx_contact_lab" | "vfx-contact-lab" | "vfx" | "contacts" => {
            return Some(preset_vfx_contact_lab());
        }
        "cinematics_studio_lab" | "cinematics-studio-lab" | "cinematics" | "sequencer" => {
            return Some(preset_cinematics_studio_lab());
        }
        "ui_input_sandbox" | "ui-input-sandbox" | "ui_input" | "ui" | "input" => {
            return Some(preset_ui_input_sandbox());
        }
        "snow_stoat_painter" | "snow-stoat-painter" | "snow_stoat" | "stoat" => {
            return Some(preset_snow_stoat_painter());
        }
        "chemistry_destruct_lab" | "chemistry-destruct-lab" | "chemistry" | "destruct" => {
            return Some(preset_chemistry_destruct_lab());
        }
        "pcg_biomes_lab" | "pcg-biomes-lab" | "pcg" | "biomes" => {
            return Some(preset_pcg_biomes_lab());
        }
        "mpm_stress_lab" | "mpm-stress-lab" | "mpm_stress" => {
            return Some(preset_mpm_stress_lab());
        }
        "infra_debug_lab" | "infra-debug-lab" | "infra" | "debug" => {
            return Some(preset_infra_debug_lab());
        }
        "wind_field_lab" | "wind-field-lab" | "wind" => {
            return Some(preset_wind_field_lab());
        }
        "diorama_micro_motion_lab" | "diorama-micro-motion-lab" | "diorama" => {
            return Some(preset_diorama_micro_motion_lab());
        }
        "water_ocean_coast" | "water-ocean-coast" => {
            return Some(preset_water_ocean_coast());
        }
        "water_river_waterfall" | "water-river-waterfall" => {
            return Some(preset_water_river_waterfall());
        }
        "water_night_canal" | "water-night-canal" => {
            return Some(preset_water_night_canal());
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
