pub mod audio;
pub mod cinematics_bridge;
pub mod contact_bridge;
pub(crate) mod gameplay;
pub mod grading_harness;
pub mod harness_bridge;
pub mod host;
pub mod ipc;
pub mod lighting_harness;
pub mod living_fx_bridge;
pub mod mpm_builder;
pub mod native_plugins;
pub mod recorder;
pub mod rpc;
pub mod schedule;
pub(crate) mod script_shim;
pub mod semantic_motion_bridge;
pub mod terrain_bridge;
pub mod ui_bridge;
pub mod vfx_bridge;
pub mod video_bridge;
pub mod volume_sync;
pub mod water_bridge;
pub mod wind_bridge;

#[cfg(all(test, feature = "scripting"))]
mod audio_tests;
#[cfg(all(test, feature = "scripting"))]
mod cinematics_tests;
#[cfg(all(test, feature = "scripting"))]
mod curve_tests;
#[cfg(all(test, feature = "scripting"))]
mod curve_vfx_cinematics_scene_tests;
#[cfg(all(test, feature = "scripting"))]
mod debug_tests;
#[cfg(all(test, feature = "scripting"))]
mod dual_viewport_tests;
#[cfg(all(test, feature = "scripting"))]
mod gameplay_tests;
#[cfg(all(test, feature = "scripting"))]
mod infra_debug_scene_tests;
#[cfg(all(test, feature = "scripting"))]
mod input_tests;
#[cfg(all(test, feature = "scripting"))]
mod living_world_tests;
#[cfg(all(test, feature = "scripting"))]
mod render_physics_scene_tests;
#[cfg(all(test, feature = "scripting"))]
mod req04_anim_contact_tests;
#[cfg(all(test, feature = "scripting"))]
mod scene_matrix_tests;
#[cfg(all(test, feature = "scripting"))]
mod ui_input_scene_tests;
#[cfg(all(test, feature = "scripting"))]
mod vfx_tests;
#[cfg(all(test, feature = "scripting"))]
mod volume_tests;
#[cfg(all(test, feature = "scripting"))]
mod water_scene_tests;
#[cfg(all(test, feature = "scripting"))]
mod wind_field_scene_tests;
#[cfg(all(test, feature = "scripting"))]
mod world_sim_scene_tests;
