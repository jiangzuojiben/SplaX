//! `splax wind` live RPC + offline headless 3D Wind Field inspection & sampling subcommands.

use crate::CliErr;
use crate::rpc_client::RpcClient;
use clap::Subcommand;
use engine_ecs::world::GameWorld;
use engine_runtime::wind_bridge::{
    collect_wind_motors_and_obstacles, find_active_wind_field, resolve_wind_focus_pos,
};
use engine_scene::scene_doc::SceneDoc;
use engine_wind::WindFieldState;
use glam::Vec3;
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;

#[derive(Subcommand)]
pub enum WindAction {
    /// Inspect active 3D Wind Field configuration, motors, gusts, foliage splats, and GPU dispatch count
    Inspect {
        /// Optional number of offline CPU warmup steps when running without --attach
        #[arg(long, default_value_t = 15)]
        steps: u32,
    },
    /// Sample instantaneous 3D wind velocity, turbulence, and gust factor at a world position
    Sample {
        #[arg(long, default_value = "0,1.5,0", allow_hyphen_values = true)]
        pos: String,
        #[arg(long, default_value_t = 15)]
        steps: u32,
    },
    /// Inject a transient decaying wind impulse into the live attached 3D Wind Field
    Impulse {
        #[arg(long, default_value = "0,1.0,0", allow_hyphen_values = true)]
        pos: String,
        #[arg(long, default_value = "1,0,0", allow_hyphen_values = true)]
        dir: String,
        #[arg(long, default_value_t = 18.0, allow_hyphen_values = true)]
        strength: f32,
        #[arg(long, default_value_t = 3.5)]
        radius: f32,
        #[arg(long, default_value_t = 0.5)]
        ttl: f32,
    },
}

fn parse_v3(s: &str) -> Result<[f32; 3], CliErr> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| CliErr::validation(format!("Invalid vec3 '{s}'")))?;
    if parts.len() != 3 || !parts.iter().all(|v| v.is_finite()) {
        return Err(CliErr::validation(format!("Invalid vec3 '{s}'")));
    }
    Ok([parts[0], parts[1], parts[2]])
}

pub fn run_wind_live(rpc: &RpcClient, action: &WindAction) -> Result<serde_json::Value, CliErr> {
    match action {
        WindAction::Inspect { .. } => rpc
            .call("engine.wind_inspect", json!({}))
            .map_err(CliErr::from_rpc),
        WindAction::Sample { pos, .. } => {
            let p = parse_v3(pos)?;
            rpc.call("engine.wind_sample", json!({ "pos": p }))
                .map_err(CliErr::from_rpc)
        }
        WindAction::Impulse {
            pos,
            dir,
            strength,
            radius,
            ttl,
        } => {
            let p = parse_v3(pos)?;
            let d = parse_v3(dir)?;
            rpc.call(
                "engine.wind_impulse",
                json!({
                    "pos": p,
                    "dir": d,
                    "strength": strength,
                    "radius": radius,
                    "ttl": ttl,
                }),
            )
            .map_err(CliErr::from_rpc)
        }
    }
}

fn load_world_offline(scene: Option<&Path>, preset: Option<&str>) -> Result<GameWorld, CliErr> {
    engine_scene::plugins::ensure_builtin_components_registered();
    if let Some(p) = scene {
        let doc = SceneDoc::load_from_path(p).map_err(|e| CliErr::internal(format!("{e}")))?;
        return Ok(doc.to_world());
    }
    let name = preset.unwrap_or("wind_field_lab");
    engine_samples::builtin_world_by_name(name)
        .ok_or_else(|| CliErr::validation(format!("Unknown preset '{name}'")))
}

pub fn run_wind_offline(
    action: &WindAction,
    scene: Option<&Path>,
    preset: Option<&str>,
) -> Result<serde_json::Value, CliErr> {
    let mut world = load_world_offline(scene, preset)?;
    world.rebuild_children_and_transforms();

    let Some((_wid, cfg)) = find_active_wind_field(&world) else {
        return Ok(json!({
            "enabled": false,
            "message": "Scene contains no active WindFieldComp",
        }));
    };

    let mut state = WindFieldState::new();
    let mut prev_pos = HashMap::new();
    let focus = resolve_wind_focus_pos(&world, Vec3::ZERO);

    match action {
        WindAction::Inspect { steps } => {
            for _ in 0..(*steps).max(1).min(240) {
                let (motors, _obs, therm) =
                    collect_wind_motors_and_obstacles(&world, &cfg, &mut prev_pos, 1.0 / 60.0);
                state.step(&cfg, focus, motors, therm, 1.0 / 60.0);
            }
            let stats = state.stats(cfg.streak_count as usize, 0, 0, 0);
            Ok(serde_json::to_value(&stats).unwrap_or_default())
        }
        WindAction::Sample { pos, steps } => {
            let p = parse_v3(pos)?;
            for _ in 0..(*steps).max(1).min(240) {
                let (motors, _obs, therm) =
                    collect_wind_motors_and_obstacles(&world, &cfg, &mut prev_pos, 1.0 / 60.0);
                state.step(&cfg, focus, motors, therm, 1.0 / 60.0);
            }
            let s = state.sample_world(Vec3::from(p));
            Ok(json!({
                "pos": p,
                "velocity": s.velocity,
                "speed": s.speed(),
                "turbulence": s.turbulence,
                "gust": s.gust,
            }))
        }
        WindAction::Impulse {
            pos,
            dir,
            strength,
            radius,
            ttl,
        } => {
            let p = parse_v3(pos)?;
            let d = parse_v3(dir)?;
            state.add_transient_impulse(Vec3::from(p), Vec3::from(d), *strength, *radius, *ttl);
            let (motors, _obs, therm) =
                collect_wind_motors_and_obstacles(&world, &cfg, &mut prev_pos, 1.0 / 60.0);
            state.step(&cfg, focus, motors, therm, 1.0 / 60.0);
            let s = state.sample_world(Vec3::from(p));
            Ok(json!({
                "injected": true,
                "sampled_at_origin": {
                    "velocity": s.velocity,
                    "speed": s.speed(),
                    "turbulence": s.turbulence,
                }
            }))
        }
    }
}
