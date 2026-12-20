//! `splax vfx` & `splax contact` live RPC + offline validation/testing subcommands.

use crate::CliErr;
use crate::rpc_client::RpcClient;
use clap::Subcommand;
use engine_contact::{ContactEvent, ContactKind, ContactMatrixAsset};
use engine_vfx::VfxRecipeAsset;
use serde_json::json;
use std::path::Path;

#[derive(Subcommand)]
pub enum VfxAction {
    /// List built-in presets or loaded VFX recipes
    List,
    /// Validate a `.vfx.ron` Effect Recipe file offline
    Validate {
        #[arg(long)]
        file: String,
    },
    /// Spawn a VFX recipe at a 3D world position (Live RPC)
    Spawn {
        #[arg(long)]
        recipe: String,
        #[arg(long, default_value = "0,1,0")]
        pos: String,
        #[arg(long, default_value = "0,1,0")]
        normal: String,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
    },
    /// Inspect live VFX simulator status, active particle count & loaded recipes
    Inspect,
    /// Write a starter `.vfx.ron` preset to disk for authoring
    InitPreset {
        /// metal_sparks | dust_puff | wood_splinters | water_splash | fire_ember
        #[arg(long, default_value = "metal_sparks")]
        preset: String,
        #[arg(long)]
        out: String,
    },
}

#[derive(Subcommand)]
pub enum ContactAction {
    /// Inspect active Contact Response Matrix rules & dispatch stats
    Inspect {
        #[arg(long)]
        file: Option<String>,
    },
    /// Dry-run lookup `(surface_a × surface_b × kind)` against a `.contacts.ron` or default matrix
    Test {
        surface_a: String,
        surface_b: String,
        /// footstep | land | impact | scrape | slash | projectile_hit | fracture | chem_reaction
        #[arg(default_value = "slash")]
        kind: String,
        #[arg(long, default_value_t = 6.0)]
        impulse: f32,
        #[arg(long)]
        file: Option<String>,
    },
    /// Emit a live ContactEvent through the attached engine's Contact Matrix
    Emit {
        #[arg(long, default_value = "0,0.5,0")]
        pos: String,
        #[arg(long, default_value = "metal")]
        surface_a: String,
        #[arg(long, default_value = "stone")]
        surface_b: String,
        #[arg(long, default_value = "slash")]
        kind: String,
        #[arg(long, default_value_t = 6.0)]
        impulse: f32,
    },
    /// Validate a `.contacts.ron` matrix file offline
    Validate {
        #[arg(long)]
        file: String,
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

pub fn run_vfx_live(rpc: &RpcClient, action: &VfxAction) -> Result<serde_json::Value, CliErr> {
    match action {
        VfxAction::List | VfxAction::Inspect => rpc
            .call("engine.vfx_inspect", json!({}))
            .map_err(CliErr::from_rpc),
        VfxAction::Spawn {
            recipe,
            pos,
            normal,
            scale,
        } => {
            let p = parse_v3(pos)?;
            let n = parse_v3(normal)?;
            rpc.call(
                "engine.vfx_spawn",
                json!({ "recipe": recipe, "pos": p, "normal": n, "scale": scale }),
            )
            .map_err(CliErr::from_rpc)
        }
        VfxAction::Validate { file } => run_vfx_offline(&VfxAction::Validate { file: file.clone() }),
        VfxAction::InitPreset { preset, out } => run_vfx_offline(&VfxAction::InitPreset {
            preset: preset.clone(),
            out: out.clone(),
        }),
    }
}

pub fn run_vfx_offline(action: &VfxAction) -> Result<serde_json::Value, CliErr> {
    match action {
        VfxAction::List | VfxAction::Inspect => {
            let presets: Vec<_> = VfxRecipeAsset::builtin_presets()
                .into_iter()
                .map(|r| {
                    json!({
                        "name": r.name,
                        "description": r.description,
                        "layers": r.layers.len(),
                    })
                })
                .collect();
            Ok(json!({ "builtin_presets": presets }))
        }
        VfxAction::Validate { file } => {
            let src = std::fs::read_to_string(file)
                .map_err(|e| CliErr::not_found(format!("Cannot read '{file}': {e}")))?;
            let asset = VfxRecipeAsset::from_ron(&src).map_err(CliErr::validation)?;
            let errors = asset.validate();
            if !errors.is_empty() {
                return Err(CliErr::validation(errors.join("; ")));
            }
            Ok(json!({
                "valid": true,
                "name": asset.name,
                "layers": asset.layers.len(),
            }))
        }
        VfxAction::InitPreset { preset, out } => {
            let asset = match preset.trim().to_ascii_lowercase().as_str() {
                "metal_sparks" => VfxRecipeAsset::preset_metal_sparks(),
                "dust_puff" => VfxRecipeAsset::preset_dust_puff(),
                "wood_splinters" => VfxRecipeAsset::preset_wood_splinters(),
                "water_splash" => VfxRecipeAsset::preset_water_splash(),
                "fire_ember" => VfxRecipeAsset::preset_fire_ember(),
                other => {
                    return Err(CliErr::validation(format!(
                        "Unknown VFX preset '{other}'"
                    )));
                }
            };
            let ron_s = asset.to_ron_pretty().map_err(CliErr::internal)?;
            let p = Path::new(out);
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            std::fs::write(p, ron_s).map_err(|e| CliErr::internal(format!("Write failed: {e}")))?;
            Ok(json!({ "saved": out, "name": asset.name }))
        }
        VfxAction::Spawn { .. } => Err(CliErr::validation(
            "`splax vfx spawn` requires `--attach auto` to target a live Studio/Player session",
        )),
    }
}

pub fn run_contact_live(
    rpc: &RpcClient,
    action: &ContactAction,
) -> Result<serde_json::Value, CliErr> {
    match action {
        ContactAction::Inspect { .. } => rpc
            .call("engine.contact_inspect", json!({}))
            .map_err(CliErr::from_rpc),
        ContactAction::Emit {
            pos,
            surface_a,
            surface_b,
            kind,
            impulse,
        } => {
            let p = parse_v3(pos)?;
            let ck = ContactKind::parse(kind)
                .ok_or_else(|| CliErr::validation(format!("Unknown contact kind '{kind}'")))?;
            rpc.call(
                "engine.contact_emit",
                json!({
                    "pos": p,
                    "normal": [0.0, 1.0, 0.0],
                    "surface_a": surface_a,
                    "surface_b": surface_b,
                    "kind": ck,
                    "impulse": impulse,
                }),
            )
            .map_err(CliErr::from_rpc)
        }
        other => run_contact_offline(other),
    }
}

pub fn run_contact_offline(action: &ContactAction) -> Result<serde_json::Value, CliErr> {
    let load_matrix = |file: Option<&str>| -> Result<ContactMatrixAsset, CliErr> {
        if let Some(f) = file {
            let src = std::fs::read_to_string(f)
                .map_err(|e| CliErr::not_found(format!("Cannot read '{f}': {e}")))?;
            ContactMatrixAsset::from_ron(&src).map_err(CliErr::validation)
        } else {
            Ok(ContactMatrixAsset::default_gameplay_matrix())
        }
    };
    match action {
        ContactAction::Inspect { file } => {
            let m = load_matrix(file.as_deref())?;
            Ok(json!({
                "name": m.name,
                "rule_count": m.rules.len(),
                "rules": m.rules,
            }))
        }
        ContactAction::Test {
            surface_a,
            surface_b,
            kind,
            impulse,
            file,
        } => {
            let m = load_matrix(file.as_deref())?;
            let ck = ContactKind::parse(kind)
                .ok_or_else(|| CliErr::validation(format!("Unknown contact kind '{kind}'")))?;
            let ev = ContactEvent {
                pos: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                surface_a: surface_a.clone(),
                surface_b: surface_b.clone(),
                kind: ck.clone(),
                impulse: *impulse,
                entity_a: None,
                entity_b: None,
                player_index: Some(0),
                ..Default::default()
            };
            let plan = m.resolve(&ev);
            Ok(json!({
                "matched": plan.is_some(),
                "query": { "surface_a": surface_a, "surface_b": surface_b, "kind": ck, "impulse": impulse },
                "plan": plan,
            }))
        }
        ContactAction::Validate { file } => {
            let m = load_matrix(Some(file))?;
            Ok(json!({ "valid": true, "name": m.name, "rule_count": m.rules.len() }))
        }
        ContactAction::Emit { .. } => Err(CliErr::validation(
            "`splax contact emit` requires `--attach auto` (use `splax contact test` for offline dry-run)",
        )),
    }
}
