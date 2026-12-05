//! `splax spline` live RPC + offline scene subcommands for parametric 3D splines.

use crate::rpc_client::RpcClient;
use crate::{CliErr, load_offline_state};
use clap::Subcommand;
use engine_command::bus::CommandBus;
use engine_command::command::{CommandSource, EngineCommand, EngineQuery};
use engine_curve::{ControlPoint, CurveKind, Spline3D, SplineComp, SplineSweepComp, SweepProfile};
use engine_ecs::components::EntityId;
use engine_ecs::world::EntityBlueprint;
use engine_scene::scene_doc::SceneDoc;
use engine_splat::PixelMaterialComp;
use engine_terrain::TerrainSplineKind;
use serde_json::json;
use std::path::Path;

fn save_scene_doc(state: &engine_command::bus::EngineState, path: &Path) -> Result<(), CliErr> {
    let doc = SceneDoc::from_world(&state.world);
    let is_json = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    if is_json {
        doc.save_json(path).map_err(CliErr::internal)
    } else {
        doc.save_ron(path).map_err(CliErr::internal)
    }
}

#[derive(Subcommand)]
pub enum SplineAction {
    /// Spawn a new parametric SplineComp entity (optionally with direct SplineSweepComp geometry)
    Create {
        #[arg(long, default_value = "Spline")]
        name: String,
        /// Control points formatted as "x,y,z;x,y,z;..."
        #[arg(long)]
        points: String,
        /// Curve kind: polyline | catmull_rom | cubic_bezier
        #[arg(long, default_value = "catmull_rom")]
        kind: String,
        #[arg(long)]
        closed: bool,
        #[arg(long, default_value_t = 0.25)]
        radius: f32,
        #[arg(long, default_value_t = 1.5)]
        width: f32,
        /// Attach direct parametric SplineSweepComp geometry (circle | rounded_rect | ribbon)
        #[arg(long)]
        sweep: Option<String>,
        #[arg(long)]
        out: Option<String>,
    },
    /// Inspect control points, arc length, and bounds of a SplineComp entity
    Inspect {
        #[arg(long)]
        entity: u64,
    },
    /// Sample a world-space position & Parallel Transport frame along a SplineComp
    Sample {
        #[arg(long)]
        entity: u64,
        /// Distance along spline (or `[0..1]` when `--normalized`)
        #[arg(long)]
        t: f32,
        #[arg(long)]
        normalized: bool,
    },
    /// Edit an existing SplineComp (add/move/remove point)
    Edit {
        #[arg(long)]
        entity: u64,
        /// Add point "x,y,z"
        #[arg(long)]
        add_point: Option<String>,
        /// Move point index (requires --pos)
        #[arg(long)]
        move_index: Option<usize>,
        /// Position "x,y,z" for --move-index
        #[arg(long)]
        pos: Option<String>,
        /// Remove point index
        #[arg(long)]
        remove_index: Option<usize>,
        #[arg(long)]
        radius: Option<f32>,
        #[arg(long)]
        width: Option<f32>,
        #[arg(long)]
        out: Option<String>,
    },
    /// Stamp a SplineComp entity onto a TerrainComp entity as a Road/River/Ridge
    ApplyTerrain {
        #[arg(long)]
        spline: u64,
        #[arg(long)]
        terrain: u64,
        /// road | river | ridge
        #[arg(long, default_value = "road")]
        kind: String,
        #[arg(long, default_value_t = 0.45)]
        depth: f32,
        #[arg(long, default_value_t = 0.75)]
        falloff: f32,
        #[arg(long)]
        out: Option<String>,
    },
}

fn parse_vec3(s: &str) -> Result<[f32; 3], CliErr> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| CliErr::validation(format!("Invalid vec3 '{s}' (expected x,y,z)")))?;
    if parts.len() != 3 || !parts.iter().all(|v| v.is_finite()) {
        return Err(CliErr::validation(format!("Invalid vec3 '{s}'")));
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn parse_points_list(spec: &str, radius: f32, width: f32) -> Result<Vec<ControlPoint>, CliErr> {
    let mut pts = Vec::new();
    for seg in spec.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let p = parse_vec3(seg)?;
        pts.push(ControlPoint::at(p).with_radius(radius).with_width(width));
    }
    if pts.len() < 2 {
        return Err(CliErr::validation("Spline requires at least 2 control points"));
    }
    Ok(pts)
}

fn parse_curve_kind(s: &str) -> Result<CurveKind, CliErr> {
    match s.trim().to_ascii_lowercase().as_str() {
        "polyline" | "linear" => Ok(CurveKind::Polyline),
        "catmull_rom" | "catmull" => Ok(CurveKind::CatmullRom),
        "cubic_bezier" | "bezier" => Ok(CurveKind::CubicBezier),
        other => Err(CliErr::validation(format!(
            "Unknown spline kind '{other}' (expected polyline | catmull_rom | cubic_bezier)"
        ))),
    }
}

fn parse_terrain_kind(s: &str) -> Result<TerrainSplineKind, CliErr> {
    match s.trim().to_ascii_lowercase().as_str() {
        "road" => Ok(TerrainSplineKind::Road),
        "river" => Ok(TerrainSplineKind::River),
        "ridge" => Ok(TerrainSplineKind::Ridge),
        other => Err(CliErr::validation(format!(
            "Unknown terrain spline kind '{other}' (expected road | river | ridge)"
        ))),
    }
}

fn build_create_command(
    name: String,
    points: &str,
    kind: &str,
    closed: bool,
    radius: f32,
    width: f32,
    sweep: Option<&str>,
) -> Result<EngineCommand, CliErr> {
    let ck = parse_curve_kind(kind)?;
    let pts = parse_points_list(points, radius, width)?;
    let mut spline = Spline3D {
        kind: ck,
        closed,
        points: pts,
        ..Default::default()
    };
    spline.sanitize();
    let mut bp = EntityBlueprint {
        name,
        ..Default::default()
    }
    .with_comp("spline", &SplineComp::from_spline(spline));
    if let Some(sw) = sweep {
        let profile = match sw.trim().to_ascii_lowercase().as_str() {
            "circle" => SweepProfile::Circle,
            "rounded_rect" | "rect" | "bridge" => SweepProfile::RoundedRect {
                aspect: 1.8,
                corner_radius: 0.2,
            },
            "ribbon" => SweepProfile::Ribbon { thickness: 0.14 },
            other => {
                return Err(CliErr::validation(format!(
                    "Unknown sweep profile '{other}' (expected circle | rounded_rect | ribbon)"
                )));
            }
        };
        bp = bp
            .with_comp(
                "spline_sweep",
                &SplineSweepComp {
                    profile,
                    ..Default::default()
                },
            )
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: [110, 175, 95],
                    roughness: 0.72,
                    ..Default::default()
                },
            );
    }
    Ok(EngineCommand::SpawnEntity { blueprint: bp })
}

pub fn run_spline_live(rpc: &RpcClient, action: &SplineAction) -> Result<serde_json::Value, CliErr> {
    match action {
        SplineAction::Create {
            name,
            points,
            kind,
            closed,
            radius,
            width,
            sweep,
            ..
        } => {
            let cmd = build_create_command(
                name.clone(),
                points,
                kind,
                *closed,
                *radius,
                *width,
                sweep.as_deref(),
            )?;
            rpc.call("engine.exec", json!({ "command": cmd }))
                .map_err(CliErr::from_rpc)
        }
        SplineAction::Inspect { entity } => rpc
            .call("engine.spline_inspect", json!({ "entity": entity }))
            .map_err(CliErr::from_rpc),
        SplineAction::Sample {
            entity,
            t,
            normalized,
        } => rpc
            .call(
                "engine.spline_sample",
                json!({ "entity": entity, "t": t, "normalized": normalized }),
            )
            .map_err(CliErr::from_rpc),
        SplineAction::Edit {
            entity,
            add_point,
            move_index,
            pos,
            remove_index,
            radius,
            width,
            ..
        } => {
            let cmd = build_edit_command(
                *entity,
                add_point.as_deref(),
                *move_index,
                pos.as_deref(),
                *remove_index,
                *radius,
                *width,
            )?;
            rpc.call("engine.exec", json!({ "command": cmd }))
                .map_err(CliErr::from_rpc)
        }
        SplineAction::ApplyTerrain {
            spline,
            terrain,
            kind,
            depth,
            falloff,
            ..
        } => {
            let cmd = EngineCommand::SplineApplyToTerrain {
                spline_entity: EntityId(*spline),
                terrain_entity: EntityId(*terrain),
                kind: parse_terrain_kind(kind)?,
                depth: *depth,
                falloff: *falloff,
                biome_id: None,
                flow_speed: None,
            };
            rpc.call("engine.exec", json!({ "command": cmd }))
                .map_err(CliErr::from_rpc)
        }
    }
}

fn build_edit_command(
    entity: u64,
    add_point: Option<&str>,
    move_index: Option<usize>,
    pos: Option<&str>,
    remove_index: Option<usize>,
    radius: Option<f32>,
    width: Option<f32>,
) -> Result<EngineCommand, CliErr> {
    if let Some(p_str) = add_point {
        let p = parse_vec3(p_str)?;
        let mut pt = ControlPoint::at(p);
        if let Some(r) = radius {
            pt.radius = r;
        }
        if let Some(w) = width {
            pt.width = w;
        }
        return Ok(EngineCommand::SplineAddPoint {
            entity: EntityId(entity),
            point: pt,
            index: None,
        });
    }
    if let Some(idx) = move_index {
        let p_str = pos.ok_or_else(|| CliErr::validation("--move-index requires --pos x,y,z"))?;
        let p = parse_vec3(p_str)?;
        return Ok(EngineCommand::SplineMovePoint {
            entity: EntityId(entity),
            index: idx,
            pos: p,
            handle_in: None,
            handle_out: None,
            radius,
            width,
            bank_deg: None,
        });
    }
    if let Some(idx) = remove_index {
        return Ok(EngineCommand::SplineRemovePoint {
            entity: EntityId(entity),
            index: idx,
        });
    }
    Err(CliErr::validation(
        "Provide one of --add-point, --move-index + --pos, or --remove-index",
    ))
}

pub fn run_spline_offline(
    action: &SplineAction,
    scene: Option<&Path>,
    preset: Option<&str>,
) -> Result<serde_json::Value, CliErr> {
    let mut state = load_offline_state(scene, preset)?;
    let mut bus = CommandBus::new();

    match action {
        SplineAction::Create {
            name,
            points,
            kind,
            closed,
            radius,
            width,
            sweep,
            out,
        } => {
            let cmd = build_create_command(
                name.clone(),
                points,
                kind,
                *closed,
                *radius,
                *width,
                sweep.as_deref(),
            )?;
            let (rec, _) = bus
                .execute(&mut state, CommandSource::Cli, cmd, None)
                .map_err(CliErr::internal)?;
            if let Some(p) = out {
                save_scene_doc(&state, Path::new(p))?;
            }
            let eid = rec.affected_entity.unwrap_or(EntityId(0));
            let info = bus
                .query_cpu(&state, EngineQuery::SplineInspect { entity: eid })
                .unwrap_or_else(|_| json!({ "entity_id": eid.0 }));
            Ok(json!({ "receipt": rec, "spline": info, "saved": out }))
        }
        SplineAction::Inspect { entity } => bus
            .query_cpu(&state, EngineQuery::SplineInspect { entity: EntityId(*entity) })
            .map_err(CliErr::internal),
        SplineAction::Sample {
            entity,
            t,
            normalized,
        } => bus
            .query_cpu(
                &state,
                EngineQuery::SplineSample {
                    entity: EntityId(*entity),
                    t: *t,
                    normalized: *normalized,
                },
            )
            .map_err(CliErr::internal),
        SplineAction::Edit {
            entity,
            add_point,
            move_index,
            pos,
            remove_index,
            radius,
            width,
            out,
        } => {
            let cmd = build_edit_command(
                *entity,
                add_point.as_deref(),
                *move_index,
                pos.as_deref(),
                *remove_index,
                *radius,
                *width,
            )?;
            let (rec, _) = bus
                .execute(&mut state, CommandSource::Cli, cmd, None)
                .map_err(CliErr::internal)?;
            if let Some(p) = out {
                save_scene_doc(&state, Path::new(p))?;
            }
            let info = bus
                .query_cpu(&state, EngineQuery::SplineInspect { entity: EntityId(*entity) })
                .unwrap_or_default();
            Ok(json!({ "receipt": rec, "spline": info, "saved": out }))
        }
        SplineAction::ApplyTerrain {
            spline,
            terrain,
            kind,
            depth,
            falloff,
            out,
        } => {
            let cmd = EngineCommand::SplineApplyToTerrain {
                spline_entity: EntityId(*spline),
                terrain_entity: EntityId(*terrain),
                kind: parse_terrain_kind(kind)?,
                depth: *depth,
                falloff: *falloff,
                biome_id: None,
                flow_speed: None,
            };
            let (rec, _) = bus
                .execute(&mut state, CommandSource::Cli, cmd, None)
                .map_err(CliErr::internal)?;
            if let Some(p) = out {
                save_scene_doc(&state, Path::new(p))?;
            }
            Ok(json!({ "receipt": rec, "saved": out }))
        }
    }
}
