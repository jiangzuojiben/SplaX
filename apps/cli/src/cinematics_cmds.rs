//! `splax cam` & `splax seq` live RPC + offline headless trailer suite commands.

use crate::rpc_client::RpcClient;
use crate::{CliErr, load_offline_state};
use clap::Subcommand;
use engine_cinematics::{SequenceAsset, SequencerComp, VirtualCameraComp};
use engine_ecs::components::{CameraComp, EntityId, Name};
use engine_gpu::context::GpuContext;
use engine_runtime::cinematics_bridge::SequenceRenderOptions;
use engine_runtime::host::EngineHost;
use serde_json::json;
use std::path::{Path, PathBuf};

#[derive(Subcommand)]
pub enum CamAction {
    /// List all VirtualCameraComp & fallback CameraComp entities sorted by priority
    List,
    /// Cut immediately to a target virtual camera entity
    Cut {
        #[arg(long)]
        entity: u64,
    },
    /// Smoothly blend the CameraBrain to a target virtual camera with easing
    Blend {
        #[arg(long)]
        entity: u64,
        #[arg(long, default_value_t = 0.65)]
        duration: f32,
        #[arg(long, default_value = "ease_in_out")]
        easing: String,
    },
}

#[derive(Subcommand)]
pub enum SeqAction {
    /// Inspect SequencerComp entities, tracks, playback time, and recorded events
    Inspect {
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Validate a .seq.ron file or scene SequencerComp for sub-sequence cycles and depth limits
    Validate {
        /// Optional path to a .seq.ron file (if omitted, validates scene SequencerComp)
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Scrub a SequencerComp to a specific timestamp (non-destructive Edit preview or Play seek)
    Scrub {
        #[arg(long)]
        time: f32,
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Play a SequencerComp entity
    Play {
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Pause a SequencerComp entity
    Pause {
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Stop and reset a SequencerComp entity
    Stop {
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Write a built-in starter .seq.ron preset (`boss_intro`) to disk
    InitPreset {
        #[arg(long, default_value = "boss_intro")]
        preset: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Deterministic headless trailer renderer: PNG frame sequence + Contact Sheet + manifest + optional WAV sidecar
    Render {
        /// Optional path to a .seq.ron file (uses scene SequencerComp or built-in preset if omitted)
        #[arg(long)]
        seq: Option<PathBuf>,
        #[arg(long)]
        entity: Option<u64>,
        #[arg(long, default_value = "out_seq")]
        out: PathBuf,
        #[arg(long, default_value_t = 640)]
        width: u32,
        #[arg(long, default_value_t = 360)]
        height: u32,
        #[arg(long, default_value_t = 12.0)]
        fps: f32,
        #[arg(long, default_value_t = 2)]
        warmup: u32,
        /// Stitch a single multi-frame Contact Sheet PNG with N columns
        #[arg(long)]
        sheet_cols: Option<u32>,
        /// Optional path to export a synchronized offline-mixed WAV audio sidecar
        #[arg(long)]
        audio_wav: Option<PathBuf>,
        /// Skip individual frame_XXXXXX.png files (only write contact sheet / manifest / wav)
        #[arg(long)]
        no_frames: bool,
    },
}

pub fn run_cam_live(rpc: &RpcClient, action: &CamAction) -> Result<serde_json::Value, CliErr> {
    match action {
        CamAction::List => rpc.call("engine.cam_list", json!({})).map_err(CliErr::from_rpc),
        CamAction::Cut { entity } => rpc
            .call("engine.cam_set_active", json!({ "entity": entity }))
            .map_err(CliErr::from_rpc),
        CamAction::Blend {
            entity,
            duration,
            easing,
        } => rpc
            .call(
                "engine.cam_blend",
                json!({ "entity": entity, "duration": duration, "easing": easing }),
            )
            .map_err(CliErr::from_rpc),
    }
}

pub fn run_cam_offline(
    action: &CamAction,
    scene: Option<&Path>,
    preset: Option<&str>,
) -> Result<serde_json::Value, CliErr> {
    let state = load_offline_state(scene, preset)?;
    match action {
        CamAction::List => {
            let mut cams = Vec::new();
            for &id in state.world.entity_ids() {
                let Some(e) = state.world.hecs_entity(id) else {
                    continue;
                };
                let name = state
                    .world
                    .ecs
                    .get::<&Name>(e)
                    .ok()
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|| format!("Entity_{}", id.0));
                if let Ok(vc) = state.world.ecs.get::<&VirtualCameraComp>(e) {
                    cams.push(json!({
                        "entity_id": id.0,
                        "name": name,
                        "priority": vc.priority,
                        "enabled": vc.enabled,
                        "fov_y_deg": vc.lens.fov_y_deg,
                        "roll_deg": vc.lens.roll_deg,
                    }));
                } else if let Ok(cc) = state.world.ecs.get::<&CameraComp>(e) {
                    cams.push(json!({
                        "entity_id": id.0,
                        "name": name,
                        "priority": 0,
                        "enabled": true,
                        "fov_y_deg": cc.fov_y_deg,
                        "roll_deg": 0.0,
                    }));
                }
            }
            Ok(json!({ "cameras": cams }))
        }
        CamAction::Cut { .. } | CamAction::Blend { .. } => Err(CliErr::validation(
            "`splax cam cut/blend` requires a live Studio/Player IPC session (--live)",
        )),
    }
}

pub fn run_seq_live(rpc: &RpcClient, action: &SeqAction) -> Result<serde_json::Value, CliErr> {
    match action {
        SeqAction::Inspect { entity } => rpc
            .call("engine.seq_inspect", json!({ "entity": entity }))
            .map_err(CliErr::from_rpc),
        SeqAction::Validate { file, entity } => {
            if let Some(p) = file {
                let src = std::fs::read_to_string(p).map_err(|e| CliErr::internal(format!("{e}")))?;
                let asset = SequenceAsset::from_ron(&src).map_err(CliErr::validation)?;
                let rep = asset.validate(&p.to_string_lossy(), &|_| None);
                return Ok(serde_json::to_value(rep).unwrap_or_default());
            }
            rpc.call("engine.seq_validate", json!({ "entity": entity }))
                .map_err(CliErr::from_rpc)
        }
        SeqAction::Scrub { time, entity } => rpc
            .call("engine.seq_scrub", json!({ "time": time, "entity": entity }))
            .map_err(CliErr::from_rpc),
        SeqAction::Play { entity } => rpc
            .call("engine.seq_play", json!({ "entity": entity }))
            .map_err(CliErr::from_rpc),
        SeqAction::Pause { entity } => rpc
            .call("engine.seq_pause", json!({ "entity": entity }))
            .map_err(CliErr::from_rpc),
        SeqAction::Stop { entity } => rpc
            .call("engine.seq_stop", json!({ "entity": entity }))
            .map_err(CliErr::from_rpc),
        SeqAction::InitPreset { preset, out } => write_seq_preset(preset, out),
        SeqAction::Render { .. } => Err(CliErr::validation(
            "`splax seq render` runs offline in headless GPU mode (omit --live)",
        )),
    }
}

pub fn run_seq_offline(
    action: &SeqAction,
    scene: Option<&Path>,
    preset: Option<&str>,
) -> Result<serde_json::Value, CliErr> {
    match action {
        SeqAction::InitPreset { preset, out } => write_seq_preset(preset, out),
        SeqAction::Validate { file, entity } => {
            if let Some(p) = file {
                let src = std::fs::read_to_string(p).map_err(|e| CliErr::internal(format!("{e}")))?;
                let asset = SequenceAsset::from_ron(&src).map_err(CliErr::validation)?;
                let base_dir = p.parent().unwrap_or_else(|| Path::new("."));
                let rep = asset.validate(&p.to_string_lossy(), &|uri| {
                    let cand = base_dir.join(uri.trim_start_matches("res://"));
                    std::fs::read_to_string(cand)
                        .ok()
                        .and_then(|s| SequenceAsset::from_ron(&s).ok())
                });
                return Ok(serde_json::to_value(rep).unwrap_or_default());
            }
            let state = load_offline_state(scene, preset)?;
            for &id in state.world.entity_ids() {
                if let Some(tid) = entity {
                    if id.0 != *tid {
                        continue;
                    }
                }
                if let Some(e) = state.world.hecs_entity(id) {
                    if let Ok(sc) = state.world.ecs.get::<&SequencerComp>(e) {
                        if let Some(ref asset) = sc.inline_asset {
                            let rep = asset.validate(&sc.sequence_uri, &|_| None);
                            return Ok(serde_json::to_value(rep).unwrap_or_default());
                        }
                    }
                }
            }
            Err(CliErr::validation("No SequencerComp or --file found to validate"))
        }
        SeqAction::Inspect { entity } => {
            let state = load_offline_state(scene, preset)?;
            let mut found = Vec::new();
            for &id in state.world.entity_ids() {
                if let Some(tid) = entity {
                    if id.0 != *tid {
                        continue;
                    }
                }
                if let Some(e) = state.world.hecs_entity(id) {
                    if let Ok(sc) = state.world.ecs.get::<&SequencerComp>(e) {
                        found.push(json!({
                            "entity": id.0,
                            "sequence_uri": sc.sequence_uri,
                            "auto_play": sc.auto_play,
                            "play_rate": sc.play_rate,
                            "inline_name": sc.inline_asset.as_ref().map(|a| a.name.clone()),
                            "duration": sc.inline_asset.as_ref().map(|a| a.duration),
                            "track_count": sc.inline_asset.as_ref().map(|a| a.tracks.len()),
                        }));
                    }
                }
            }
            Ok(json!({ "sequencers": found }))
        }
        SeqAction::Render {
            seq,
            entity,
            out,
            width,
            height,
            fps,
            warmup,
            sheet_cols,
            audio_wav,
            no_frames,
        } => {
            let state = load_offline_state(scene, preset)?;
            let explicit_asset = if let Some(p) = seq {
                let src = std::fs::read_to_string(p).map_err(|e| CliErr::internal(format!("{e}")))?;
                Some(SequenceAsset::from_ron(&src).map_err(CliErr::validation)?)
            } else {
                None
            };
            let gpu = GpuContext::new_headless()
                .map_err(|e| CliErr::internal(format!("Headless GPU init failed: {e}")))?;
            let proj = engine_vfs::ProjectContext::discover(scene).unwrap_or_else(|_| {
                engine_vfs::ProjectContext::open_dir(Path::new(".")).expect("cwd project")
            });
            let mut host = EngineHost::new_with_project_and_audio_mode(
                &gpu.device,
                &gpu.queue,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                *width,
                *height,
                proj,
                None,
                Some(engine_audio::AudioDriverMode::Null),
            );
            host.state = state;
            host.state.dirty.full_asset_rebuild = true;
            host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

            let has_any_seq = host.state.world.entity_ids().iter().any(|&id| {
                host.state
                    .world
                    .hecs_entity(id)
                    .map(|e| host.state.world.ecs.get::<&SequencerComp>(e).is_ok())
                    .unwrap_or(false)
            });
            let final_asset = explicit_asset.or_else(|| {
                if has_any_seq {
                    None
                } else {
                    Some(SequenceAsset::preset_boss_intro())
                }
            });

            let opts = SequenceRenderOptions {
                sequencer_entity: entity.map(EntityId),
                sequence_asset: final_asset,
                out_dir: out.clone(),
                width: *width,
                height: *height,
                fps: *fps,
                warmup_frames: *warmup,
                sheet_cols: *sheet_cols,
                audio_wav: audio_wav.clone(),
                write_frames: !no_frames,
            };
            let manifest = host
                .render_sequence_offline(&gpu.device, &gpu.queue, &opts)
                .map_err(CliErr::internal)?;
            Ok(serde_json::to_value(manifest).unwrap_or_default())
        }
        SeqAction::Scrub { .. }
        | SeqAction::Play { .. }
        | SeqAction::Pause { .. }
        | SeqAction::Stop { .. } => Err(CliErr::validation(
            "Playback transport (`scrub/play/pause/stop`) requires a live Studio/Player session (--live)",
        )),
    }
}

fn write_seq_preset(preset: &str, out: &Path) -> Result<serde_json::Value, CliErr> {
    let asset = match preset.trim().to_ascii_lowercase().as_str() {
        "boss_intro" | "default" => SequenceAsset::preset_boss_intro(),
        other => {
            return Err(CliErr::validation(format!(
                "Unknown sequence preset '{other}'. Supported: boss_intro"
            )));
        }
    };
    let ron_str = asset.to_ron_pretty().map_err(CliErr::internal)?;
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| CliErr::internal(format!("{e}")))?;
        }
    }
    std::fs::write(out, ron_str).map_err(|e| CliErr::internal(format!("{e}")))?;
    Ok(json!({
        "ok": true,
        "preset": asset.name,
        "duration": asset.duration,
        "track_count": asset.tracks.len(),
        "path": out.display().to_string(),
    }))
}
