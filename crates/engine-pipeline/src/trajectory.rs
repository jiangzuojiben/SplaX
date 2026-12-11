//! Event-Sourced Trajectory Persistence (`.splax/runs/<run_id>/trajectory.jsonl`)
//! & Durable Cross-Process Checkpoints (`.splax/runs/<run_id>/checkpoints/<name>.ron`).

use crate::monitor::AgentCallEvent;
use crate::session::PipelineSession;
use engine_scene::scene_doc::SceneDoc;
use std::io::Write;
use std::path::{Path, PathBuf};

fn sanitize_slug(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "checkpoint".to_string()
    } else {
        s
    }
}

pub fn trajectory_path(workspace_root: &Path, run_id: &str) -> PathBuf {
    PipelineSession::runs_dir(workspace_root)
        .join(run_id)
        .join("trajectory.jsonl")
}

pub fn checkpoints_dir(workspace_root: &Path, run_id: &str) -> PathBuf {
    PipelineSession::runs_dir(workspace_root)
        .join(run_id)
        .join("checkpoints")
}

pub fn checkpoint_scene_path(workspace_root: &Path, run_id: &str, name: &str) -> PathBuf {
    checkpoints_dir(workspace_root, run_id).join(format!("{}.ron", sanitize_slug(name)))
}

/// Append a single `AgentCallEvent` to `.splax/runs/<run_id>/trajectory.jsonl` (append-only SSOT).
pub fn append_trajectory_event(
    workspace_root: &Path,
    run_id: &str,
    event: &AgentCallEvent,
) -> Result<PathBuf, String> {
    let path = trajectory_path(workspace_root, run_id);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating trajectory dir '{}': {e}", parent.display()))?;
    }
    let line = serde_json::to_string(event)
        .map_err(|e| format!("Failed serializing trajectory event: {e}"))?;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("Failed opening '{}': {e}", path.display()))?;
    writeln!(f, "{line}").map_err(|e| format!("Failed appending trajectory event: {e}"))?;
    Ok(path)
}

/// Load up to the latest `limit` trajectory events from `.splax/runs/<run_id>/trajectory.jsonl`.
pub fn load_trajectory_events(
    workspace_root: &Path,
    run_id: &str,
    limit: usize,
) -> Result<Vec<AgentCallEvent>, String> {
    let path = trajectory_path(workspace_root, run_id);
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
    let mut events: Vec<AgentCallEvent> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<AgentCallEvent>(l).ok())
        .collect();
    if limit > 0 && events.len() > limit {
        let drop_n = events.len() - limit;
        events.drain(0..drop_n);
    }
    Ok(events)
}

/// Persist a named SceneDoc checkpoint on disk so offline CLI/MCP & Studio restarts can roll back cleanly.
pub fn save_checkpoint_scene(
    workspace_root: &Path,
    run_id: &str,
    name: &str,
    doc: &SceneDoc,
) -> Result<PathBuf, String> {
    let path = checkpoint_scene_path(workspace_root, run_id, name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating checkpoint dir '{}': {e}", parent.display()))?;
    }
    doc.save_ron(&path)?;
    Ok(path)
}

/// Load a persisted named SceneDoc checkpoint from disk.
pub fn load_checkpoint_scene(
    workspace_root: &Path,
    run_id: &str,
    name: &str,
) -> Result<SceneDoc, String> {
    let path = checkpoint_scene_path(workspace_root, run_id, name);
    if !path.exists() {
        return Err(format!(
            "Durable checkpoint '{}' not found at '{}'",
            name,
            path.display()
        ));
    }
    SceneDoc::load_from_path(&path)
}

/// List persisted checkpoint names under `.splax/runs/<run_id>/checkpoints/`.
pub fn list_checkpoint_names(workspace_root: &Path, run_id: &str) -> Vec<String> {
    let dir = checkpoints_dir(workspace_root, run_id);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("ron") {
                p.file_stem().and_then(|s| s.to_str()).map(str::to_string)
            } else {
                None
            }
        })
        .collect();
    names.sort();
    names
}
