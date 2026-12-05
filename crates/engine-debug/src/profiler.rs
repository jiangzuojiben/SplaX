//! 240-frame rolling CPU/Schedule stage profiler with P50/P95/P99 statistics & Chrome Trace (`perfetto`) JSON export.

use engine_core::time::Instant;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

pub const DEFAULT_PROFILE_HISTORY: usize = 240;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ProfileScopeEntry {
    pub name: String,
    pub category: String,
    pub start_us: u64,
    pub duration_us: u64,
    pub depth: u16,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct FrameSample {
    pub frame: u64,
    pub start_us: u64,
    pub total_ms: f32,
    pub scopes: Vec<ProfileScopeEntry>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct StageSummary {
    pub name: String,
    pub avg_ms: f32,
    pub p95_ms: f32,
    pub max_ms: f32,
    pub last_ms: f32,
    pub calls: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ProfilerStats {
    pub enabled: bool,
    pub sample_count: usize,
    pub latest_frame: u64,
    pub fps_avg: f32,
    pub frame_ms_avg: f32,
    pub frame_ms_p50: f32,
    pub frame_ms_p95: f32,
    pub frame_ms_p99: f32,
    pub frame_ms_max: f32,
    pub stages: Vec<StageSummary>,
}

/// Rolling multi-stage frame profiler supporting nested scopes and Perfetto / Chrome Tracing export.
#[derive(Clone, Debug)]
pub struct FrameProfiler {
    pub enabled: bool,
    epoch: Instant,
    max_frames: usize,
    history: VecDeque<FrameSample>,
    current_frame: u64,
    current_frame_start_us: u64,
    current_scopes: Vec<ProfileScopeEntry>,
    open_stack: Vec<(String, String, u64)>,
}

impl Default for FrameProfiler {
    fn default() -> Self {
        Self::new(DEFAULT_PROFILE_HISTORY)
    }
}

impl FrameProfiler {
    pub fn new(max_frames: usize) -> Self {
        Self {
            enabled: true,
            epoch: Instant::now(),
            max_frames: max_frames.clamp(16, 2000),
            history: VecDeque::with_capacity(max_frames.min(DEFAULT_PROFILE_HISTORY)),
            current_frame: 0,
            current_frame_start_us: 0,
            current_scopes: Vec::new(),
            open_stack: Vec::new(),
        }
    }

    pub fn now_us(&self) -> u64 {
        self.epoch.elapsed().as_micros() as u64
    }

    pub fn begin_frame(&mut self, frame_idx: u64) {
        if !self.enabled {
            return;
        }
        self.current_frame = frame_idx;
        self.current_frame_start_us = self.now_us();
        self.current_scopes.clear();
        self.open_stack.clear();
    }

    pub fn begin_scope(&mut self, name: impl Into<String>, category: impl Into<String>) {
        if !self.enabled {
            return;
        }
        let start = self.now_us();
        self.open_stack.push((name.into(), category.into(), start));
    }

    pub fn end_scope(&mut self, expected_name: Option<&str>) {
        if !self.enabled {
            return;
        }
        let Some((name, category, start_us)) = self.open_stack.pop() else {
            return;
        };
        if let Some(exp) = expected_name {
            if name != exp {
                // Still record cleanly even if script mismatched nesting
                log::debug!("FrameProfiler mismatched scope end: expected '{exp}', popped '{name}'");
            }
        }
        let end_us = self.now_us();
        let depth = self.open_stack.len() as u16;
        self.current_scopes.push(ProfileScopeEntry {
            name,
            category,
            start_us,
            duration_us: end_us.saturating_sub(start_us),
            depth,
        });
    }

    /// Record a completed scope measured externally (e.g. `Instant::now()`).
    pub fn record_scope_us(&mut self, name: impl Into<String>, category: impl Into<String>, duration_us: u64) {
        if !self.enabled {
            return;
        }
        let end_us = self.now_us();
        let start_us = end_us.saturating_sub(duration_us);
        let depth = self.open_stack.len() as u16;
        self.current_scopes.push(ProfileScopeEntry {
            name: name.into(),
            category: category.into(),
            start_us,
            duration_us,
            depth,
        });
    }

    pub fn end_frame(&mut self) {
        if !self.enabled {
            return;
        }
        while !self.open_stack.is_empty() {
            self.end_scope(None);
        }
        let end_us = self.now_us();
        let total_us = end_us.saturating_sub(self.current_frame_start_us);
        let sample = FrameSample {
            frame: self.current_frame,
            start_us: self.current_frame_start_us,
            total_ms: total_us as f32 / 1000.0,
            scopes: std::mem::take(&mut self.current_scopes),
        };
        if self.history.len() >= self.max_frames {
            self.history.pop_front();
        }
        self.history.push_back(sample);
    }

    pub fn clear(&mut self) {
        self.history.clear();
        self.current_scopes.clear();
        self.open_stack.clear();
    }

    pub fn history(&self) -> &VecDeque<FrameSample> {
        &self.history
    }

    pub fn stats(&self) -> ProfilerStats {
        if self.history.is_empty() {
            return ProfilerStats {
                enabled: self.enabled,
                ..Default::default()
            };
        }
        let mut frame_ms: Vec<f32> = self.history.iter().map(|f| f.total_ms).collect();
        let sum: f32 = frame_ms.iter().sum();
        let avg = sum / frame_ms.len() as f32;
        frame_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile(&frame_ms, 0.50);
        let p95 = percentile(&frame_ms, 0.95);
        let p99 = percentile(&frame_ms, 0.99);
        let max_v = frame_ms.last().copied().unwrap_or(0.0);

        let mut per_stage: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for f in &self.history {
            let mut frame_acc: BTreeMap<&str, f32> = BTreeMap::new();
            for s in &f.scopes {
                *frame_acc.entry(s.name.as_str()).or_insert(0.0) += s.duration_us as f32 / 1000.0;
            }
            for (name, ms) in frame_acc {
                per_stage.entry(name.to_string()).or_default().push(ms);
            }
        }

        let mut stages: Vec<StageSummary> = per_stage
            .into_iter()
            .map(|(name, mut vals)| {
                let last_ms = vals.last().copied().unwrap_or(0.0);
                let calls = vals.len();
                let s_avg = vals.iter().sum::<f32>() / calls.max(1) as f32;
                vals.sort_by(|a, b| a.total_cmp(b));
                StageSummary {
                    name,
                    avg_ms: s_avg,
                    p95_ms: percentile(&vals, 0.95),
                    max_ms: vals.last().copied().unwrap_or(0.0),
                    last_ms,
                    calls,
                }
            })
            .collect();
        stages.sort_by(|a, b| b.avg_ms.total_cmp(&a.avg_ms));

        ProfilerStats {
            enabled: self.enabled,
            sample_count: self.history.len(),
            latest_frame: self.history.back().map(|f| f.frame).unwrap_or(0),
            fps_avg: if avg > 1e-4 { 1000.0 / avg } else { 0.0 },
            frame_ms_avg: avg,
            frame_ms_p50: p50,
            frame_ms_p95: p95,
            frame_ms_p99: p99,
            frame_ms_max: max_v,
            stages,
        }
    }

    /// Export recorded frames in Chrome Trace Event Format (`chrome://tracing` & `ui.perfetto.dev`).
    pub fn to_chrome_trace_json(&self) -> serde_json::Value {
        let mut events: Vec<serde_json::Value> = Vec::new();
        for f in &self.history {
            events.push(serde_json::json!({
                "name": format!("Frame #{}", f.frame),
                "cat": "frame",
                "ph": "X",
                "ts": f.start_us,
                "dur": (f.total_ms * 1000.0) as u64,
                "pid": 1,
                "tid": 1,
            }));
            for s in &f.scopes {
                events.push(serde_json::json!({
                    "name": s.name,
                    "cat": s.category,
                    "ph": "X",
                    "ts": s.start_us,
                    "dur": s.duration_us,
                    "pid": 1,
                    "tid": 1 + s.depth as u64,
                }));
            }
        }
        serde_json::json!({
            "displayTimeUnit": "ms",
            "traceEvents": events,
        })
    }

    pub fn export_chrome_trace(&self, path: &Path) -> Result<usize, String> {
        let doc = self.to_chrome_trace_json();
        let count = doc["traceEvents"].as_array().map(Vec::len).unwrap_or(0);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating dir '{}': {e}", parent.display()))?;
            }
        }
        let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
        std::fs::write(path, text)
            .map_err(|e| format!("Failed writing trace '{}': {e}", path.display()))?;
        Ok(count)
    }
}

fn percentile(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
