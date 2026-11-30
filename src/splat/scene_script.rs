use crate::splat::sdf::{CsgOp, SdfShape};
use crate::splat::types::{AnimMode, FootprintShape};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
fn default_density() -> f32 {
    0.95
}
fn default_anisotropy() -> f32 {
    0.25
}
fn default_splat_scale() -> f32 {
    0.82
}
fn default_jitter() -> f32 {
    0.35
}
fn default_res() -> f32 {
    0.11
}
fn default_bg() -> [f32; 3] {
    [0.08, 0.10, 0.16]
}

/// Declarative scene script loadable from JSON or RON, inspired by Ink Studio's scene definitions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneScript {
    pub name: String,
    #[serde(default = "default_res")]
    pub default_res: f32,
    #[serde(default)]
    pub default_palette: Option<String>,
    #[serde(default = "default_bg")]
    pub background: [f32; 3],
    #[serde(default)]
    pub solids: Vec<SolidNode>,
    #[serde(default)]
    pub emitters: Vec<ParticleVolume>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolidNode {
    #[serde(default)]
    pub name: String,
    pub shape: SdfShape,
    #[serde(default)]
    pub op: CsgOp,
    #[serde(default)]
    pub pos: [f32; 3],
    #[serde(default)]
    pub rot_deg: [f32; 3],
    #[serde(default = "default_scale")]
    pub scale: [f32; 3],
    pub color: [u8; 3],
    /// 0 = direct RGB / OKLab quantization; 1.. = explicit palette ramp index
    #[serde(default)]
    pub ramp_id: u8,
    /// Semantic object/material ID used for crisp 1px pixel-art outlines
    #[serde(default = "default_kind")]
    pub kind_id: u16,
    #[serde(default)]
    pub footprint: FootprintShape,
    #[serde(default = "default_density")]
    pub density: f32,
    /// Normal-axis flatness ratio (smaller = sharper surfel disc)
    #[serde(default = "default_anisotropy")]
    pub anisotropy: f32,
    /// Tangent splat radius multiplier relative to bake resolution
    #[serde(default = "default_splat_scale")]
    pub splat_scale: f32,
    #[serde(default = "default_jitter")]
    pub jitter: f32,
    /// Subtle organic brightness variation (0.0..0.3)
    #[serde(default)]
    pub color_noise: f32,
    #[serde(default)]
    pub anim_mode: AnimMode,
    #[serde(default)]
    pub anim_speed: f32,
    #[serde(default)]
    pub anim_range: f32,
}

fn default_kind() -> u16 {
    1
}

/// Procedural particle emitter volume (waterfalls, floating embers, clouds, stars).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParticleVolume {
    #[serde(default)]
    pub name: String,
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
    pub count: usize,
    pub radius: f32,
    pub color: [u8; 3],
    #[serde(default)]
    pub color_alt: Option<[u8; 3]>,
    #[serde(default)]
    pub ramp_id: u8,
    #[serde(default = "default_kind")]
    pub kind_id: u16,
    #[serde(default)]
    pub footprint: FootprintShape,
    #[serde(default = "default_density")]
    pub density: f32,
    #[serde(default)]
    pub anim_mode: AnimMode,
    #[serde(default)]
    pub anim_speed: f32,
    #[serde(default)]
    pub anim_range: f32,
    #[serde(default)]
    pub seed: u32,
}

impl SceneScript {
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "ron" => ron::from_str::<SceneScript>(&text)
                .map_err(|e| format!("RON parse error in {}: {e}", path.display())),
            "json" => serde_json::from_str::<SceneScript>(&text)
                .map_err(|e| format!("JSON parse error in {}: {e}", path.display())),
            _ => {
                // Try JSON first, then RON
                serde_json::from_str::<SceneScript>(&text)
                    .or_else(|_| ron::from_str::<SceneScript>(&text))
                    .map_err(|e| format!("Failed to parse {} as JSON or RON: {e}", path.display()))
            }
        }
    }

    pub fn save_ron(&self, path: &Path) -> Result<(), String> {
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(4)
            .struct_names(false);
        let text = ron::ser::to_string_pretty(self, pretty)
            .map_err(|e| format!("RON serialize error: {e}"))?;
        std::fs::write(path, text).map_err(|e| format!("Write error: {e}"))
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("JSON serialize error: {e}"))?;
        std::fs::write(path, text).map_err(|e| format!("Write error: {e}"))
    }
}

/// Lightweight polling hot-reload watcher for JSON/RON scene scripts.
pub struct SceneHotReloader {
    pub path: Option<PathBuf>,
    pub enabled: bool,
    last_modified: Option<SystemTime>,
    last_poll: Instant,
    poll_interval: Duration,
    pub last_status: String,
}

impl SceneHotReloader {
    pub fn new() -> Self {
        Self {
            path: None,
            enabled: true,
            last_modified: None,
            last_poll: Instant::now(),
            poll_interval: Duration::from_millis(250),
            last_status: "Idle".to_string(),
        }
    }

    pub fn watch(&mut self, path: PathBuf) {
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        self.last_status = format!("Watching {}", path.file_name().unwrap_or_default().to_string_lossy());
        self.path = Some(path);
        self.last_modified = mtime;
        self.last_poll = Instant::now();
    }

    pub fn clear(&mut self) {
        self.path = None;
        self.last_modified = None;
        self.last_status = "Idle".to_string();
    }

    /// Returns `Some(Result<SceneScript, String>)` whenever the watched file changes on disk.
    pub fn poll(&mut self) -> Option<Result<SceneScript, String>> {
        if !self.enabled {
            return None;
        }
        let path = self.path.as_ref()?;
        if self.last_poll.elapsed() < self.poll_interval {
            return None;
        }
        self.last_poll = Instant::now();

        let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok()?;
        if self.last_modified == Some(mtime) {
            return None;
        }
        self.last_modified = Some(mtime);

        match SceneScript::load_from_path(path) {
            Ok(script) => {
                self.last_status = format!("Hot-reloaded '{}'", script.name);
                Some(Ok(script))
            }
            Err(err) => {
                self.last_status = err.clone();
                Some(Err(err))
            }
        }
    }
}

impl Default for SceneHotReloader {
    fn default() -> Self {
        Self::new()
    }
}
