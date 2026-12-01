use engine_splat::scene_script::SceneScript;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime};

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
        self.last_status = format!(
            "Watching {}",
            path.file_name().unwrap_or_default().to_string_lossy()
        );
        self.path = Some(path);
        self.last_modified = mtime;
        self.last_poll = Instant::now();
    }

    pub fn clear(&mut self) {
        self.path = None;
        self.last_modified = None;
        self.last_status = "Idle".to_string();
    }

    /// Return the watched path whenever its modification timestamp changes (works for both
    /// modern orthogonal `SceneDoc` and legacy Ink Studio `SceneScript` files).
    pub fn poll_changed_path(&mut self) -> Option<PathBuf> {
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
        Some(path.clone())
    }

    pub fn poll(&mut self) -> Option<Result<SceneScript, String>> {
        let path = self.poll_changed_path()?;
        match SceneScript::load_from_path(&path) {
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
