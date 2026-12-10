use engine_core::time::Instant;
use engine_splat::scene_script::SceneScript;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

/// Lightweight polling hot-reload watcher for JSON/RON scene scripts AND external 3D/Splat asset files.
pub struct SceneHotReloader {
    pub path: Option<PathBuf>,
    pub enabled: bool,
    last_modified: Option<SystemTime>,
    last_poll: Instant,
    poll_interval: Duration,
    /// Optional watched external asset files (`uri -> (resolved_path, last_mtime)`) for live re-import.
    watched_assets: HashMap<String, (PathBuf, Option<SystemTime>)>,
    last_asset_poll: Instant,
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
            watched_assets: HashMap::new(),
            last_asset_poll: Instant::now(),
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
        self.watched_assets.clear();
        self.last_status = "Idle".to_string();
    }

    /// Register an external 3D/Splat asset URI & resolved disk path for automatic mtime change detection.
    pub fn watch_asset(&mut self, uri: impl Into<String>, path: PathBuf) {
        let uri_str = uri.into();
        if self.watched_assets.contains_key(&uri_str) {
            return;
        }
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        self.watched_assets.insert(uri_str, (path, mtime));
    }

    /// Replace the full set of watched external assets (preserving existing known mtimes for unchanged URIs).
    pub fn sync_watched_assets(&mut self, assets: &[(String, PathBuf)]) {
        let mut next = HashMap::with_capacity(assets.len());
        for (uri, path) in assets {
            if let Some(prev) = self.watched_assets.get(uri) {
                if prev.0 == *path {
                    next.insert(uri.clone(), prev.clone());
                    continue;
                }
            }
            let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
            next.insert(uri.clone(), (path.clone(), mtime));
        }
        self.watched_assets = next;
    }

    /// Poll watched external asset files and return any `(uri, path)` entries whose mtime changed on disk.
    pub fn poll_changed_assets(&mut self) -> Vec<(String, PathBuf)> {
        if !self.enabled || self.watched_assets.is_empty() {
            return Vec::new();
        }
        if self.last_asset_poll.elapsed() < self.poll_interval {
            return Vec::new();
        }
        self.last_asset_poll = Instant::now();
        let mut changed = Vec::new();
        for (uri, (path, last_mtime)) in &mut self.watched_assets {
            let Ok(mtime) = std::fs::metadata(path.as_path()).and_then(|m| m.modified()) else {
                continue;
            };
            if *last_mtime != Some(mtime) {
                *last_mtime = Some(mtime);
                changed.push((uri.clone(), path.clone()));
            }
        }
        if !changed.is_empty() {
            self.last_status = format!("Asset changed ({} file(s))", changed.len());
        }
        changed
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

#[cfg(test)]
mod tests {
    use super::*;

    fn write_script_with_mtime(path: &std::path::Path, content: &str, mtime: SystemTime) {
        std::fs::write(path, content).expect("write test scene script");
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open test scene script for mtime update");
        file.set_modified(mtime).expect("set_modified");
    }

    #[test]
    fn scene_hot_reloader_idle_when_unchanged_and_detects_modifications() {
        let path = std::env::temp_dir().join(format!(
            "splax_hot_reload_test_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);

        let base_time = SystemTime::now();
        let v1 = r#"{ "name": "InitialScene", "solids": [], "emitters": [] }"#;
        write_script_with_mtime(&path, v1, base_time);

        let mut reloader = SceneHotReloader::new();
        assert_eq!(reloader.last_status, "Idle");
        assert!(reloader.enabled);
        // Zero poll interval for deterministic fast unit testing
        reloader.poll_interval = Duration::from_millis(0);

        reloader.watch(path.clone());
        assert!(reloader.last_status.starts_with("Watching "));
        assert!(
            reloader.poll_changed_path().is_none(),
            "Unchanged file must remain idle"
        );
        assert!(
            reloader.poll().is_none(),
            "Unchanged file must not emit reload result"
        );

        // Modify content + advance modification timestamp
        let v2 = r#"{ "name": "UpdatedScene", "solids": [], "emitters": [] }"#;
        write_script_with_mtime(&path, v2, base_time + Duration::from_secs(2));

        let reloaded = reloader
            .poll()
            .expect("Modified scene file must trigger reload")
            .expect("Valid JSON scene script must parse");
        assert_eq!(reloaded.name, "UpdatedScene");
        assert!(reloader.last_status.contains("UpdatedScene"));

        // Subsequent poll without new changes must stay idle
        assert!(
            reloader.poll_changed_path().is_none(),
            "Reloader must stay idle after consuming update"
        );

        // Malformed content triggers Err and updates last_status
        write_script_with_mtime(&path, "{ invalid json", base_time + Duration::from_secs(4));
        let err = reloader
            .poll()
            .expect("Modified malformed file must trigger poll")
            .expect_err("Malformed JSON must return Err");
        assert!(!err.is_empty());
        assert_eq!(reloader.last_status, err);

        // Disabled reloader ignores further modifications
        reloader.enabled = false;
        write_script_with_mtime(&path, v1, base_time + Duration::from_secs(6));
        assert!(reloader.poll_changed_path().is_none());

        // Clear resets state to Idle
        reloader.clear();
        assert!(reloader.path.is_none());
        assert_eq!(reloader.last_status, "Idle");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn scene_hot_reloader_respects_poll_interval_throttle() {
        let path = std::env::temp_dir().join(format!(
            "splax_hot_reload_throttle_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);

        let base_time = SystemTime::now();
        let v1 = r#"{ "name": "ThrottleScene", "solids": [], "emitters": [] }"#;
        write_script_with_mtime(&path, v1, base_time);

        let mut reloader = SceneHotReloader::new();
        reloader.poll_interval = Duration::from_secs(60);
        reloader.watch(path.clone());

        write_script_with_mtime(&path, v1, base_time + Duration::from_secs(2));
        assert!(
            reloader.poll_changed_path().is_none(),
            "Poll before poll_interval elapses must be throttled"
        );

        let _ = std::fs::remove_file(&path);
    }
}
