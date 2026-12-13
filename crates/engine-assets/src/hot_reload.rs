use engine_core::time::Instant;
use engine_splat::scene_script::SceneScript;
use std::collections::HashMap;
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, SystemTime};

#[cfg(not(target_arch = "wasm32"))]
struct WatcherShared {
    stop: bool,
    enabled: bool,
    poll_interval: Duration,
    scene_gen: u64,
    assets_gen: u64,
    scene: Option<(PathBuf, Option<SystemTime>)>,
    assets: HashMap<String, (PathBuf, Option<SystemTime>)>,
}

#[cfg(not(target_arch = "wasm32"))]
enum HotReloadEvent {
    SceneChanged {
        generation: u64,
        path: PathBuf,
        mtime: SystemTime,
    },
    AssetsChanged {
        generation: u64,
        changed: Vec<(String, PathBuf, SystemTime)>,
    },
}

/// Lightweight background-threaded hot-reload watcher for JSON/RON scene scripts AND external
/// 3D/Splat asset files. On native targets (`poll_interval > 0`), all `std::fs::metadata` syscalls
/// run off the main thread and `poll_changed_path()` / `poll_changed_assets()` perform non-blocking
/// channel drains with zero main-thread filesystem I/O.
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
    #[cfg(not(target_arch = "wasm32"))]
    scene_gen: u64,
    #[cfg(not(target_arch = "wasm32"))]
    assets_gen: u64,
    #[cfg(not(target_arch = "wasm32"))]
    synced_enabled: bool,
    #[cfg(not(target_arch = "wasm32"))]
    synced_poll_interval: Duration,
    #[cfg(not(target_arch = "wasm32"))]
    pending_scene_change: Option<PathBuf>,
    #[cfg(not(target_arch = "wasm32"))]
    pending_asset_changes: Vec<(String, PathBuf)>,
    #[cfg(not(target_arch = "wasm32"))]
    shared: Option<Arc<(Mutex<WatcherShared>, Condvar)>>,
    #[cfg(not(target_arch = "wasm32"))]
    rx: Option<mpsc::Receiver<HotReloadEvent>>,
    #[cfg(not(target_arch = "wasm32"))]
    worker: Option<std::thread::JoinHandle<()>>,
}

impl SceneHotReloader {
    pub fn new() -> Self {
        let poll_interval = Duration::from_millis(250);
        Self {
            path: None,
            enabled: true,
            last_modified: None,
            last_poll: Instant::now(),
            poll_interval,
            watched_assets: HashMap::new(),
            last_asset_poll: Instant::now(),
            last_status: "Idle".to_string(),
            #[cfg(not(target_arch = "wasm32"))]
            scene_gen: 0,
            #[cfg(not(target_arch = "wasm32"))]
            assets_gen: 0,
            #[cfg(not(target_arch = "wasm32"))]
            synced_enabled: true,
            #[cfg(not(target_arch = "wasm32"))]
            synced_poll_interval: poll_interval,
            #[cfg(not(target_arch = "wasm32"))]
            pending_scene_change: None,
            #[cfg(not(target_arch = "wasm32"))]
            pending_asset_changes: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            shared: None,
            #[cfg(not(target_arch = "wasm32"))]
            rx: None,
            #[cfg(not(target_arch = "wasm32"))]
            worker: None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_watcher_spawned(&mut self) {
        if self.shared.is_some() || self.poll_interval.is_zero() {
            return;
        }
        let shared = Arc::new((
            Mutex::new(WatcherShared {
                stop: false,
                enabled: self.enabled,
                poll_interval: self.poll_interval,
                scene_gen: self.scene_gen,
                assets_gen: self.assets_gen,
                scene: self.path.as_ref().map(|p| (p.clone(), self.last_modified)),
                assets: self.watched_assets.clone(),
            }),
            Condvar::new(),
        ));
        let (tx, rx) = mpsc::channel();
        let thread_shared = Arc::clone(&shared);
        if let Ok(handle) = std::thread::Builder::new()
            .name("splax-hot-reload".to_string())
            .spawn(move || run_watcher_thread(thread_shared, tx))
        {
            self.synced_enabled = self.enabled;
            self.synced_poll_interval = self.poll_interval;
            self.shared = Some(shared);
            self.rx = Some(rx);
            self.worker = Some(handle);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn sync_watcher_full(&mut self, spawn_if_needed: bool) {
        if spawn_if_needed && !self.poll_interval.is_zero() {
            self.ensure_watcher_spawned();
        }
        let Some(ref shared) = self.shared else {
            return;
        };
        let (lock, cvar) = &**shared;
        if let Ok(mut guard) = lock.lock() {
            guard.enabled = self.enabled;
            guard.poll_interval = self.poll_interval;
            guard.scene_gen = self.scene_gen;
            guard.assets_gen = self.assets_gen;
            guard.scene = self.path.as_ref().map(|p| (p.clone(), self.last_modified));
            guard.assets = self.watched_assets.clone();
            self.synced_enabled = self.enabled;
            self.synced_poll_interval = self.poll_interval;
            cvar.notify_one();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn sync_bg_controls_if_needed(&mut self) {
        if self.enabled == self.synced_enabled && self.poll_interval == self.synced_poll_interval {
            return;
        }
        if !self.enabled {
            self.pending_scene_change = None;
            self.pending_asset_changes.clear();
        }
        if let Some(ref shared) = self.shared {
            let (lock, cvar) = &**shared;
            if let Ok(mut guard) = lock.lock() {
                guard.enabled = self.enabled;
                guard.poll_interval = self.poll_interval;
                cvar.notify_one();
            }
        }
        self.synced_enabled = self.enabled;
        self.synced_poll_interval = self.poll_interval;
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn drain_bg_events(&mut self) {
        let Some(ref rx) = self.rx else {
            return;
        };
        while let Ok(ev) = rx.try_recv() {
            match ev {
                HotReloadEvent::SceneChanged {
                    generation,
                    path,
                    mtime,
                } => {
                    if generation == self.scene_gen && self.enabled {
                        self.last_modified = Some(mtime);
                        self.pending_scene_change = Some(path);
                    }
                }
                HotReloadEvent::AssetsChanged {
                    generation,
                    changed,
                } => {
                    if generation == self.assets_gen && self.enabled {
                        for (uri, path, mtime) in changed {
                            if let Some(entry) = self.watched_assets.get_mut(&uri) {
                                entry.1 = Some(mtime);
                            }
                            if !self.pending_asset_changes.iter().any(|(u, _)| u == &uri) {
                                self.pending_asset_changes.push((uri, path));
                            }
                        }
                    }
                }
            }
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
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.scene_gen = self.scene_gen.wrapping_add(1);
            self.pending_scene_change = None;
            self.sync_watcher_full(true);
        }
    }

    pub fn clear(&mut self) {
        self.path = None;
        self.last_modified = None;
        self.watched_assets.clear();
        self.last_status = "Idle".to_string();
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.scene_gen = self.scene_gen.wrapping_add(1);
            self.assets_gen = self.assets_gen.wrapping_add(1);
            self.pending_scene_change = None;
            self.pending_asset_changes.clear();
            self.sync_watcher_full(false);
        }
    }

    /// Register an external 3D/Splat asset URI & resolved disk path for automatic mtime change detection.
    pub fn watch_asset(&mut self, uri: impl Into<String>, path: PathBuf) {
        let uri_str = uri.into();
        if self.watched_assets.contains_key(&uri_str) {
            return;
        }
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        self.watched_assets.insert(uri_str.clone(), (path.clone(), mtime));
        #[cfg(not(target_arch = "wasm32"))]
        {
            if !self.poll_interval.is_zero() {
                if self.shared.is_none() {
                    self.ensure_watcher_spawned();
                } else if let Some(ref shared) = self.shared {
                    let (lock, cvar) = &**shared;
                    if let Ok(mut guard) = lock.lock() {
                        guard.assets.insert(uri_str, (path, mtime));
                        guard.enabled = self.enabled;
                        guard.poll_interval = self.poll_interval;
                        self.synced_enabled = self.enabled;
                        self.synced_poll_interval = self.poll_interval;
                        cvar.notify_one();
                    }
                }
            }
        }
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
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.assets_gen = self.assets_gen.wrapping_add(1);
            self.pending_asset_changes.clear();
            self.sync_watcher_full(!self.watched_assets.is_empty());
        }
    }

    /// Poll watched external asset files and return any `(uri, path)` entries whose mtime changed on disk.
    pub fn poll_changed_assets(&mut self) -> Vec<(String, PathBuf)> {
        if !self.enabled || self.watched_assets.is_empty() {
            #[cfg(not(target_arch = "wasm32"))]
            self.sync_bg_controls_if_needed();
            return Vec::new();
        }

        #[cfg(not(target_arch = "wasm32"))]
        if !self.poll_interval.is_zero() {
            self.ensure_watcher_spawned();
            self.sync_bg_controls_if_needed();
            self.drain_bg_events();
            let changed = std::mem::take(&mut self.pending_asset_changes);
            if !changed.is_empty() {
                self.last_status = format!("Asset changed ({} file(s))", changed.len());
            }
            return changed;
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
            #[cfg(not(target_arch = "wasm32"))]
            self.sync_bg_controls_if_needed();
            return None;
        }
        if self.path.is_none() {
            return None;
        }

        #[cfg(not(target_arch = "wasm32"))]
        if !self.poll_interval.is_zero() {
            self.ensure_watcher_spawned();
            self.sync_bg_controls_if_needed();
            self.drain_bg_events();
            let watched = self.path.as_ref()?;
            return self.pending_scene_change.take().filter(|p| p == watched);
        }

        if self.last_poll.elapsed() < self.poll_interval {
            return None;
        }
        self.last_poll = Instant::now();

        let path = self.path.as_ref()?;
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

#[cfg(not(target_arch = "wasm32"))]
impl Drop for SceneHotReloader {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            let (lock, cvar) = &*shared;
            if let Ok(mut guard) = lock.lock() {
                guard.stop = true;
            }
            cvar.notify_all();
        }
        self.rx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_watcher_thread(
    shared: Arc<(Mutex<WatcherShared>, Condvar)>,
    tx: mpsc::Sender<HotReloadEvent>,
) {
    let (lock, cvar) = &*shared;
    let mut next_poll_at: Option<Instant> = None;
    let mut last_interval = Duration::ZERO;
    let mut last_scene_gen = u64::MAX;

    loop {
        let (scene_gen, assets_gen, scene_snapshot, assets_snapshot) = {
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            loop {
                if guard.stop {
                    return;
                }
                let has_work = guard.enabled
                    && !guard.poll_interval.is_zero()
                    && (guard.scene.is_some() || !guard.assets.is_empty());
                if !has_work {
                    next_poll_at = None;
                    guard = match cvar.wait(guard) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                    continue;
                }

                let now = Instant::now();
                if guard.poll_interval != last_interval || guard.scene_gen != last_scene_gen {
                    last_interval = guard.poll_interval;
                    last_scene_gen = guard.scene_gen;
                    next_poll_at = Some(now + guard.poll_interval);
                }
                let target = *next_poll_at.get_or_insert(now + guard.poll_interval);
                if now < target {
                    let wait_dur = target.saturating_duration_since(now);
                    let (g, _) = match cvar.wait_timeout(guard, wait_dur) {
                        Ok(res) => res,
                        Err(_) => return,
                    };
                    guard = g;
                    continue;
                }

                let s_gen = guard.scene_gen;
                let a_gen = guard.assets_gen;
                let scene = guard.scene.clone();
                let assets: Vec<(String, PathBuf, Option<SystemTime>)> = guard
                    .assets
                    .iter()
                    .map(|(u, (p, m))| (u.clone(), p.clone(), *m))
                    .collect();
                next_poll_at = Some(now + guard.poll_interval);
                break (s_gen, a_gen, scene, assets);
            }
        };

        // Run all filesystem metadata syscalls completely off the main thread & outside the mutex!
        let scene_changed = scene_snapshot.and_then(|(path, prev_mtime)| {
            let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok()?;
            if prev_mtime != Some(mtime) {
                Some((path, mtime))
            } else {
                None
            }
        });

        let mut changed_assets = Vec::new();
        for (uri, path, prev_mtime) in assets_snapshot {
            if let Ok(mtime) = std::fs::metadata(&path).and_then(|m| m.modified()) {
                if prev_mtime != Some(mtime) {
                    changed_assets.push((uri, path, mtime));
                }
            }
        }

        if scene_changed.is_none() && changed_assets.is_empty() {
            continue;
        }

        let (emit_scene, emit_assets) = {
            let Ok(mut guard) = lock.lock() else {
                return;
            };
            if guard.stop || !guard.enabled {
                (false, false)
            } else {
                let s_ok = if let Some((_, mtime)) = &scene_changed {
                    if guard.scene_gen == scene_gen {
                        if let Some(ref mut sc) = guard.scene {
                            sc.1 = Some(*mtime);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                let a_ok = if !changed_assets.is_empty() && guard.assets_gen == assets_gen {
                    for (uri, _, mtime) in &changed_assets {
                        if let Some(entry) = guard.assets.get_mut(uri) {
                            entry.1 = Some(*mtime);
                        }
                    }
                    true
                } else {
                    false
                };
                (s_ok, a_ok)
            }
        };

        if emit_scene {
            if let Some((path, mtime)) = scene_changed {
                if tx
                    .send(HotReloadEvent::SceneChanged {
                        generation: scene_gen,
                        path,
                        mtime,
                    })
                    .is_err()
                {
                    return;
                }
            }
        }
        if emit_assets
            && tx
                .send(HotReloadEvent::AssetsChanged {
                    generation: assets_gen,
                    changed: changed_assets,
                })
                .is_err()
        {
            return;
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

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn scene_hot_reloader_background_thread_detects_scene_and_asset_changes() {
        let scene_path = std::env::temp_dir().join(format!(
            "splax_hot_reload_bg_scene_{}.json",
            std::process::id()
        ));
        let asset_path = std::env::temp_dir().join(format!(
            "splax_hot_reload_bg_asset_{}.bin",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&scene_path);
        let _ = std::fs::remove_file(&asset_path);

        let base_time = SystemTime::now();
        let v1 = r#"{ "name": "BgInitial", "solids": [], "emitters": [] }"#;
        let v2 = r#"{ "name": "BgUpdated", "solids": [], "emitters": [] }"#;
        write_script_with_mtime(&scene_path, v1, base_time);
        write_script_with_mtime(&asset_path, "asset_v1", base_time);

        let mut reloader = SceneHotReloader::new();
        reloader.poll_interval = Duration::from_millis(15);
        reloader.watch(scene_path.clone());
        reloader.watch_asset("res://mesh.spxg", asset_path.clone());

        assert!(reloader.poll_changed_path().is_none());
        assert!(reloader.poll_changed_assets().is_empty());

        write_script_with_mtime(&scene_path, v2, base_time + Duration::from_secs(2));
        write_script_with_mtime(&asset_path, "asset_v2", base_time + Duration::from_secs(2));

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut saw_scene = false;
        let mut saw_asset = false;
        while (!saw_scene || !saw_asset) && Instant::now() < deadline {
            if let Some(p) = reloader.poll_changed_path() {
                assert_eq!(p, scene_path);
                saw_scene = true;
            }
            for (uri, p) in reloader.poll_changed_assets() {
                assert_eq!(uri, "res://mesh.spxg");
                assert_eq!(p, asset_path);
                saw_asset = true;
            }
            if !saw_scene || !saw_asset {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(saw_scene, "background watcher must detect modified scene file");
        assert!(saw_asset, "background watcher must detect modified asset file");

        reloader.clear();
        let _ = std::fs::remove_file(&scene_path);
        let _ = std::fs::remove_file(&asset_path);
    }
}
