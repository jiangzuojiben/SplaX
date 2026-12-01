use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Lightweight polling watcher for `scripts/**/*.luau` enabling live Play-mode hot-reload
/// with zero extra OS-watcher dependencies (handles restores via `mt != prev`, prunes deleted files,
/// and avoids symlink directory cycles).
#[derive(Clone, Debug)]
pub struct ScriptHotReloader {
    pub root: PathBuf,
    pub enabled: bool,
    mtimes: HashMap<PathBuf, SystemTime>,
}

impl ScriptHotReloader {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let mut r = Self {
            root: root.into(),
            enabled: true,
            mtimes: HashMap::new(),
        };
        r.seed_mtimes();
        r
    }

    pub fn seed_mtimes(&mut self) {
        self.mtimes.clear();
        if self.root.is_dir() {
            let mut files = Vec::new();
            collect_luau_files(&self.root, &mut files, 0);
            for p in files {
                if let Ok(mt) = std::fs::metadata(&p).and_then(|m| m.modified()) {
                    self.mtimes.insert(p, mt);
                }
            }
        }
    }

    /// Poll `root` for newly added or modified `.luau`/`.lua` files, returning normalized module names
    /// (e.g. `"abilities/gravity_slam"`).
    pub fn poll_changed_modules(&mut self) -> Vec<String> {
        if !self.enabled || !self.root.is_dir() {
            return Vec::new();
        }
        let mut files = Vec::new();
        collect_luau_files(&self.root, &mut files, 0);
        let seen: HashSet<PathBuf> = files.iter().cloned().collect();
        // Prune deleted files so re-creating them later triggers reload cleanly
        self.mtimes.retain(|p, _| seen.contains(p));

        let mut changed = Vec::new();
        for p in files {
            let Ok(mt) = std::fs::metadata(&p).and_then(|m| m.modified()) else {
                continue;
            };
            let is_modified = match self.mtimes.get(&p) {
                Some(&prev) => mt != prev,
                None => true,
            };
            if is_modified {
                self.mtimes.insert(p.clone(), mt);
                if let Some(mod_name) = path_to_module_name(&self.root, &p) {
                    changed.push(mod_name);
                }
            }
        }
        changed
    }
}

fn collect_luau_files(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 16 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let p = entry.path();
        if ft.is_dir() {
            collect_luau_files(&p, out, depth + 1);
        } else if ft.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("luau") || e.eq_ignore_ascii_case("lua"))
                .unwrap_or(false)
        {
            let fname_lower = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !fname_lower.ends_with(".d.luau") {
                out.push(p);
            }
        }
    }
}

pub fn path_to_module_name(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let s = rel.to_string_lossy().replace('\\', "/");
    let lower = s.to_ascii_lowercase();
    let trimmed = if lower.ends_with(".luau") {
        &s[..s.len() - 5]
    } else if lower.ends_with(".lua") {
        &s[..s.len() - 4]
    } else {
        &s
    };
    Some(trimmed.to_string())
}
