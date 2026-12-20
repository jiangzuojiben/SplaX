//! Workspace scene file scanner & built-in Module Lab catalog indexer.

use crate::menubar::{LabTarget, MODULE_LAB_GROUPS};
use crate::scene_list::groups::{SceneCategory, SceneGroupsConfig};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// One indexed scene discovered in the engine workspace or built-in lab registry.
#[derive(Clone, Debug)]
pub struct SceneIndexEntry {
    pub stem: String,
    pub display_name: String,
    pub rel_path: String,
    pub res_uri: String,
    pub abs_path: Option<PathBuf>,
    pub category: SceneCategory,
    pub is_builtin: bool,
    pub preset_id: Option<&'static str>,
    pub doc_rel_path: Option<String>,
    pub size_bytes: u64,
    pub format_badge: &'static str,
}

impl SceneIndexEntry {
    /// Stable normalized identifier for group assignments and rename overrides.
    pub fn scene_key(&self) -> String {
        if !self.res_uri.is_empty() {
            self.res_uri.replace('\\', "/").to_ascii_lowercase()
        } else {
            self.rel_path.replace('\\', "/").to_ascii_lowercase()
        }
    }

    pub fn display_label_with_config(&self, groups: &SceneGroupsConfig) -> String {
        if let Some(ov) = groups.scene_name_overrides.get(&self.scene_key()) {
            if !ov.trim().is_empty() {
                return ov.clone();
            }
        }
        self.display_name.clone()
    }
}

pub fn sanitize_scene_file_stem(raw: &str) -> String {
    let s: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "untitled_scene".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn format_bytes_short(bytes: u64) -> String {
    if bytes == 0 {
        return String::new();
    }
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn scan_scene_files_recursive(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf, u64)>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(
                name,
                ".git" | ".splax" | "target" | "dist" | "node_modules" | ".cargo"
            ) {
                continue;
            }
            scan_scene_files_recursive(root, &p, out);
            continue;
        }
        let file_name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let lower = file_name.to_ascii_lowercase();
        if !(lower.ends_with(".ron") || lower.ends_with(".json")) {
            continue;
        }
        // Skip non-scene asset descriptors (.prefab.ron, .vfx.ron, .seq.ron, .anim.ron, etc.)
        if lower.ends_with(".prefab.ron")
            || lower.ends_with(".vfx.ron")
            || lower.ends_with(".seq.ron")
            || lower.ends_with(".anim.ron")
            || lower.ends_with(".contacts.ron")
            || lower.ends_with(".project.ron")
            || lower.ends_with(".graph.ron")
        {
            continue;
        }
        let rel = p
            .strip_prefix(root)
            .ok()
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|| file_name.to_string());
        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        out.push((rel, p, size));
    }
}

fn humanize_stem(stem: &str) -> String {
    stem.split(['_', '-'])
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().to_string() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Scan project scene files on disk and merge with built-in `MODULE_LAB_GROUPS` entries.
pub fn scan_engine_scenes(
    project_root: Option<&Path>,
    scenes_rel_dir: &str,
) -> Vec<SceneIndexEntry> {
    let mut disk_files: Vec<(String, PathBuf, u64)> = Vec::new();
    if let Some(root) = project_root {
        let dir = if scenes_rel_dir.trim().is_empty() {
            root.join("scenes")
        } else {
            root.join(scenes_rel_dir)
        };
        if dir.is_dir() {
            scan_scene_files_recursive(root, &dir, &mut disk_files);
        }
    }
    disk_files.sort_by(|a, b| a.0.cmp(&b.0));

    // Build lookup by normalized res:// URI and stem
    let mut disk_by_uri: HashMap<String, (String, PathBuf, u64)> = HashMap::new();
    let mut disk_by_stem: HashMap<String, (String, PathBuf, u64)> = HashMap::new();
    for (rel, abs, sz) in &disk_files {
        let uri = format!("res://{rel}");
        disk_by_uri.insert(uri.to_ascii_lowercase(), (rel.clone(), abs.clone(), *sz));
        if let Some(stem) = abs.file_stem().and_then(|s| s.to_str()) {
            disk_by_stem
                .entry(stem.to_ascii_lowercase())
                .or_insert_with(|| (rel.clone(), abs.clone(), *sz));
        }
    }

    let mut entries: Vec<SceneIndexEntry> = Vec::new();
    let mut seen_uris: HashSet<String> = HashSet::new();
    let mut seen_stems: HashSet<String> = HashSet::new();

    // 1. Register built-in MODULE_LAB_GROUPS scenes
    for &(group_label, items) in MODULE_LAB_GROUPS {
        let cat = SceneCategory::from_lab_group(group_label);
        for &(title, target) in items {
            match target {
                LabTarget::Preset(preset_id) => {
                    let disk_match = disk_by_stem.get(&preset_id.to_ascii_lowercase()).cloned();
                    let (rel_path, res_uri, abs_path, size_bytes, format_badge) =
                        if let Some((rel, abs, sz)) = disk_match {
                            let uri = format!("res://{rel}");
                            seen_uris.insert(uri.to_ascii_lowercase());
                            let badge = if rel.to_ascii_lowercase().ends_with(".json") {
                                "JSON"
                            } else {
                                "RON"
                            };
                            (rel, uri, Some(abs), sz, badge)
                        } else {
                            let uri = format!("preset://{preset_id}");
                            seen_uris.insert(uri.to_ascii_lowercase());
                            (uri.clone(), uri, None, 0, "PRESET")
                        };
                    seen_stems.insert(preset_id.to_ascii_lowercase());
                    entries.push(SceneIndexEntry {
                        stem: preset_id.to_string(),
                        display_name: title.to_string(),
                        rel_path,
                        res_uri,
                        abs_path,
                        category: cat,
                        is_builtin: true,
                        preset_id: Some(preset_id),
                        doc_rel_path: None,
                        size_bytes,
                        format_badge,
                    });
                }
                LabTarget::SceneUri(uri) => {
                    let low = uri.to_ascii_lowercase();
                    let rel_fallback = uri.strip_prefix("res://").unwrap_or(uri).to_string();
                    let stem = Path::new(&rel_fallback)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&rel_fallback)
                        .to_string();
                    let (rel_path, abs_path, size_bytes) =
                        if let Some((rel, abs, sz)) = disk_by_uri.get(&low) {
                            (rel.clone(), Some(abs.clone()), *sz)
                        } else {
                            let abs = project_root
                                .map(|r| r.join(&rel_fallback))
                                .filter(|p| p.exists());
                            let sz = abs
                                .as_ref()
                                .and_then(|p| std::fs::metadata(p).ok())
                                .map(|m| m.len())
                                .unwrap_or(0);
                            (rel_fallback, abs, sz)
                        };
                    let badge = if rel_path.to_ascii_lowercase().ends_with(".json") {
                        "JSON"
                    } else {
                        "RON"
                    };
                    seen_uris.insert(low);
                    seen_stems.insert(stem.to_ascii_lowercase());
                    entries.push(SceneIndexEntry {
                        stem,
                        display_name: title.to_string(),
                        rel_path,
                        res_uri: uri.to_string(),
                        abs_path,
                        category: cat,
                        is_builtin: true,
                        preset_id: None,
                        doc_rel_path: None,
                        size_bytes,
                        format_badge: badge,
                    });
                }
            }
        }
    }

    // 2. Register all remaining disk scenes under `scenes/` as project scenes
    for (rel, abs, sz) in disk_files {
        let uri = format!("res://{rel}");
        if seen_uris.contains(&uri.to_ascii_lowercase()) {
            continue;
        }
        let stem = abs
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("scene")
            .to_string();
        if seen_stems.contains(&stem.to_ascii_lowercase()) {
            continue;
        }
        let badge = if rel.to_ascii_lowercase().ends_with(".json") {
            "JSON"
        } else {
            "RON"
        };
        entries.push(SceneIndexEntry {
            display_name: humanize_stem(&stem),
            stem,
            rel_path: rel,
            res_uri: uri,
            abs_path: Some(abs),
            category: SceneCategory::ProjectCustom,
            is_builtin: false,
            preset_id: None,
            doc_rel_path: None,
            size_bytes: sz,
            format_badge: badge,
        });
    }

    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_engine_scenes_indexes_workspace_and_ignores_non_scene_files() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_scene_scan_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("scenes/levels")).unwrap();
        std::fs::create_dir_all(tmp.join("scenes/.git")).unwrap();
        std::fs::create_dir_all(tmp.join("scenes/target")).unwrap();
        std::fs::write(tmp.join("scenes/my_custom_stage.ron"), b"()").unwrap();
        std::fs::write(tmp.join("scenes/levels/boss_room.json"), b"{}").unwrap();
        std::fs::write(tmp.join("scenes/ignored.prefab.ron"), b"()").unwrap();
        std::fs::write(tmp.join("scenes/.git/hidden.ron"), b"()").unwrap();
        std::fs::write(tmp.join("scenes/target/build.ron"), b"()").unwrap();

        let entries = scan_engine_scenes(Some(&tmp), "scenes");
        assert!(entries
            .iter()
            .any(|e| e.stem == "floating_island" && e.is_builtin));
        assert!(entries
            .iter()
            .any(|e| e.stem == "my_custom_stage" && !e.is_builtin && e.format_badge == "RON"));
        assert!(entries
            .iter()
            .any(|e| e.stem == "boss_room" && !e.is_builtin && e.format_badge == "JSON"));
        assert!(!entries.iter().any(|e| e.stem == "ignored.prefab"));
        assert!(!entries.iter().any(|e| e.stem == "hidden"));
        assert!(!entries.iter().any(|e| e.stem == "build"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
