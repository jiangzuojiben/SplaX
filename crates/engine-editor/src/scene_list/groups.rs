//! Scene List group categories, built-in/custom group definitions, and `.splax/scene_groups.json` persistence.

use crate::scene_list::scanner::SceneIndexEntry;
use crate::theme;
use egui::Color32;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

/// Built-in default group ID where all ungrouped project scenes reside (protected from deletion).
pub const GROUP_ID_DEFAULT: &str = "default";
/// Built-in Whitebox Levels (`白盒关卡`) group ID (visible by default unless explicitly deleted).
pub const GROUP_ID_WHITEBOX: &str = "whitebox_levels";
pub const SCENE_GROUPS_REL_PATH: &str = ".splax/scene_groups.json";

/// Top-level scene categories discovered from workspace & built-in labs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SceneCategory {
    ProjectCustom,
    CoreAndAuthoring,
    RenderingAndVolumetric,
    WorldTerrainPhysics,
    MotionVfxCinematics,
    GameplayUiInputAudio,
    InfraAndDebug,
}

impl SceneCategory {
    pub const BUILTIN: &'static [Self] = &[
        Self::CoreAndAuthoring,
        Self::RenderingAndVolumetric,
        Self::WorldTerrainPhysics,
        Self::MotionVfxCinematics,
        Self::GameplayUiInputAudio,
        Self::InfraAndDebug,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ProjectCustom => GROUP_ID_DEFAULT,
            Self::CoreAndAuthoring => "Core & Authoring",
            Self::RenderingAndVolumetric => "Rendering & Volumetric",
            Self::WorldTerrainPhysics => "World, Terrain & Physics",
            Self::MotionVfxCinematics => "Motion, VFX & Cinematics",
            Self::GameplayUiInputAudio => "Gameplay, UI, Input & Audio",
            Self::InfraAndDebug => "Infra & Debug",
        }
    }

    pub fn group_id(self) -> &'static str {
        match self {
            Self::ProjectCustom => GROUP_ID_DEFAULT,
            Self::CoreAndAuthoring => "builtin:core",
            Self::RenderingAndVolumetric => "builtin:rendering",
            Self::WorldTerrainPhysics => "builtin:world",
            Self::MotionVfxCinematics => "builtin:motion",
            Self::GameplayUiInputAudio => "builtin:gameplay",
            Self::InfraAndDebug => "builtin:infra",
        }
    }

    pub fn from_lab_group(group: &str) -> Self {
        match group {
            "Core & Authoring" => Self::CoreAndAuthoring,
            "Rendering & Volumetric" => Self::RenderingAndVolumetric,
            "World, Terrain & Physics" => Self::WorldTerrainPhysics,
            "Motion, VFX & Cinematics" => Self::MotionVfxCinematics,
            "Gameplay, UI, Input & Audio" => Self::GameplayUiInputAudio,
            "Infra & Debug" => Self::InfraAndDebug,
            _ => Self::ProjectCustom,
        }
    }

    pub fn accent(self) -> Color32 {
        match self {
            Self::ProjectCustom => theme::ACCENT_BLUE,
            Self::CoreAndAuthoring => theme::CAT_MESH,
            Self::RenderingAndVolumetric => theme::CAT_LIGHT,
            Self::WorldTerrainPhysics => theme::CAT_TERRAIN,
            Self::MotionVfxCinematics => theme::CAT_VFX,
            Self::GameplayUiInputAudio => theme::CAT_GAMEPLAY,
            Self::InfraAndDebug => theme::CAT_SCRIPT,
        }
    }
}

/// One user-created custom group in the Scene List.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomSceneGroup {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub color_idx: u8,
}

/// Kind of group shown in the Scene List hierarchy.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SceneGroupKind {
    Default,
    Whitebox,
    Custom,
    Builtin(SceneCategory),
}

/// Resolved visual descriptor for a group section in the Scene List.
#[derive(Clone, Debug)]
pub struct SceneGroupDescriptor {
    pub id: String,
    pub name: String,
    pub accent: Color32,
    pub kind: SceneGroupKind,
    pub always_show_when_empty: bool,
    pub deletable: bool,
}

const CUSTOM_GROUP_PALETTE: &[Color32] = &[
    Color32::from_rgb(86, 198, 224),
    Color32::from_rgb(138, 210, 128),
    Color32::from_rgb(240, 176, 92),
    Color32::from_rgb(214, 140, 232),
    Color32::from_rgb(242, 130, 148),
    Color32::from_rgb(122, 176, 250),
];

/// Persistent Scene List group configuration stored under `<project_root>/.splax/scene_groups.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneGroupsConfig {
    /// User-created custom groups displayed right after `default` and `白盒关卡`.
    #[serde(default)]
    pub custom_groups: Vec<CustomSceneGroup>,
    /// Optional user-renamed display labels for non-custom groups.
    #[serde(default)]
    pub group_name_overrides: BTreeMap<String, String>,
    /// Explicit mapping from normalized `entry.scene_key()` -> `group_id`.
    #[serde(default)]
    pub scene_group_assignments: BTreeMap<String, String>,
    /// User-renamed display names keyed by normalized `entry.scene_key()`.
    #[serde(default)]
    pub scene_name_overrides: BTreeMap<String, String>,
    /// If the user explicitly deleted the default `白盒关卡` group, keep it hidden across restarts.
    #[serde(default)]
    pub hide_whitebox_group: bool,
}

impl SceneGroupsConfig {
    pub fn config_path(project_root: Option<&Path>) -> Option<PathBuf> {
        project_root.map(|r| r.join(SCENE_GROUPS_REL_PATH))
    }

    pub fn load(project_root: Option<&Path>) -> Self {
        let Some(path) = Self::config_path(project_root) else {
            return Self::default();
        };
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    pub fn save(&self, project_root: Option<&Path>) {
        let Some(path) = Self::config_path(project_root) else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, json);
        }
    }

    /// True if `group_id` is currently a valid visible group in this config.
    pub fn group_exists(&self, group_id: &str) -> bool {
        if group_id == GROUP_ID_DEFAULT {
            return true;
        }
        if group_id == GROUP_ID_WHITEBOX {
            return !self.hide_whitebox_group;
        }
        if self.custom_groups.iter().any(|g| g.id == group_id) {
            return true;
        }
        SceneCategory::BUILTIN
            .iter()
            .any(|c| c.group_id() == group_id)
    }

    /// Display name for `group_id`, respecting user renames.
    pub fn group_display_name(&self, group_id: &str) -> String {
        if let Some(g) = self.custom_groups.iter().find(|g| g.id == group_id) {
            return g.name.clone();
        }
        if let Some(ov) = self.group_name_overrides.get(group_id) {
            if !ov.trim().is_empty() {
                return ov.clone();
            }
        }
        if group_id == GROUP_ID_DEFAULT {
            return SceneCategory::ProjectCustom.label().to_string();
        }
        if group_id == GROUP_ID_WHITEBOX {
            return "白盒关卡".to_string();
        }
        for &cat in SceneCategory::BUILTIN {
            if cat.group_id() == group_id {
                return cat.label().to_string();
            }
        }
        group_id.to_string()
    }

    /// Build the ordered list of groups shown in the Scene List:
    /// 1. `default` (ungrouped scenes live here by default; protected from deletion)
    /// 2. `白盒关卡` (initially empty; always visible unless explicitly deleted)
    /// 3. User custom groups (in creation order)
    /// 4. Built-in showcase categories
    pub fn all_groups(&self) -> Vec<SceneGroupDescriptor> {
        let mut out = Vec::with_capacity(8 + self.custom_groups.len());
        out.push(SceneGroupDescriptor {
            id: GROUP_ID_DEFAULT.to_string(),
            name: self.group_display_name(GROUP_ID_DEFAULT),
            accent: theme::ACCENT_BLUE,
            kind: SceneGroupKind::Default,
            always_show_when_empty: true,
            deletable: false,
        });
        if !self.hide_whitebox_group {
            out.push(SceneGroupDescriptor {
                id: GROUP_ID_WHITEBOX.to_string(),
                name: self.group_display_name(GROUP_ID_WHITEBOX),
                accent: Color32::from_rgb(245, 178, 86),
                kind: SceneGroupKind::Whitebox,
                always_show_when_empty: true,
                deletable: true,
            });
        }
        for g in &self.custom_groups {
            let accent = CUSTOM_GROUP_PALETTE[(g.color_idx as usize) % CUSTOM_GROUP_PALETTE.len()];
            out.push(SceneGroupDescriptor {
                id: g.id.clone(),
                name: g.name.clone(),
                accent,
                kind: SceneGroupKind::Custom,
                always_show_when_empty: true,
                deletable: true,
            });
        }
        for &cat in SceneCategory::BUILTIN {
            let id = cat.group_id().to_string();
            let name = self.group_display_name(&id);
            out.push(SceneGroupDescriptor {
                id,
                name,
                accent: cat.accent(),
                kind: SceneGroupKind::Builtin(cat),
                always_show_when_empty: false,
                deletable: false,
            });
        }
        out
    }

    /// Resolve which group ID `entry` currently belongs to.
    pub fn resolve_group_id(&self, entry: &SceneIndexEntry) -> String {
        let key = entry.scene_key();
        if let Some(assigned) = self.scene_group_assignments.get(&key) {
            if self.group_exists(assigned) {
                return assigned.clone();
            }
            return GROUP_ID_DEFAULT.to_string();
        }
        if !entry.is_builtin || entry.category == SceneCategory::ProjectCustom {
            GROUP_ID_DEFAULT.to_string()
        } else {
            entry.category.group_id().to_string()
        }
    }

    /// Create a brand-new custom group with a unique ID and name.
    pub fn create_custom_group(&mut self, base_name: &str) -> CustomSceneGroup {
        let base = if base_name.trim().is_empty() {
            "Group"
        } else {
            base_name.trim()
        };
        let mut idx = 1usize;
        let id = loop {
            let cand = format!("custom_{idx}");
            if !self.custom_groups.iter().any(|g| g.id == cand) {
                break cand;
            }
            idx += 1;
        };
        let existing_names: HashSet<String> = self
            .all_groups()
            .into_iter()
            .map(|g| g.name.to_ascii_lowercase())
            .collect();
        let name = if !existing_names.contains(&base.to_ascii_lowercase()) {
            base.to_string()
        } else {
            let mut n = 2usize;
            loop {
                let cand = format!("{base} {n}");
                if !existing_names.contains(&cand.to_ascii_lowercase()) {
                    break cand;
                }
                n += 1;
            }
        };
        let color_idx = (self.custom_groups.len() % CUSTOM_GROUP_PALETTE.len()) as u8;
        let group = CustomSceneGroup {
            id,
            name,
            color_idx,
        };
        self.custom_groups.push(group.clone());
        group
    }

    /// Rename any existing group. Returns `true` if updated.
    pub fn rename_group(&mut self, group_id: &str, new_name: &str) -> bool {
        let trimmed = new_name.trim();
        if trimmed.is_empty() || !self.group_exists(group_id) {
            return false;
        }
        if let Some(g) = self.custom_groups.iter_mut().find(|g| g.id == group_id) {
            g.name = trimmed.to_string();
            return true;
        }
        self.group_name_overrides
            .insert(group_id.to_string(), trimmed.to_string());
        true
    }

    /// Delete a deletable group (`whitebox_levels` or user custom group).
    /// Any scenes assigned to the deleted group fall back cleanly to `default`.
    pub fn delete_group(&mut self, group_id: &str) -> Option<String> {
        if group_id == GROUP_ID_DEFAULT {
            return None;
        }
        let deleted_name = if group_id == GROUP_ID_WHITEBOX {
            if self.hide_whitebox_group {
                return None;
            }
            let name = self.group_display_name(GROUP_ID_WHITEBOX);
            self.hide_whitebox_group = true;
            self.group_name_overrides.remove(GROUP_ID_WHITEBOX);
            name
        } else if let Some(pos) = self.custom_groups.iter().position(|g| g.id == group_id) {
            self.custom_groups.remove(pos).name
        } else {
            return None;
        };

        for assigned in self.scene_group_assignments.values_mut() {
            if assigned == group_id {
                *assigned = GROUP_ID_DEFAULT.to_string();
            }
        }
        Some(deleted_name)
    }

    /// Assign a scene key to `group_id` (falling back to `default` if group does not exist).
    pub fn assign_scene_to_group(&mut self, scene_key: &str, group_id: &str) {
        let norm_key = scene_key.replace('\\', "/").to_ascii_lowercase();
        let target = if self.group_exists(group_id) {
            group_id.to_string()
        } else {
            GROUP_ID_DEFAULT.to_string()
        };
        self.scene_group_assignments.insert(norm_key, target);
    }

    /// Record a display-name override for a scene key.
    pub fn rename_scene(&mut self, scene_key: &str, new_name: &str) -> bool {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return false;
        }
        let norm_key = scene_key.replace('\\', "/").to_ascii_lowercase();
        self.scene_name_overrides
            .insert(norm_key, trimmed.to_string());
        true
    }

    /// Migrate group assignment & rename override when a custom scene file is renamed on disk.
    pub fn migrate_scene_key(&mut self, old_key: &str, new_key: &str) {
        let old_norm = old_key.replace('\\', "/").to_ascii_lowercase();
        let new_norm = new_key.replace('\\', "/").to_ascii_lowercase();
        if old_norm == new_norm {
            return;
        }
        if let Some(gid) = self.scene_group_assignments.remove(&old_norm) {
            self.scene_group_assignments.insert(new_norm.clone(), gid);
        }
        if let Some(name) = self.scene_name_overrides.remove(&old_norm) {
            self.scene_name_overrides.insert(new_norm, name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_groups_default_whitebox_custom_rename_delete_and_persistence() {
        let mut cfg = SceneGroupsConfig::default();
        let groups = cfg.all_groups();
        assert_eq!(groups[0].id, GROUP_ID_DEFAULT);
        assert!(!groups[0].deletable);
        assert_eq!(groups[1].id, GROUP_ID_WHITEBOX);
        assert_eq!(groups[1].name, "白盒关卡");
        assert!(groups[1].always_show_when_empty);

        let ungrouped = SceneIndexEntry {
            stem: "my_level".into(),
            display_name: "my_level".into(),
            rel_path: "scenes/my_level.ron".into(),
            res_uri: "res://scenes/my_level.ron".into(),
            abs_path: None,
            category: SceneCategory::ProjectCustom,
            is_builtin: false,
            preset_id: None,
            doc_rel_path: None,
            size_bytes: 0,
            format_badge: "RON",
        };
        assert_eq!(cfg.resolve_group_id(&ungrouped), GROUP_ID_DEFAULT);

        let g = cfg.create_custom_group("Levels");
        assert_eq!(g.name, "Levels");
        assert!(cfg.rename_group(&g.id, "Boss Arenas"));
        assert_eq!(cfg.group_display_name(&g.id), "Boss Arenas");

        cfg.assign_scene_to_group(&ungrouped.scene_key(), &g.id);
        assert_eq!(cfg.resolve_group_id(&ungrouped), g.id);

        assert!(cfg.rename_scene(&ungrouped.scene_key(), "Custom Sanctuary"));
        assert_eq!(
            ungrouped.display_label_with_config(&cfg),
            "Custom Sanctuary"
        );

        // Deleting default is forbidden; deleting custom moves its scenes back to default
        assert!(cfg.delete_group(GROUP_ID_DEFAULT).is_none());
        assert_eq!(cfg.delete_group(&g.id).as_deref(), Some("Boss Arenas"));
        assert_eq!(cfg.resolve_group_id(&ungrouped), GROUP_ID_DEFAULT);

        // Deleting whitebox persists hide_whitebox_group across save/load roundtrip
        assert_eq!(cfg.delete_group(GROUP_ID_WHITEBOX).as_deref(), Some("白盒关卡"));
        assert!(cfg.hide_whitebox_group);

        let tmp = std::env::temp_dir().join(format!(
            "splax_scene_groups_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        cfg.save(Some(&tmp));
        let reloaded = SceneGroupsConfig::load(Some(&tmp));
        assert_eq!(reloaded, cfg);

        // Corrupted JSON gracefully falls back to default without panicking
        let bad_path = SceneGroupsConfig::config_path(Some(&tmp)).unwrap();
        std::fs::write(&bad_path, "{ not valid json").unwrap();
        let fallback = SceneGroupsConfig::load(Some(&tmp));
        assert_eq!(fallback, SceneGroupsConfig::default());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
