//! UE5/Unity-style Dockable `Scene List` Panel, Multi-Scene Indexing, Custom Scene Groups
//! (`default`, `白盒关卡` / Whitebox Levels, user custom groups), Inline Double-Click Rename,
//! New Scene Templates, and Unsaved-Changes Lifecycle Guard.

use crate::i18n::{t, tf};
use crate::icons::{self, IconKind};
use crate::menubar::{LabTarget, MODULE_LAB_GROUPS, lab_entry_label, lab_group_label};
use crate::theme;
use egui::{Color32, CornerRadius, Sense, Stroke, Ui, pos2, vec2};
use engine_core::render_settings::FootprintShape;
use engine_ecs::components::{CameraComp, DirectionalLightComp, SkyLightComp, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_runtime::host::EngineHost;
use engine_scene::scene_doc::SceneDoc;
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Built-in default group ID where all ungrouped scenes reside (protected from deletion).
pub const GROUP_ID_DEFAULT: &str = "default";
/// Built-in Whitebox Levels group ID (present by default and initially empty).
pub const GROUP_ID_WHITEBOX: &str = "whitebox_levels";

const SCENE_GROUPS_REL_PATH: &str = ".splax/scene_groups.json";
const SCROLLBAR_RIGHT_GUTTER: f32 = 14.0;

/// Full in-memory record for one currently open scene in SplaX Studio's multi-scene workspace.
#[derive(Clone, Debug)]
pub struct OpenSceneSlot {
    pub id: u64,
    pub name: String,
    pub path: Option<PathBuf>,
    pub uri: String,
    pub preset_id: Option<String>,
    pub dirty: bool,
    pub entity_count: usize,
    /// Full editable scene snapshot (world + settings + editor camera) preserved while
    /// this scene stays open in the background.
    pub snapshot: Option<SceneDoc>,
}

/// Lightweight read-only summary of an open scene shared with Outliner & Scene List panels.
#[derive(Clone, Debug)]
pub struct OpenSceneSummary {
    pub id: u64,
    pub name: String,
    pub path: Option<PathBuf>,
    pub uri: String,
    pub preset_id: Option<String>,
    pub is_active: bool,
    pub dirty: bool,
    pub entity_count: usize,
}

impl OpenSceneSummary {
    /// True if this open scene slot corresponds to `entry` in the Scene List index.
    pub fn matches_entry(&self, entry: &SceneIndexEntry) -> bool {
        if let (Some(ap), Some(ep)) = (self.path.as_deref(), entry.abs_path.as_deref()) {
            let a_norm = ap.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
            let e_norm = ep.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
            if a_norm == e_norm {
                return true;
            }
        }
        if !self.uri.is_empty() && !entry.res_uri.is_empty() {
            let a_uri = self.uri.replace('\\', "/").to_ascii_lowercase();
            let e_uri = entry.res_uri.replace('\\', "/").to_ascii_lowercase();
            if a_uri == e_uri {
                return true;
            }
        }
        if let (Some(sp), Some(ep)) = (self.preset_id.as_deref(), entry.preset_id) {
            if sp.eq_ignore_ascii_case(ep) {
                return true;
            }
        }
        false
    }

    /// Compact display path (relative to `project_root` if available, else URI or fallback label).
    pub fn display_subtitle(&self, project_root: Option<&Path>) -> String {
        if let Some(p) = self.path.as_deref() {
            project_root
                .and_then(|r| p.strip_prefix(r).ok())
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|| p.display().to_string())
        } else if !self.uri.is_empty() {
            self.uri.clone()
        } else {
            t("outliner.scene_card.unsaved_file") /* Unsaved Scene */.to_string()
        }
    }
}

/// Starter templates available when creating a brand-new scene in SplaX Studio.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NewSceneTemplate {
    /// Starter stage with MainCamera, SunLight, SkyLight, and a 20m x 20m neutral ground slab.
    #[default]
    BasicLitStage,
    /// Level blockout starter with 60m x 60m greybox ground, lighting, and a 1.8m human scale dummy.
    WhiteboxLevel,
    /// Minimal empty scene containing only MainCamera and ambient SkyLight.
    Empty,
}

impl NewSceneTemplate {
    pub const ALL: &'static [Self] = &[Self::BasicLitStage, Self::WhiteboxLevel, Self::Empty];

    pub fn label(self) -> &'static str {
        match self {
            Self::BasicLitStage => t("scene_list.tpl.basic_lit") /* Basic Lit Stage (Recommended) */,
            Self::WhiteboxLevel => t("scene_list.tpl.whitebox_level") /* Whitebox Level Starter */,
            Self::Empty => t("scene_list.tpl.empty") /* Empty Scene */,
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::BasicLitStage => {
                t("scene_list.tpl.basic_lit_desc") /* MainCamera + SunLight + SkyLight + 20m neutral ground floor — ready to edit and test immediately. */
            }
            Self::WhiteboxLevel => {
                t("scene_list.tpl.whitebox_level_desc") /* 60m greybox ground + 1.8m human scale reference + neutral daylight — tailored for whitebox & SketchUp (.skp) layout. */
            }
            Self::Empty => {
                t("scene_list.tpl.empty_desc") /* Minimal MainCamera + ambient SkyLight with zero geometry. */
            }
        }
    }
}

/// Construct a clean, ready-to-edit `GameWorld` from the chosen `NewSceneTemplate`.
pub fn build_new_scene_world(scene_name: &str, template: NewSceneTemplate) -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let trimmed = scene_name.trim();
    let final_name = if trimmed.is_empty() {
        "UntitledScene".to_string()
    } else {
        trimmed.to_string()
    };

    let mut world = GameWorld::new(SceneMeta {
        name: final_name,
        default_res: 0.11,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.12, 0.16, 0.24],
    });

    // Main Camera
    let (cam_pos, cam_rot) = match template {
        NewSceneTemplate::WhiteboxLevel => ([18.0, 14.0, 18.0], [-32.0, 45.0, 0.0]),
        _ => ([9.0, 7.0, 9.0], [-32.0, 45.0, 0.0]),
    };
    world.spawn_blueprint(
        EntityBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: cam_pos,
                rot_deg: cam_rot,
                scale: [1.0; 3],
            },
            ..Default::default()
        }
        .with_comp(
            "camera",
            &CameraComp {
                is_primary: true,
                ..Default::default()
            },
        ),
    );

    // SkyLight (present in all templates so placed actors are always visible)
    world.spawn_blueprint(
        EntityBlueprint {
            name: "SkyLight".into(),
            tags: vec!["light".into(), "sky".into()],
            transform: Transform {
                pos: [0.0, 10.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("sky_light", &SkyLightComp::default()),
    );

    match template {
        NewSceneTemplate::Empty => {}
        NewSceneTemplate::BasicLitStage => {
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "SunLight".into(),
                    tags: vec!["light".into(), "sun".into()],
                    transform: Transform {
                        pos: [6.0, 12.0, 6.0],
                        rot_deg: [-52.0, 38.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("directional_light", &DirectionalLightComp::default()),
            );
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "GroundFloor".into(),
                    tags: vec!["ground".into(), "whitebox".into()],
                    transform: Transform {
                        pos: [0.0, -0.2, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::RoundBox {
                            half_extents: [10.0, 0.2, 10.0],
                            radius: 0.03,
                        },
                        op: CsgOp::Union,
                        res_override: Some(0.22),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [176, 180, 188],
                        roughness: 0.85,
                        metallic: 0.0,
                        footprint: FootprintShape::HardDisc,
                        ..Default::default()
                    },
                ),
            );
        }
        NewSceneTemplate::WhiteboxLevel => {
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "SunLight".into(),
                    tags: vec!["light".into(), "sun".into()],
                    transform: Transform {
                        pos: [12.0, 24.0, 12.0],
                        rot_deg: [-50.0, 40.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("directional_light", &DirectionalLightComp::default()),
            );
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "WhiteboxGround".into(),
                    tags: vec!["ground".into(), "whitebox".into()],
                    transform: Transform {
                        pos: [0.0, -0.25, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::RoundBox {
                            half_extents: [30.0, 0.25, 30.0],
                            radius: 0.04,
                        },
                        op: CsgOp::Union,
                        res_override: Some(0.45),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [168, 173, 182],
                        roughness: 0.88,
                        metallic: 0.0,
                        footprint: FootprintShape::HardDisc,
                        ..Default::default()
                    },
                ),
            );
            // 1.8m human scale reference marker
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "ScaleRef_Human_1.8m".into(),
                    tags: vec!["whitebox".into(), "reference".into(), "scale_ref".into()],
                    transform: Transform {
                        pos: [0.0, 0.9, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Capsule {
                            radius: 0.24,
                            half_height: 0.66,
                        },
                        op: CsgOp::Union,
                        res_override: Some(0.08),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [236, 134, 52],
                        roughness: 0.65,
                        metallic: 0.0,
                        footprint: FootprintShape::HardDisc,
                        ..Default::default()
                    },
                ),
            );
        }
    }

    world.rebuild_children_and_transforms();
    world
}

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

    pub const ALL: &'static [Self] = &[
        Self::ProjectCustom,
        Self::CoreAndAuthoring,
        Self::RenderingAndVolumetric,
        Self::WorldTerrainPhysics,
        Self::MotionVfxCinematics,
        Self::GameplayUiInputAudio,
        Self::InfraAndDebug,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ProjectCustom => t("scene_list.cat.project_custom") /* default */,
            Self::CoreAndAuthoring => lab_group_label("Core & Authoring"),
            Self::RenderingAndVolumetric => lab_group_label("Rendering & Volumetric"),
            Self::WorldTerrainPhysics => lab_group_label("World, Terrain & Physics"),
            Self::MotionVfxCinematics => lab_group_label("Motion, VFX & Cinematics"),
            Self::GameplayUiInputAudio => lab_group_label("Gameplay, UI, Input & Audio"),
            Self::InfraAndDebug => lab_group_label("Infra & Debug"),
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
    /// Optional user-renamed display labels for non-custom groups (including `default`, `whitebox_levels`, or built-ins).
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

    /// Display name for `group_id`, respecting user renames and active UI locale.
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
            return t("scene_list.group.whitebox_levels") /* Whitebox Levels */.to_string();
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
    /// 2. `白盒关卡` / Whitebox Levels (initially empty; always visible unless explicitly deleted)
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
    /// Any ungrouped / custom project scene defaults to `GROUP_ID_DEFAULT` (`"default"`).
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
        let grp = CustomSceneGroup {
            id,
            name,
            color_idx,
        };
        self.custom_groups.push(grp.clone());
        grp
    }

    /// Rename any group (custom, `default`, `whitebox_levels`, or built-in category).
    pub fn rename_group(&mut self, group_id: &str, new_name: &str) -> bool {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return false;
        }
        if let Some(g) = self.custom_groups.iter_mut().find(|g| g.id == group_id) {
            g.name = trimmed.to_string();
            return true;
        }
        if self.group_exists(group_id) {
            self.group_name_overrides
                .insert(group_id.to_string(), trimmed.to_string());
            return true;
        }
        false
    }

    /// Delete a user custom group (or `whitebox_levels`), moving all its scenes to `default`.
    /// Returns the deleted group's display name if deleted, or `None` if protected/missing.
    pub fn delete_group(&mut self, group_id: &str) -> Option<String> {
        if group_id == GROUP_ID_DEFAULT || group_id.starts_with("builtin:") {
            return None;
        }
        let deleted_name = if group_id == GROUP_ID_WHITEBOX {
            if self.hide_whitebox_group {
                return None;
            }
            let name = self.group_display_name(GROUP_ID_WHITEBOX);
            self.hide_whitebox_group = true;
            name
        } else if let Some(pos) = self.custom_groups.iter().position(|g| g.id == group_id) {
            self.custom_groups.remove(pos).name
        } else {
            return None;
        };

        // Reassign every scene from the deleted group into `default`.
        for assigned in self.scene_group_assignments.values_mut() {
            if assigned == group_id {
                *assigned = GROUP_ID_DEFAULT.to_string();
            }
        }
        Some(deleted_name)
    }

    /// Assign a scene key to `group_id`.
    pub fn assign_scene_to_group(&mut self, scene_key: &str, group_id: &str) {
        if self.group_exists(group_id) {
            self.scene_group_assignments
                .insert(scene_key.to_string(), group_id.to_string());
        }
    }

    /// Remove explicit group override so a scene falls back to its natural default group.
    pub fn clear_scene_group_override(&mut self, scene_key: &str) {
        self.scene_group_assignments.remove(scene_key);
    }

    /// Override a scene's display name in Scene List.
    pub fn rename_scene(&mut self, scene_key: &str, new_name: &str) -> bool {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return false;
        }
        self.scene_name_overrides
            .insert(scene_key.to_string(), trimmed.to_string());
        true
    }
}

/// One indexed scene discovered in the engine workspace or project.
#[derive(Clone, Debug)]
pub struct SceneIndexEntry {
    pub stem: String,
    pub display_name_en: String,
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

    pub fn display_label(&self) -> String {
        if self.is_builtin {
            lab_entry_label(&self.display_name_en).to_string()
        } else {
            self.display_name_en.clone()
        }
    }

    pub fn display_label_with_config(&self, groups: &SceneGroupsConfig) -> String {
        if let Some(ov) = groups.scene_name_overrides.get(&self.scene_key()) {
            if !ov.trim().is_empty() {
                return ov.clone();
            }
        }
        self.display_label()
    }
}

/// Action deferred behind the Unsaved Changes Confirmation Modal.
#[derive(Clone, Debug)]
pub enum PendingSceneTransition {
    OpenNewSceneDialog,
    OpenPath(PathBuf),
    OpenUri(String),
    LoadPreset(String),
    CloseScene,
    CloseOpenScene { id: u64, name: String },
    RevertScene,
}

/// Actions emitted by `Scene List`, `Outliner` scene cards, and scene lifecycle modals to `EditorShell`.
#[derive(Default)]
pub struct SceneListActions {
    /// `(scene_name, template, optional_save_path, target_group_id)`
    pub create_new_scene: Option<(String, NewSceneTemplate, Option<PathBuf>, String)>,
    pub open_scene_path: Option<PathBuf>,
    pub open_scene_uri: Option<String>,
    pub load_preset: Option<String>,
    /// When `false` (default), opening a scene keeps currently open scenes alive (multi-open!).
    /// When `true`, replaces the active scene slot directly.
    pub open_scene_replace: bool,
    /// Switch active scene to an already-open scene slot ID.
    pub switch_open_scene: Option<u64>,
    /// Close a specific open scene slot by ID.
    pub close_open_scene: Option<u64>,
    /// Save a specific open scene slot by ID (used when confirming Save & Close on a dirty slot).
    pub save_open_scene: Option<u64>,
    /// Close all open scenes EXCEPT the given slot ID.
    pub close_other_open_scenes: Option<u64>,
    pub save_current_scene: bool,
    pub save_scene_as_ron: Option<PathBuf>,
    pub close_current_scene: bool,
    pub revert_current_scene: bool,
    pub open_doc_rel: Option<String>,
    pub set_startup_scene_uri: Option<String>,
    /// Propagate inline scene rename from Scene List to open scenes / custom scene files on disk.
    pub rename_scene_entry: Option<(SceneIndexEntry, String)>,
    pub status_message: Option<String>,
}

/// Persistent UI state for the dockable `Scene List` panel & scene lifecycle modals.
pub struct SceneListUiState {
    pub entries: Vec<SceneIndexEntry>,
    pub search: String,
    pub group_filter: Option<String>,
    pub dirty_rescan: bool,
    last_project_root: Option<PathBuf>,
    pub recent_scenes: Vec<PathBuf>,

    // Custom groups & inline rename state
    pub groups: SceneGroupsConfig,
    groups_loaded_root: Option<PathBuf>,
    groups_loaded: bool,
    pub collapsed_groups: HashSet<String>,
    pub renaming_group: Option<(String, String)>,
    renaming_group_just_started: bool,
    pub renaming_scene: Option<(String, String)>,
    renaming_scene_just_started: bool,
    pub dragging_scene_key: Option<String>,
    pub selected_scene_key: Option<String>,

    // New Scene modal
    pub new_modal_open: bool,
    pub new_scene_name: String,
    pub new_scene_subfolder: String,
    pub new_scene_template: NewSceneTemplate,
    pub new_scene_save_now: bool,
    pub new_scene_target_group: String,

    // Unsaved changes guard modal
    pub pending_confirm: Option<PendingSceneTransition>,

    // Duplicate & Delete modals
    pub duplicate_source: Option<SceneIndexEntry>,
    pub duplicate_name: String,
    pub pending_delete: Option<SceneIndexEntry>,
}

impl Default for SceneListUiState {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            search: String::new(),
            group_filter: None,
            dirty_rescan: true,
            last_project_root: None,
            recent_scenes: Vec::new(),
            groups: SceneGroupsConfig::default(),
            groups_loaded_root: None,
            groups_loaded: false,
            collapsed_groups: HashSet::new(),
            renaming_group: None,
            renaming_group_just_started: false,
            renaming_scene: None,
            renaming_scene_just_started: false,
            dragging_scene_key: None,
            selected_scene_key: None,
            new_modal_open: false,
            new_scene_name: "MyLevel".to_string(),
            new_scene_subfolder: String::new(),
            new_scene_template: NewSceneTemplate::BasicLitStage,
            new_scene_save_now: true,
            new_scene_target_group: GROUP_ID_DEFAULT.to_string(),
            pending_confirm: None,
            duplicate_source: None,
            duplicate_name: String::new(),
            pending_delete: None,
        }
    }
}

impl SceneListUiState {
    pub fn record_recent(&mut self, path: &Path) {
        let norm = path.to_path_buf();
        self.recent_scenes.retain(|p| p != &norm);
        self.recent_scenes.insert(0, norm);
        self.recent_scenes.truncate(10);
    }

    pub fn open_new_scene_dialog(&mut self) {
        self.open_new_scene_dialog_for_group(GROUP_ID_DEFAULT, NewSceneTemplate::BasicLitStage);
    }

    pub fn open_new_scene_dialog_for_group(
        &mut self,
        group_id: &str,
        template: NewSceneTemplate,
    ) {
        let base = if group_id == GROUP_ID_WHITEBOX {
            "WhiteboxLevel"
        } else {
            "NewLevel"
        };
        self.new_scene_name = self.suggest_unique_scene_name(base);
        self.new_scene_template = template;
        self.new_scene_target_group = if self.groups.group_exists(group_id) {
            group_id.to_string()
        } else {
            GROUP_ID_DEFAULT.to_string()
        };
        self.new_modal_open = true;
    }

    pub fn begin_group_rename(&mut self, group_id: String, current_name: String) {
        self.renaming_scene = None;
        self.renaming_group = Some((group_id, current_name));
        self.renaming_group_just_started = true;
    }

    pub fn begin_scene_rename(&mut self, scene_key: String, current_name: String) {
        self.renaming_group = None;
        self.selected_scene_key = Some(scene_key.clone());
        self.renaming_scene = Some((scene_key, current_name));
        self.renaming_scene_just_started = true;
    }

    fn suggest_unique_scene_name(&self, base: &str) -> String {
        let exists = |cand: &str| {
            let low = cand.to_ascii_lowercase();
            self.entries
                .iter()
                .any(|e| e.stem.eq_ignore_ascii_case(&low))
        };
        if !exists(base) {
            return base.to_string();
        }
        for i in 1..=999 {
            let cand = format!("{base}_{i:02}");
            if !exists(&cand) {
                return cand;
            }
        }
        base.to_string()
    }

    /// Ensure the scene catalog & custom group configuration match the current project root on disk.
    pub fn ensure_scanned(&mut self, host: &EngineHost) {
        let root = host.project.vfs.project_root().map(Path::to_path_buf);
        if !self.groups_loaded || self.groups_loaded_root != root {
            self.groups = SceneGroupsConfig::load(root.as_deref());
            self.groups_loaded_root = root.clone();
            self.groups_loaded = true;
        }
        if !self.dirty_rescan && self.last_project_root == root && !self.entries.is_empty() {
            return;
        }
        self.last_project_root = root.clone();
        self.dirty_rescan = false;
        self.entries = scan_engine_scenes(root.as_deref(), &host.project.manifest.paths.scenes);
    }

    /// Persist custom groups & overrides to `<project_root>/.splax/scene_groups.json`.
    pub fn save_groups(&self, project_root: Option<&Path>) {
        self.groups.save(project_root);
    }

    /// Look up any user display-name override for a given URI or scene path.
    pub fn display_name_override_for_uri(&self, uri: &str) -> Option<&str> {
        let norm = uri.replace('\\', "/").to_ascii_lowercase();
        self.groups
            .scene_name_overrides
            .get(&norm)
            .map(String::as_str)
            .filter(|s| !s.trim().is_empty())
    }
}

pub(crate) fn sanitize_scene_file_stem(raw: &str) -> String {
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
        } else if p.is_file() {
            let Ok(rel) = p.strip_prefix(root) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            let low = rel_str.to_ascii_lowercase();
            let is_scene = !low.ends_with(".prefab.ron")
                && !low.ends_with(".prefab.json")
                && !low.ends_with(".vfx.ron")
                && !low.ends_with(".seq.ron")
                && !low.ends_with(".input.ron")
                && !low.ends_with(".rgraph.ron")
                && !low.ends_with(".preset.ron")
                && !low.ends_with(".light.ron")
                && (low.ends_with(".scene.ron")
                    || low.ends_with(".ron")
                    || low.ends_with(".json"));
            if is_scene {
                let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                out.push((rel_str, p, sz));
            }
        }
    }
}

/// Scan all built-in + project scenes and map them into categorized `SceneIndexEntry` records.
pub fn scan_engine_scenes(project_root: Option<&Path>, scenes_rel_dir: &str) -> Vec<SceneIndexEntry> {
    // 1. Build lookup table from `MODULE_LAB_GROUPS` (all built-in scenes & presets)
    let mut builtin_meta: HashMap<String, (&'static str, SceneCategory, Option<&'static str>)> =
        HashMap::new();
    for &(group, items) in MODULE_LAB_GROUPS {
        let cat = SceneCategory::from_lab_group(group);
        for &(en_label, target) in items {
            let (stem, preset_opt) = match target {
                LabTarget::Preset(id) => (id.to_string(), Some(id)),
                LabTarget::SceneUri(uri) => {
                    let s = Path::new(uri.trim_start_matches("res://"))
                        .file_stem()
                        .and_then(|x| x.to_str())
                        .unwrap_or("")
                        .to_string();
                    (s, None)
                }
            };
            if !stem.is_empty() {
                builtin_meta.insert(stem.to_ascii_lowercase(), (en_label, cat, preset_opt));
            }
        }
    }

    let mut entries: Vec<SceneIndexEntry> = Vec::new();
    let mut seen_stems: HashMap<String, usize> = HashMap::new();

    // 2. Scan `<project_root>/<scenes_rel_dir>` recursively for actual `.ron` / `.json` scene files
    if let Some(root) = project_root {
        let scenes_dir = root.join(scenes_rel_dir.trim_matches('/'));
        let mut found = Vec::new();
        if scenes_dir.is_dir() {
            scan_scene_files_recursive(root, &scenes_dir, &mut found);
        }
        found.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));

        for (rel_path, abs_path, size_bytes) in found {
            let stem = abs_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("scene")
                .to_string();
            let low_stem = stem.to_ascii_lowercase();
            let ext = abs_path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let format_badge = if ext == "json" { "JSON" } else { "RON" };

            let (display_name_en, category, is_builtin, preset_id) =
                if let Some(&(en_label, cat, preset)) = builtin_meta.get(&low_stem) {
                    (en_label.to_string(), cat, true, preset)
                } else {
                    (stem.clone(), SceneCategory::ProjectCustom, false, None)
                };

            let doc_cand = format!("Contents/scenes/{stem}.md");
            let doc_rel_path = root.join(&doc_cand).is_file().then_some(doc_cand);
            let res_uri = format!("res://{rel_path}");

            seen_stems.insert(low_stem, entries.len());
            entries.push(SceneIndexEntry {
                stem,
                display_name_en,
                rel_path,
                res_uri,
                abs_path: Some(abs_path),
                category,
                is_builtin,
                preset_id,
                doc_rel_path,
                size_bytes,
                format_badge,
            });
        }
    }

    // 3. Ensure built-in Lab presets still appear even when opened on a brand-new external project without `scenes/*.ron`
    for &(group, items) in MODULE_LAB_GROUPS {
        let cat = SceneCategory::from_lab_group(group);
        for &(en_label, target) in items {
            let (stem, preset_opt, res_uri) = match target {
                LabTarget::Preset(id) => (id.to_string(), Some(id), format!("preset://{id}")),
                LabTarget::SceneUri(uri) => {
                    let s = Path::new(uri.trim_start_matches("res://"))
                        .file_stem()
                        .and_then(|x| x.to_str())
                        .unwrap_or("")
                        .to_string();
                    (s, None, uri.to_string())
                }
            };
            let low = stem.to_ascii_lowercase();
            if seen_stems.contains_key(&low) || preset_opt.is_none() {
                continue;
            }
            let doc_cand = format!("Contents/scenes/{stem}.md");
            let doc_rel_path =
                project_root.and_then(|r| r.join(&doc_cand).is_file().then_some(doc_cand));
            seen_stems.insert(low, entries.len());
            entries.push(SceneIndexEntry {
                stem: stem.clone(),
                display_name_en: en_label.to_string(),
                rel_path: format!("preset://{stem}"),
                res_uri,
                abs_path: None,
                category: cat,
                is_builtin: true,
                preset_id: preset_opt,
                doc_rel_path,
                size_bytes: 0,
                format_badge: "PRESET",
            });
        }
    }

    entries.sort_by(|a, b| {
        a.category
            .cmp(&b.category)
            .then_with(|| {
                a.display_name_en
                    .to_ascii_lowercase()
                    .cmp(&b.display_name_en.to_ascii_lowercase())
            })
    });
    entries
}

fn format_bytes_short(bytes: u64) -> String {
    if bytes == 0 {
        return String::new();
    }
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn dispatch_open_scene_entry(
    entry: &SceneIndexEntry,
    replace_current: bool,
    actions: &mut SceneListActions,
) {
    actions.open_scene_replace = replace_current;
    if let Some(ref abs) = entry.abs_path {
        actions.open_scene_path = Some(abs.clone());
    } else if let Some(preset) = entry.preset_id {
        actions.load_preset = Some(preset.to_string());
    } else {
        actions.open_scene_uri = Some(entry.res_uri.clone());
    }
}

/// Draw the dockable `Scene List` panel with custom groups (`default`, `白盒关卡`, user groups),
/// synchronized multi-open status indicators, drag-to-group, and double-click inline rename.
#[allow(clippy::too_many_arguments)]
pub fn draw_scene_list_panel(
    ui: &mut Ui,
    host: &EngineHost,
    state: &mut SceneListUiState,
    open_scenes: &[OpenSceneSummary],
    actions: &mut SceneListActions,
) {
    state.ensure_scanned(host);
    // Keep standard arrow cursor on Scene List labels/rows (TextEdit search & inline rename boxes still use I-beam)
    ui.style_mut().interaction.selectable_labels = false;
    let is_playing = host.mode.is_playing();
    let project_root = host.project.vfs.project_root().map(Path::to_path_buf);

    // ── 1. Compact Scene List Action Toolbar (Active Scene Status Card now lives in Outliner!) ──
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui
            .add_enabled(
                !is_playing,
                egui::Button::new(t("scene_list.new_btn") /* + New */).small(),
            )
            .clicked()
        {
            state.open_new_scene_dialog();
        }
        if ui
            .add_enabled(
                !is_playing,
                egui::Button::new(t("scene_list.open_btn") /* Open... */).small(),
            )
            .clicked()
        {
            let mut dlg = rfd::FileDialog::new()
                .add_filter(t("menu.ron_scene") /* RON Scene */, &["ron", "json"]);
            if let Some(ref root) = project_root {
                let sdir = root.join(&host.project.manifest.paths.scenes);
                if sdir.is_dir() {
                    dlg = dlg.set_directory(sdir);
                }
            }
            if let Some(p) = dlg.pick_file() {
                actions.open_scene_replace = false;
                actions.open_scene_path = Some(p);
            }
        }
        if ui
            .add(egui::Button::new(t("scene_list.group.new_btn") /* + Group */).small())
            .on_hover_text(t("scene_list.group.new_tooltip") /* Create a new custom scene group */)
            .clicked()
        {
            let base = t("scene_list.group.default_new_name") /* Custom Group */.to_string();
            let created = state.groups.create_custom_group(&base);
            state.save_groups(project_root.as_deref());
            state.group_filter = None;
            state.collapsed_groups.remove(&created.id);
            state.begin_group_rename(created.id, created.name);
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icons::small_icon_button(ui, IconKind::Reset, theme::TEXT_SECONDARY, 20.0)
                .on_hover_text(t("scene_list.refresh_btn") /* Rescan scenes index */)
                .clicked()
            {
                state.dirty_rescan = true;
            }
            if !open_scenes.is_empty() {
                let open_pill = tf(
                    "scene_list.open_count_pill",
                    &[("count", &open_scenes.len())],
                ) /* {count} Open */;
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(46, 134, 248, 36))
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(egui::Margin::symmetric(5, 1))
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(open_pill)
                                    .size(10.0)
                                    .strong()
                                    .color(theme::ACCENT_BLUE),
                            )
                            .selectable(false),
                        );
                    });
            }
        });
    });

    ui.add_space(4.0);

    // ── 2. Search Bar ──
    ui.horizontal(|ui| {
        icons::draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        let clear_w = if state.search.is_empty() { 0.0 } else { 20.0 };
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width((ui.available_width() - 24.0 - clear_w).max(60.0))
                .hint_text(t("scene_list.search_hint") /* Search scenes by name or category... */),
        );
        if !state.search.is_empty() && ui.small_button("×").clicked() {
            state.search.clear();
        }
    });

    let all_groups = state.groups.all_groups();
    state.group_filter = None;

    ui.add_space(2.0);
    ui.separator();

    // ── 3. Grouped Scrollable Scene Index ──
    let needle = state.search.trim().to_ascii_lowercase();
    let mut deferred_delete_group: Option<String> = None;
    let mut deferred_move_scene: Option<(String, String)> = None;
    let mut deferred_clear_group: Option<String> = None;
    let mut deferred_new_group = false;
    let mut deferred_new_scene_in_group: Option<(String, NewSceneTemplate)> = None;
    let mut deferred_commit_group_rename: Option<(String, String)> = None;
    let mut deferred_cancel_group_rename = false;
    let mut deferred_commit_scene_rename: Option<(SceneIndexEntry, String)> = None;
    let mut deferred_cancel_scene_rename = false;

    let open_emerald = Color32::from_rgb(58, 204, 146);

    egui::ScrollArea::vertical()
        .id_salt("splax_scene_list_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut total_groups_shown = 0usize;
            for grp in &all_groups {
                if let Some(ref filter_gid) = state.group_filter {
                    if filter_gid != &grp.id {
                        continue;
                    }
                }
                let grp_name_matches =
                    !needle.is_empty() && grp.name.to_ascii_lowercase().contains(&needle);
                let matching: Vec<SceneIndexEntry> = state
                    .entries
                    .iter()
                    .filter(|e| state.groups.resolve_group_id(e) == grp.id)
                    .filter(|e| {
                        if needle.is_empty() || grp_name_matches {
                            return true;
                        }
                        let disp = e.display_label_with_config(&state.groups);
                        disp.to_ascii_lowercase().contains(&needle)
                            || e.display_name_en.to_ascii_lowercase().contains(&needle)
                            || e.stem.to_ascii_lowercase().contains(&needle)
                            || e.rel_path.to_ascii_lowercase().contains(&needle)
                    })
                    .cloned()
                    .collect();

                if matching.is_empty()
                    && (!grp.always_show_when_empty || (!needle.is_empty() && !grp_name_matches))
                {
                    continue;
                }
                total_groups_shown += 1;

                let is_collapsed = state.collapsed_groups.contains(&grp.id);
                let is_renaming_this_group = state
                    .renaming_group
                    .as_ref()
                    .map(|(id, _)| id == &grp.id)
                    .unwrap_or(false);

                // ── Custom Group Header Row (Supports Double-Click Rename + Drag-Drop Target) ──
                let hdr_w = (ui.available_width() - SCROLLBAR_RIGHT_GUTTER).max(150.0);
                let (hdr_rect, hdr_resp) =
                    ui.allocate_exact_size(vec2(hdr_w, 24.0), Sense::click());
                let ptr_pos = ui.input(|i| i.pointer.hover_pos());
                let hdr_hovered = hdr_resp.hovered() || ui.rect_contains_pointer(hdr_rect);
                let drag_drop_hover = state.dragging_scene_key.is_some() && hdr_hovered;

                let hdr_bg = if drag_drop_hover {
                    Color32::from_rgba_unmultiplied(45, 127, 249, 55)
                } else if hdr_hovered {
                    theme::BG_HOVER
                } else {
                    Color32::from_rgba_unmultiplied(255, 255, 255, 5)
                };
                ui.painter()
                    .rect_filled(hdr_rect, CornerRadius::same(3), hdr_bg);
                if drag_drop_hover {
                    ui.painter().rect_stroke(
                        hdr_rect,
                        CornerRadius::same(3),
                        Stroke::new(1.2, theme::ACCENT_BLUE),
                        egui::StrokeKind::Inside,
                    );
                    if ui.input(|i| i.pointer.any_released()) {
                        if let Some(drag_key) = state.dragging_scene_key.take() {
                            deferred_move_scene = Some((drag_key, grp.id.clone()));
                        }
                    }
                }

                // Chevron foldout triangle hit zone
                let chevron_rect = egui::Rect::from_min_size(
                    pos2(hdr_rect.left() + 4.0, hdr_rect.top() + 3.0),
                    vec2(16.0, 18.0),
                );
                let chevron_hovered = ptr_pos
                    .map(|p| chevron_rect.contains(p))
                    .unwrap_or(false);
                icons::paint_icon(
                    ui.painter(),
                    egui::Rect::from_center_size(chevron_rect.center(), vec2(9.0, 9.0)),
                    if is_collapsed {
                        IconKind::TriangleRight
                    } else {
                        IconKind::TriangleDown
                    },
                    if chevron_hovered || hdr_hovered {
                        Color32::WHITE
                    } else {
                        grp.accent
                    },
                );

                // Right-side micro action buttons (+ New scene in group / × Delete custom group)
                let mut right_reserved = 6.0_f32;
                let mut del_btn_rect: Option<egui::Rect> = None;
                let mut add_btn_rect: Option<egui::Rect> = None;
                if !is_renaming_this_group && hdr_hovered && !drag_drop_hover {
                    if grp.deletable {
                        let r = egui::Rect::from_center_size(
                            pos2(hdr_rect.right() - 12.0, hdr_rect.center().y),
                            vec2(16.0, 16.0),
                        );
                        del_btn_rect = Some(r);
                        right_reserved += 18.0;
                    }
                    if matches!(
                        grp.kind,
                        SceneGroupKind::Default | SceneGroupKind::Whitebox | SceneGroupKind::Custom
                    ) && !is_playing
                    {
                        let r = egui::Rect::from_center_size(
                            pos2(hdr_rect.right() - right_reserved - 8.0, hdr_rect.center().y),
                            vec2(16.0, 16.0),
                        );
                        add_btn_rect = Some(r);
                        right_reserved += 18.0;
                    }
                }

                if let Some(r) = del_btn_rect {
                    let hov = ptr_pos.map(|p| r.contains(p)).unwrap_or(false);
                    if hov {
                        ui.painter().rect_filled(
                            r,
                            CornerRadius::same(3),
                            Color32::from_rgba_unmultiplied(220, 72, 72, 60),
                        );
                    }
                    ui.painter().text(
                        r.center(),
                        egui::Align2::CENTER_CENTER,
                        "×",
                        egui::FontId::proportional(13.0),
                        if hov {
                            theme::ERROR_RED
                        } else {
                            theme::TEXT_MUTED
                        },
                    );
                }
                if let Some(r) = add_btn_rect {
                    let hov = ptr_pos.map(|p| r.contains(p)).unwrap_or(false);
                    if hov {
                        ui.painter()
                            .rect_filled(r, CornerRadius::same(3), theme::ACCENT_BLUE_DIM);
                    }
                    ui.painter().text(
                        r.center(),
                        egui::Align2::CENTER_CENTER,
                        "+",
                        egui::FontId::proportional(13.0),
                        if hov {
                            Color32::WHITE
                        } else {
                            theme::TEXT_MUTED
                        },
                    );
                }

                // Group title OR inline rename TextEdit
                let title_rect = egui::Rect::from_min_max(
                    pos2(chevron_rect.right() + 3.0, hdr_rect.top() + 2.0),
                    pos2((hdr_rect.right() - right_reserved).max(chevron_rect.right() + 40.0), hdr_rect.bottom() - 2.0),
                );
                if is_renaming_this_group {
                    if let Some((ref gid, ref mut edit_buf)) = state.renaming_group {
                        let gid_clone = gid.clone();
                        let mut edit_ui = ui.new_child(
                            egui::UiBuilder::new()
                                .max_rect(title_rect)
                                .layout(egui::Layout::left_to_right(egui::Align::Center)),
                        );
                        let resp = edit_ui.add(
                            egui::TextEdit::singleline(edit_buf)
                                .id(egui::Id::new(("scene_group_rename_edit", &gid_clone)))
                                .desired_width(title_rect.width().max(60.0))
                                .font(egui::FontId::proportional(11.5)),
                        );
                        if state.renaming_group_just_started {
                            resp.request_focus();
                            if let Some(mut st) = egui::TextEdit::load_state(ui.ctx(), resp.id) {
                                let len = edit_buf.chars().count();
                                st.cursor.set_char_range(Some(egui::text::CCursorRange::two(
                                    egui::text::CCursor::new(0),
                                    egui::text::CCursor::new(len),
                                )));
                                st.store(ui.ctx(), resp.id);
                            }
                            state.renaming_group_just_started = false;
                        }
                        let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                        let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                        if esc {
                            deferred_cancel_group_rename = true;
                        } else if enter || resp.lost_focus() {
                            deferred_commit_group_rename = Some((gid_clone, edit_buf.clone()));
                        }
                    }
                } else {
                    let title_text = if drag_drop_hover {
                        format!(
                            "{} — {}",
                            grp.name,
                            t("scene_list.group.drop_here") /* Drop to move into this group */
                        )
                    } else {
                        format!("{} ({})", grp.name, matching.len())
                    };
                    let galley = ui.painter().layout_no_wrap(
                        title_text,
                        egui::FontId::proportional(11.5),
                        if drag_drop_hover {
                            Color32::WHITE
                        } else {
                            grp.accent
                        },
                    );
                    ui.painter().with_clip_rect(title_rect).galley(
                        pos2(title_rect.left(), title_rect.center().y - galley.size().y * 0.5),
                        galley,
                        grp.accent,
                    );

                    // Group header clicks:
                    // - Double-click title -> inline rename group
                    // - Click micro `×` -> delete group
                    // - Click micro `+` -> create scene in group
                    // - Single-click chevron (or header outside micro buttons) -> toggle collapse
                    if hdr_resp.double_clicked() {
                        let click_pos = hdr_resp.interact_pointer_pos().or(ptr_pos);
                        let on_micro = click_pos
                            .map(|p| {
                                chevron_rect.contains(p)
                                    || del_btn_rect.map(|r| r.contains(p)).unwrap_or(false)
                                    || add_btn_rect.map(|r| r.contains(p)).unwrap_or(false)
                            })
                            .unwrap_or(false);
                        if !on_micro {
                            // Restore expanded state if first click toggled it
                            state.begin_group_rename(grp.id.clone(), grp.name.clone());
                        }
                    } else if hdr_resp.clicked() {
                        let click_pos = hdr_resp.interact_pointer_pos().or(ptr_pos);
                        if click_pos
                            .and_then(|p| del_btn_rect.map(|r| r.contains(p)))
                            .unwrap_or(false)
                        {
                            deferred_delete_group = Some(grp.id.clone());
                        } else if click_pos
                            .and_then(|p| add_btn_rect.map(|r| r.contains(p)))
                            .unwrap_or(false)
                        {
                            let tpl = if grp.kind == SceneGroupKind::Whitebox {
                                NewSceneTemplate::WhiteboxLevel
                            } else {
                                NewSceneTemplate::BasicLitStage
                            };
                            deferred_new_scene_in_group = Some((grp.id.clone(), tpl));
                        } else if click_pos.map(|p| chevron_rect.contains(p)).unwrap_or(false) {
                            if is_collapsed {
                                state.collapsed_groups.remove(&grp.id);
                            } else {
                                state.collapsed_groups.insert(grp.id.clone());
                            }
                        }
                    }
                }

                // Group header tooltip + right-click context menu
                let hdr_resp = if let Some(r) = del_btn_rect.filter(|r| ptr_pos.map(|p| r.contains(p)).unwrap_or(false)) {
                    let _ = r;
                    hdr_resp.on_hover_text(t("scene_list.group.delete_short") /* Delete Group */)
                } else if add_btn_rect
                    .filter(|r| ptr_pos.map(|p| r.contains(p)).unwrap_or(false))
                    .is_some()
                {
                    hdr_resp.on_hover_text(
                        t("scene_list.group.new_scene_in") /* + New Scene in Group */,
                    )
                } else {
                    hdr_resp.on_hover_text(
                        t("scene_list.group.double_click_rename_hint") /* Double-click to rename group */,
                    )
                };
                hdr_resp.context_menu(|ui| {
                    ui.label(egui::RichText::new(&grp.name).strong().color(grp.accent));
                    ui.separator();
                    if ui
                        .button(t("scene_list.group.rename") /* Rename Group */)
                        .clicked()
                    {
                        state.begin_group_rename(grp.id.clone(), grp.name.clone());
                        ui.close_menu();
                    }
                    if !is_playing
                        && ui
                            .button(t("scene_list.group.new_scene_in") /* + New Scene in Group */)
                            .clicked()
                    {
                        let tpl = if grp.kind == SceneGroupKind::Whitebox {
                            NewSceneTemplate::WhiteboxLevel
                        } else {
                            NewSceneTemplate::BasicLitStage
                        };
                        deferred_new_scene_in_group = Some((grp.id.clone(), tpl));
                        ui.close_menu();
                    }
                    if ui
                        .button(t("scene_list.group.new_tooltip") /* Create a new custom scene group */)
                        .clicked()
                    {
                        deferred_new_group = true;
                        ui.close_menu();
                    }
                    if grp.deletable {
                        ui.separator();
                        if ui
                            .button(
                                egui::RichText::new(
                                    t("scene_list.group.delete") /* Delete Group (Move Scenes to default) */,
                                )
                                .color(theme::ERROR_RED),
                            )
                            .clicked()
                        {
                            deferred_delete_group = Some(grp.id.clone());
                            ui.close_menu();
                        }
                    }
                });

                // ── Group Body (Scenes OR Empty Drop-Zone) ──
                if !is_collapsed {
                    ui.indent(egui::Id::new(("scene_list_grp_body", &grp.id)), |ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;

                        if matching.is_empty() {
                            let avail_w = (ui.available_width() - SCROLLBAR_RIGHT_GUTTER).max(140.0);
                            let box_h = if grp.kind == SceneGroupKind::Whitebox {
                                46.0
                            } else {
                                28.0
                            };
                            let (empty_rect, empty_resp) =
                                ui.allocate_exact_size(vec2(avail_w, box_h), Sense::hover());
                            let empty_drop = state.dragging_scene_key.is_some()
                                && (empty_resp.hovered() || ui.rect_contains_pointer(empty_rect));
                            ui.painter().rect_filled(
                                empty_rect,
                                CornerRadius::same(3),
                                if empty_drop {
                                    Color32::from_rgba_unmultiplied(45, 127, 249, 44)
                                } else {
                                    Color32::from_rgba_unmultiplied(255, 255, 255, 4)
                                },
                            );
                            ui.painter().rect_stroke(
                                empty_rect,
                                CornerRadius::same(3),
                                Stroke::new(
                                    1.0,
                                    if empty_drop {
                                        theme::ACCENT_BLUE
                                    } else {
                                        theme::BORDER_SUBTLE
                                    },
                                ),
                                egui::StrokeKind::Inside,
                            );
                            if empty_drop && ui.input(|i| i.pointer.any_released()) {
                                if let Some(drag_key) = state.dragging_scene_key.take() {
                                    deferred_move_scene = Some((drag_key, grp.id.clone()));
                                }
                            }
                            let mut empty_ui = ui.new_child(
                                egui::UiBuilder::new()
                                    .max_rect(empty_rect.shrink2(vec2(8.0, 3.0)))
                                    .layout(egui::Layout::top_down(egui::Align::LEFT)),
                            );
                            empty_ui.add(
                                egui::Label::new(
                                    egui::RichText::new(if empty_drop {
                                        t("scene_list.group.drop_here") /* Drop to move into this group */
                                    } else {
                                        t("scene_list.group.empty_hint") /* No scenes yet — drag scenes here or right-click to move */
                                    })
                                    .size(10.5)
                                    .color(if empty_drop {
                                        Color32::WHITE
                                    } else {
                                        theme::TEXT_MUTED
                                    }),
                                )
                                .selectable(false),
                            );
                            if grp.kind == SceneGroupKind::Whitebox && !is_playing {
                                if empty_ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(
                                                t("scene_list.group.new_whitebox_scene") /* + New Whitebox Level */,
                                            )
                                            .size(10.5)
                                            .color(grp.accent),
                                        )
                                        .small(),
                                    )
                                    .clicked()
                                {
                                    deferred_new_scene_in_group =
                                        Some((grp.id.clone(), NewSceneTemplate::WhiteboxLevel));
                                }
                            }
                            return;
                        }

                        for entry in &matching {
                            let scene_key = entry.scene_key();
                            let open_slot = open_scenes.iter().find(|s| s.matches_entry(entry));
                            let is_active = open_slot.map(|s| s.is_active).unwrap_or(false);
                            let is_open_bg = open_slot.map(|s| !s.is_active).unwrap_or(false);
                            let is_dirty = open_slot.map(|s| s.dirty).unwrap_or(false);
                            let is_selected = state.selected_scene_key.as_deref() == Some(scene_key.as_str());
                            let is_renaming_this_scene = state
                                .renaming_scene
                                .as_ref()
                                .map(|(k, _)| k == &scene_key)
                                .unwrap_or(false);

                            // Leave dedicated right gutter so right-aligned Close box / badges never overlap the scrollbar
                            let avail_w = (ui.available_width() - SCROLLBAR_RIGHT_GUTTER).max(140.0);
                            let (row_rect, row_resp) = ui.allocate_exact_size(
                                vec2(avail_w, 24.0),
                                Sense::click_and_drag(),
                            );
                            let ptr = ui.input(|i| i.pointer.hover_pos());
                            let row_hovered = row_resp.hovered();

                            let bg = if is_active {
                                theme::ACCENT_BLUE_DIM
                            } else if is_open_bg {
                                if row_hovered || is_selected {
                                    Color32::from_rgba_unmultiplied(58, 204, 146, 42)
                                } else {
                                    Color32::from_rgba_unmultiplied(58, 204, 146, 22)
                                }
                            } else if is_selected {
                                Color32::from_rgba_unmultiplied(64, 132, 232, 46)
                            } else if row_hovered {
                                theme::BG_HOVER
                            } else {
                                Color32::TRANSPARENT
                            };
                            if bg != Color32::TRANSPARENT {
                                ui.painter()
                                    .rect_filled(row_rect, CornerRadius::same(3), bg);
                            }
                            if is_selected {
                                ui.painter().rect_stroke(
                                    row_rect,
                                    CornerRadius::same(3),
                                    Stroke::new(1.0_f32, theme::ACCENT_BLUE.gamma_multiply(0.8)),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            if is_active {
                                ui.painter().rect_filled(
                                    egui::Rect::from_min_max(
                                        row_rect.min,
                                        pos2(row_rect.left() + 2.5, row_rect.bottom()),
                                    ),
                                    CornerRadius::ZERO,
                                    theme::ACCENT_BLUE,
                                );
                            } else if is_open_bg {
                                ui.painter().rect_filled(
                                    egui::Rect::from_min_max(
                                        row_rect.min,
                                        pos2(row_rect.left() + 2.5, row_rect.bottom()),
                                    ),
                                    CornerRadius::ZERO,
                                    open_emerald,
                                );
                            }

                            let cy = row_rect.center().y;
                            let icon_rect = egui::Rect::from_center_size(
                                pos2(row_rect.left() + 14.0, cy),
                                vec2(12.5, 12.5),
                            );
                            icons::paint_icon(
                                ui.painter(),
                                icon_rect,
                                IconKind::Scene,
                                if is_active {
                                    theme::ACCENT_BLUE
                                } else if is_open_bg {
                                    open_emerald
                                } else {
                                    grp.accent
                                },
                            );

                            let display_name = entry.display_label_with_config(&state.groups);

                            if is_renaming_this_scene {
                                if let Some((_, ref mut edit_buf)) = state.renaming_scene {
                                    let edit_rect = egui::Rect::from_min_max(
                                        pos2(icon_rect.right() + 5.0, row_rect.top() + 2.0),
                                        pos2(row_rect.right() - 4.0, row_rect.bottom() - 2.0),
                                    );
                                    let mut edit_ui = ui.new_child(
                                        egui::UiBuilder::new()
                                            .max_rect(edit_rect)
                                            .layout(egui::Layout::left_to_right(egui::Align::Center)),
                                    );
                                    let resp = edit_ui.add(
                                        egui::TextEdit::singleline(edit_buf)
                                            .id(egui::Id::new(("scene_row_rename_edit", &scene_key)))
                                            .desired_width(edit_rect.width().max(60.0))
                                            .font(egui::FontId::proportional(12.0)),
                                    );
                                    if state.renaming_scene_just_started {
                                        resp.request_focus();
                                        if let Some(mut st) =
                                            egui::TextEdit::load_state(ui.ctx(), resp.id)
                                        {
                                            let len = edit_buf.chars().count();
                                            st.cursor.set_char_range(Some(
                                                egui::text::CCursorRange::two(
                                                    egui::text::CCursor::new(0),
                                                    egui::text::CCursor::new(len),
                                                ),
                                            ));
                                            st.store(ui.ctx(), resp.id);
                                        }
                                        state.renaming_scene_just_started = false;
                                    }
                                    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                                    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                                    if esc {
                                        deferred_cancel_scene_rename = true;
                                    } else if enter || resp.lost_focus() {
                                        deferred_commit_scene_rename =
                                            Some((entry.clone(), edit_buf.clone()));
                                    }
                                }
                            } else {
                                // Right-to-left sub-rects painted directly (ZERO click stealing from context_menu!)
                                let mut right_cursor = row_rect.right() - 4.0;
                                let mut close_btn_rect: Option<egui::Rect> = None;
                                let mut doc_btn_rect: Option<egui::Rect> = None;

                                if let Some(_slot) = open_slot {
                                    // Prominent small framed square box (`×`) for closing open scenes
                                    let crect = egui::Rect::from_center_size(
                                        pos2(right_cursor - 9.0, cy),
                                        vec2(18.0, 18.0),
                                    );
                                    let chov = !is_playing
                                        && row_hovered
                                        && ptr.map_or(false, |p| crect.contains(p));
                                    let (cfill, cborder, cfg) = if is_playing {
                                        (
                                            Color32::from_rgba_unmultiplied(36, 40, 50, 110),
                                            theme::BORDER_SUBTLE,
                                            theme::TEXT_MUTED,
                                        )
                                    } else if chov {
                                        (
                                            Color32::from_rgba_unmultiplied(212, 68, 68, 92),
                                            theme::ERROR_RED,
                                            Color32::WHITE,
                                        )
                                    } else {
                                        (
                                            Color32::from_rgb(40, 46, 58),
                                            theme::BORDER_STRONG,
                                            theme::TEXT_PRIMARY,
                                        )
                                    };
                                    ui.painter().rect_filled(crect, CornerRadius::same(3), cfill);
                                    ui.painter().rect_stroke(
                                        crect,
                                        CornerRadius::same(3),
                                        Stroke::new(1.0_f32, cborder),
                                        egui::StrokeKind::Inside,
                                    );
                                    ui.painter().text(
                                        crect.center(),
                                        egui::Align2::CENTER_CENTER,
                                        "×",
                                        egui::FontId::proportional(12.0),
                                        cfg,
                                    );
                                    close_btn_rect = Some(crect);
                                    right_cursor = crect.left() - 5.0;

                                    // Open-status pill (`Active` / `Open`)
                                    let (pill_text, pill_fg, pill_bg) = if is_active {
                                        (
                                            if is_dirty {
                                                format!(
                                                    "{}*",
                                                    t("scene_list.badge_active") /* Active */
                                                )
                                            } else {
                                                t("scene_list.badge_active") /* Active */
                                                    .to_string()
                                            },
                                            if is_dirty {
                                                theme::PAUSE_AMBER
                                            } else {
                                                Color32::WHITE
                                            },
                                            if is_dirty {
                                                Color32::from_rgba_unmultiplied(236, 168, 52, 54)
                                            } else {
                                                theme::ACCENT_BLUE
                                            },
                                        )
                                    } else {
                                        (
                                            if is_dirty {
                                                format!(
                                                    "{}*",
                                                    t("scene_list.badge_open") /* Open */
                                                )
                                            } else {
                                                t("scene_list.badge_open") /* Open */.to_string()
                                            },
                                            if is_dirty {
                                                theme::PAUSE_AMBER
                                            } else {
                                                open_emerald
                                            },
                                            Color32::from_rgba_unmultiplied(58, 204, 146, 36),
                                        )
                                    };
                                    let pgalley = ui.painter().layout_no_wrap(
                                        pill_text,
                                        egui::FontId::proportional(9.5),
                                        pill_fg,
                                    );
                                    let pw = pgalley.size().x + 8.0;
                                    let prect = egui::Rect::from_min_size(
                                        pos2(right_cursor - pw, cy - 7.5),
                                        vec2(pw, 15.0),
                                    );
                                    ui.painter().rect_filled(prect, CornerRadius::same(3), pill_bg);
                                    ui.painter().galley(
                                        pos2(
                                            prect.center().x - pgalley.size().x * 0.5,
                                            cy - pgalley.size().y * 0.5,
                                        ),
                                        pgalley,
                                        pill_fg,
                                    );
                                    right_cursor = prect.left() - 5.0;
                                }

                                if entry.doc_rel_path.is_some() {
                                    let drect = egui::Rect::from_center_size(
                                        pos2(right_cursor - 9.0, cy),
                                        vec2(17.0, 17.0),
                                    );
                                    let dhov = row_hovered && ptr.map_or(false, |p| drect.contains(p));
                                    if dhov {
                                        ui.painter().rect_filled(
                                            drect,
                                            CornerRadius::same(3),
                                            theme::BG_HOVER,
                                        );
                                    }
                                    icons::paint_icon(
                                        ui.painter(),
                                        drect.shrink(3.0),
                                        IconKind::Doc,
                                        if dhov {
                                            Color32::WHITE
                                        } else {
                                            theme::TEXT_SECONDARY
                                        },
                                    );
                                    doc_btn_rect = Some(drect);
                                    right_cursor = drect.left() - 5.0;
                                }

                                let badge_txt = if entry.size_bytes > 0 {
                                    format!(
                                        "{} · {}",
                                        entry.format_badge,
                                        format_bytes_short(entry.size_bytes)
                                    )
                                } else {
                                    entry.format_badge.to_string()
                                };
                                let bgalley = ui.painter().layout_no_wrap(
                                    badge_txt,
                                    egui::FontId::proportional(9.5),
                                    theme::TEXT_MUTED,
                                );
                                let bw = bgalley.size().x;
                                if right_cursor - bw > icon_rect.right() + 70.0 {
                                    ui.painter().galley(
                                        pos2(right_cursor - bw, cy - bgalley.size().y * 0.5),
                                        bgalley,
                                        theme::TEXT_MUTED,
                                    );
                                    right_cursor -= bw + 8.0;
                                }

                                // Left: Scene name painted cleanly, recording exact `name_text_rect`
                                // so double-clicking the name renames, while double-clicking non-name opens/switches!
                                let mut label = display_name.clone();
                                if is_dirty {
                                    label.push_str(" *");
                                }
                                let lbl_col = if is_active {
                                    Color32::WHITE
                                } else if is_open_bg {
                                    Color32::from_rgb(220, 245, 232)
                                } else {
                                    theme::TEXT_PRIMARY
                                };
                                let name_left = icon_rect.right() + 5.0;
                                let name_max_right = right_cursor.max(name_left + 24.0);
                                let name_clip_rect = egui::Rect::from_min_max(
                                    pos2(name_left, row_rect.top() + 2.0),
                                    pos2(name_max_right, row_rect.bottom() - 2.0),
                                );
                                let name_galley = ui.painter().layout_no_wrap(
                                    label,
                                    egui::FontId::proportional(12.0),
                                    lbl_col,
                                );
                                let name_text_rect = egui::Rect::from_min_max(
                                    pos2(name_left, row_rect.top() + 2.0),
                                    pos2(
                                        (name_left + name_galley.size().x + 4.0)
                                            .min(name_max_right),
                                        row_rect.bottom() - 2.0,
                                    ),
                                );
                                ui.painter().with_clip_rect(name_clip_rect).galley(
                                    pos2(name_left, cy - name_galley.size().y * 0.5),
                                    name_galley,
                                    lbl_col,
                                );

                                // Drag start (outside close/doc micro buttons)
                                if row_resp.drag_started() {
                                    let start_pos = row_resp.interact_pointer_pos().or(ptr);
                                    let on_btn = start_pos.map_or(false, |p| {
                                        close_btn_rect.map_or(false, |r| r.contains(p))
                                            || doc_btn_rect.map_or(false, |r| r.contains(p))
                                    });
                                    if !on_btn {
                                        state.dragging_scene_key = Some(scene_key.clone());
                                    }
                                }

                                // Interaction rules:
                                // - Click Close box -> close open scene (prompt if dirty)
                                // - Click Doc icon -> open guide in Asset Viewer
                                // - Single-click row -> select ONLY (never opens!)
                                // - Double-click ON scene name -> inline rename scene
                                // - Double-click ON non-name area -> multi-open or switch to scene
                                if row_resp.double_clicked() {
                                    let dpos = row_resp.interact_pointer_pos().or(ptr);
                                    let on_btn = dpos.map_or(false, |p| {
                                        close_btn_rect.map_or(false, |r| r.contains(p))
                                            || doc_btn_rect.map_or(false, |r| r.contains(p))
                                    });
                                    if !on_btn {
                                        if dpos.map_or(false, |p| name_text_rect.contains(p)) {
                                            state.begin_scene_rename(
                                                scene_key.clone(),
                                                display_name.clone(),
                                            );
                                        } else if !is_playing {
                                            state.selected_scene_key = Some(scene_key.clone());
                                            if let Some(slot) = open_slot {
                                                if !slot.is_active {
                                                    actions.switch_open_scene = Some(slot.id);
                                                }
                                            } else {
                                                dispatch_open_scene_entry(entry, false, actions);
                                            }
                                        }
                                    }
                                } else if row_resp.clicked() {
                                    let cpos = row_resp.interact_pointer_pos().or(ptr);
                                    if !is_playing
                                        && cpos.map_or(false, |p| {
                                            close_btn_rect.map_or(false, |r| r.contains(p))
                                        })
                                    {
                                        if let Some(slot) = open_slot {
                                            if slot.dirty {
                                                state.pending_confirm =
                                                    Some(PendingSceneTransition::CloseOpenScene {
                                                        id: slot.id,
                                                        name: slot.name.clone(),
                                                    });
                                            } else {
                                                actions.close_open_scene = Some(slot.id);
                                            }
                                        }
                                    } else if cpos.map_or(false, |p| {
                                        doc_btn_rect.map_or(false, |r| r.contains(p))
                                    }) {
                                        if let Some(ref doc_rel) = entry.doc_rel_path {
                                            actions.open_doc_rel = Some(doc_rel.clone());
                                        }
                                    } else {
                                        state.selected_scene_key = Some(scene_key.clone());
                                    }
                                }

                                let hover_tip = if row_hovered
                                    && ptr.map_or(false, |p| {
                                        close_btn_rect.map_or(false, |r| r.contains(p))
                                    })
                                {
                                    t("scene_list.ctx_close_open") /* Close Open Scene */.to_string()
                                } else if row_hovered
                                    && ptr.map_or(false, |p| {
                                        doc_btn_rect.map_or(false, |r| r.contains(p))
                                    })
                                {
                                    t("scene_list.open_doc_tooltip") /* Open scene guide in Asset Viewer */
                                        .to_string()
                                } else {
                                    format!(
                                        "{}\n{}",
                                        entry.rel_path,
                                        t("scene_list.row_hint") /* Click to select · Double-click name to rename · Double-click blank area to open/switch */
                                    )
                                };

                                row_resp.on_hover_text(hover_tip).context_menu(|ui| {
                                    ui.label(egui::RichText::new(&display_name).strong());
                                    ui.small(&entry.rel_path);
                                    ui.separator();
                                    if let Some(slot) = open_slot {
                                        if !slot.is_active
                                            && ui
                                                .add_enabled(
                                                    !is_playing,
                                                    egui::Button::new(
                                                        t("scene_list.ctx_switch_to") /* Switch to Scene */,
                                                    ),
                                                )
                                                .clicked()
                                        {
                                            actions.switch_open_scene = Some(slot.id);
                                            ui.close_menu();
                                        }
                                        if ui
                                            .add_enabled(
                                                !is_playing,
                                                egui::Button::new(
                                                    t("scene_list.ctx_close_open") /* Close Open Scene */,
                                                ),
                                            )
                                            .clicked()
                                        {
                                            if slot.dirty {
                                                state.pending_confirm = Some(
                                                    PendingSceneTransition::CloseOpenScene {
                                                        id: slot.id,
                                                        name: slot.name.clone(),
                                                    },
                                                );
                                            } else {
                                                actions.close_open_scene = Some(slot.id);
                                            }
                                            ui.close_menu();
                                        }
                                    } else {
                                        if ui
                                            .add_enabled(
                                                !is_playing,
                                                egui::Button::new(
                                                    t("scene_list.ctx_open_multi") /* Open Scene (Multi-Open) */,
                                                ),
                                            )
                                            .clicked()
                                        {
                                            dispatch_open_scene_entry(entry, false, actions);
                                            ui.close_menu();
                                        }
                                        if ui
                                            .add_enabled(
                                                !is_playing,
                                                egui::Button::new(
                                                    t("scene_list.ctx_open_replace") /* Open (Replace Current) */,
                                                ),
                                            )
                                            .clicked()
                                        {
                                            dispatch_open_scene_entry(entry, true, actions);
                                            ui.close_menu();
                                        }
                                    }
                                    if ui
                                        .button(
                                            t("scene_list.ctx_rename_scene") /* Rename Scene */,
                                        )
                                        .clicked()
                                    {
                                        state.begin_scene_rename(
                                            scene_key.clone(),
                                            display_name.clone(),
                                        );
                                        ui.close_menu();
                                    }
                                    ui.menu_button(
                                        t("scene_list.ctx_move_to_group") /* Move to Group */,
                                        |ui| {
                                            for target_grp in &all_groups {
                                                let is_cur = target_grp.id == grp.id;
                                                let lbl = if is_cur {
                                                    format!("✓ {}", target_grp.name)
                                                } else {
                                                    target_grp.name.clone()
                                                };
                                                if ui.selectable_label(is_cur, lbl).clicked() {
                                                    deferred_move_scene = Some((
                                                        scene_key.clone(),
                                                        target_grp.id.clone(),
                                                    ));
                                                    ui.close_menu();
                                                }
                                            }
                                            if state
                                                .groups
                                                .scene_group_assignments
                                                .contains_key(&scene_key)
                                            {
                                                ui.separator();
                                                if ui
                                                    .button(
                                                        t("scene_list.ctx_restore_default_group") /* Restore Default Group */,
                                                    )
                                                    .clicked()
                                                {
                                                    deferred_clear_group =
                                                        Some(scene_key.clone());
                                                    ui.close_menu();
                                                }
                                            }
                                        },
                                    );
                                    ui.separator();
                                    if entry.abs_path.is_some()
                                        && ui
                                            .button(
                                                t("scene_list.ctx_duplicate") /* Duplicate Scene... */,
                                            )
                                            .clicked()
                                    {
                                        state.duplicate_name = format!("{}_copy", entry.stem);
                                        state.duplicate_source = Some(entry.clone());
                                        ui.close_menu();
                                    }
                                    if let Some(ref doc_rel) = entry.doc_rel_path {
                                        if ui
                                            .button(
                                                t("scene_list.ctx_open_doc") /* Open Documentation */,
                                            )
                                            .clicked()
                                        {
                                            actions.open_doc_rel = Some(doc_rel.clone());
                                            ui.close_menu();
                                        }
                                    }
                                    if entry.res_uri.starts_with("res://")
                                        && ui
                                            .button(
                                                t("scene_list.ctx_set_startup") /* Set as Project Startup Scene */,
                                            )
                                            .clicked()
                                    {
                                        actions.set_startup_scene_uri =
                                            Some(entry.res_uri.clone());
                                        ui.close_menu();
                                    }
                                    if !entry.is_builtin && entry.abs_path.is_some() {
                                        ui.separator();
                                        if ui
                                            .button(
                                                egui::RichText::new(
                                                    t("scene_list.ctx_delete") /* Delete Custom Scene... */,
                                                )
                                                .color(theme::ERROR_RED),
                                            )
                                            .clicked()
                                        {
                                            state.pending_delete = Some(entry.clone());
                                            ui.close_menu();
                                        }
                                    }
                                });
                            }
                        }
                    });
                }
                ui.add_space(3.0);
            }

            if total_groups_shown == 0 {
                ui.add_space(16.0);
                ui.vertical_centered(|ui| {
                    ui.weak(t("scene_list.no_matching_scenes") /* No matching scenes found. */);
                });
            }
        });

    // Floating drag preview badge while dragging a scene row onto a group
    if let Some(ref drag_key) = state.dragging_scene_key {
        if let Some(ptr) = ui.ctx().pointer_hover_pos() {
            let drag_label = state
                .entries
                .iter()
                .find(|e| e.scene_key() == *drag_key)
                .map(|e| e.display_label_with_config(&state.groups))
                .unwrap_or_else(|| drag_key.clone());
            egui::Area::new(egui::Id::new("scene_list_drag_ghost"))
                .order(egui::Order::Tooltip)
                .interactable(false)
                .fixed_pos(ptr + vec2(12.0, 10.0))
                .show(ui.ctx(), |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(24, 30, 42, 235))
                        .stroke(Stroke::new(1.0, theme::ACCENT_BLUE))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                icons::draw_inline_icon(
                                    ui,
                                    12.0,
                                    IconKind::Scene,
                                    theme::ACCENT_BLUE,
                                );
                                ui.label(
                                    egui::RichText::new(drag_label)
                                        .size(11.0)
                                        .color(Color32::WHITE),
                                );
                            });
                        });
                });
        }
        if ui.input(|i| !i.pointer.primary_down()) {
            state.dragging_scene_key = None;
        }
    }

    // Apply deferred group & rename mutations
    if deferred_cancel_group_rename {
        state.renaming_group = None;
    } else if let Some((gid, new_name)) = deferred_commit_group_rename {
        state.renaming_group = None;
        let trimmed = new_name.trim().to_string();
        if !trimmed.is_empty() && state.groups.rename_group(&gid, &trimmed) {
            state.save_groups(project_root.as_deref());
            actions.status_message = Some(tf(
                "scene_list.group.renamed_msg",
                &[("name", &trimmed)],
            ) /* Renamed group to '{name}' */);
        }
    }

    if deferred_cancel_scene_rename {
        state.renaming_scene = None;
    } else if let Some((entry, new_name)) = deferred_commit_scene_rename {
        state.renaming_scene = None;
        let trimmed = new_name.trim().to_string();
        if !trimmed.is_empty() && state.groups.rename_scene(&entry.scene_key(), &trimmed) {
            state.save_groups(project_root.as_deref());
            actions.rename_scene_entry = Some((entry, trimmed.clone()));
            actions.status_message = Some(tf(
                "scene_list.renamed_scene_msg",
                &[("name", &trimmed)],
            ) /* Renamed scene to '{name}' */);
        }
    }

    if let Some(gid) = deferred_delete_group {
        if let Some(deleted_name) = state.groups.delete_group(&gid) {
            state.save_groups(project_root.as_deref());
            if state.group_filter.as_deref() == Some(gid.as_str()) {
                state.group_filter = None;
            }
            actions.status_message = Some(tf(
                "scene_list.group.deleted_msg",
                &[("name", &deleted_name)],
            ) /* Deleted group '{name}'; scenes moved to default */);
        }
    }
    if let Some((scene_key, target_gid)) = deferred_move_scene {
        state.groups.assign_scene_to_group(&scene_key, &target_gid);
        state.collapsed_groups.remove(&target_gid);
        state.save_groups(project_root.as_deref());
        let gname = state.groups.group_display_name(&target_gid);
        actions.status_message = Some(tf(
            "scene_list.group.moved_msg",
            &[("group", &gname)],
        ) /* Moved scene to group '{group}' */);
    }
    if let Some(scene_key) = deferred_clear_group {
        state.groups.clear_scene_group_override(&scene_key);
        state.save_groups(project_root.as_deref());
    }
    if deferred_new_group {
        let base = t("scene_list.group.default_new_name") /* Custom Group */.to_string();
        let created = state.groups.create_custom_group(&base);
        state.save_groups(project_root.as_deref());
        state.group_filter = None;
        state.collapsed_groups.remove(&created.id);
        state.begin_group_rename(created.id, created.name);
    }
    if let Some((gid, tpl)) = deferred_new_scene_in_group {
        state.open_new_scene_dialog_for_group(&gid, tpl);
    }
}

/// Render Scene Lifecycle Modals (New Scene Wizard, Unsaved Changes Guard, Duplicate & Delete).
pub fn draw_scene_lifecycle_modals(
    ctx: &egui::Context,
    host: &EngineHost,
    state: &mut SceneListUiState,
    actions: &mut SceneListActions,
) {
    let project_root = host.project.vfs.project_root().map(Path::to_path_buf);

    // ── 1. New Scene Dialog ──
    if state.new_modal_open {
        let mut keep_open = true;
        let mut create_clicked = false;
        let mut cancel_clicked = false;
        let assignable_groups: Vec<(String, String)> = state
            .groups
            .all_groups()
            .into_iter()
            .filter(|g| !matches!(g.kind, SceneGroupKind::Builtin(_)))
            .map(|g| (g.id, g.name))
            .collect();
        if !assignable_groups
            .iter()
            .any(|(id, _)| id == &state.new_scene_target_group)
        {
            state.new_scene_target_group = GROUP_ID_DEFAULT.to_string();
        }

        egui::Window::new(t("scene_list.new_modal.title") /* New Scene */)
            .id(egui::Id::new("splax_new_scene_modal"))
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(false)
            .default_width(420.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                egui::Grid::new("splax_new_scene_grid")
                    .num_columns(2)
                    .spacing([10.0, 6.0])
                    .show(ui, |ui| {
                        ui.label(t("scene_list.new_modal.name_label") /* Scene Name: */);
                        ui.add(
                            egui::TextEdit::singleline(&mut state.new_scene_name)
                                .desired_width(250.0),
                        );
                        ui.end_row();

                        ui.label(t("scene_list.new_modal.group_label") /* Target Group: */);
                        let cur_group_label = assignable_groups
                            .iter()
                            .find(|(id, _)| id == &state.new_scene_target_group)
                            .map(|(_, n)| n.as_str())
                            .unwrap_or(GROUP_ID_DEFAULT);
                        egui::ComboBox::from_id_salt("splax_new_scene_group_combo")
                            .width(250.0)
                            .selected_text(cur_group_label)
                            .show_ui(ui, |ui| {
                                for (gid, gname) in &assignable_groups {
                                    ui.selectable_value(
                                        &mut state.new_scene_target_group,
                                        gid.clone(),
                                        gname,
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label(
                            t("scene_list.new_modal.subfolder_label") /* Subfolder (optional): */,
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut state.new_scene_subfolder)
                                .desired_width(250.0)
                                .hint_text("levels"),
                        );
                        ui.end_row();
                    });

                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(
                        t("scene_list.new_modal.template_label") /* Scene Template: */,
                    )
                    .strong(),
                );
                for &tpl in NewSceneTemplate::ALL {
                    let selected = state.new_scene_template == tpl;
                    egui::Frame::new()
                        .fill(if selected {
                            theme::ACCENT_BLUE_DIM
                        } else {
                            Color32::from_rgb(30, 34, 42)
                        })
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .stroke(Stroke::new(
                            1.0,
                            if selected {
                                theme::ACCENT_BLUE
                            } else {
                                theme::BORDER_SUBTLE
                            },
                        ))
                        .show(ui, |ui| {
                            if ui
                                .radio_value(&mut state.new_scene_template, tpl, tpl.label())
                                .clicked()
                            {
                                state.new_scene_template = tpl;
                            }
                            ui.label(
                                egui::RichText::new(tpl.description())
                                    .size(10.5)
                                    .color(theme::TEXT_SECONDARY),
                            );
                        });
                    ui.add_space(3.0);
                }

                ui.add_space(4.0);
                ui.checkbox(
                    &mut state.new_scene_save_now,
                    t("scene_list.new_modal.save_now") /* Save to scenes/ immediately (.ron) */,
                );
                if state.new_scene_save_now {
                    let stem = sanitize_scene_file_stem(&state.new_scene_name);
                    let sub = state.new_scene_subfolder.trim().trim_matches('/');
                    let preview_rel = if sub.is_empty() {
                        format!("{}/{stem}.ron", host.project.manifest.paths.scenes)
                    } else {
                        format!("{}/{sub}/{stem}.ron", host.project.manifest.paths.scenes)
                    };
                    ui.small(format!("res://{preview_rel}"));
                }

                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .button(t("scene_list.new_modal.create_btn") /* Create Scene */)
                        .clicked()
                    {
                        create_clicked = true;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        cancel_clicked = true;
                    }
                });
            });

        if create_clicked {
            let name = state.new_scene_name.trim().to_string();
            let save_path = if state.new_scene_save_now {
                project_root.as_ref().map(|root| {
                    let stem = sanitize_scene_file_stem(&name);
                    let sub = state.new_scene_subfolder.trim().trim_matches('/');
                    let mut dir = root.join(&host.project.manifest.paths.scenes);
                    if !sub.is_empty() {
                        dir = dir.join(sub);
                    }
                    dir.join(format!("{stem}.ron"))
                })
            } else {
                None
            };
            actions.create_new_scene = Some((
                name,
                state.new_scene_template,
                save_path,
                state.new_scene_target_group.clone(),
            ));
            state.new_modal_open = false;
        } else if cancel_clicked || !keep_open {
            state.new_modal_open = false;
        }
    }

    // ── 2. Unsaved Changes Confirmation Modal ──
    if let Some(pending) = state.pending_confirm.clone() {
        let mut keep_open = true;
        let mut choice: Option<u8> = None; // 1 = save & continue, 2 = discard & continue, 3 = cancel
        egui::Window::new(t("scene_list.unsaved_modal.title") /* Unsaved Scene Changes */)
            .id(egui::Id::new("splax_unsaved_scene_modal"))
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(false)
            .default_width(380.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                let sname = match &pending {
                    PendingSceneTransition::CloseOpenScene { name, .. } => name.as_str(),
                    _ => host.state.world.meta.name.as_str(),
                };
                ui.label(
                    tf("scene_list.unsaved_modal.body", &[("name", &sname)]) /* Scene '{name}' has unsaved changes. Save before continuing? */,
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui
                        .button(
                            t("scene_list.unsaved_modal.save_and_continue") /* Save & Continue */,
                        )
                        .clicked()
                    {
                        choice = Some(1);
                    }
                    if ui
                        .button(
                            egui::RichText::new(
                                t("scene_list.unsaved_modal.discard_and_continue") /* Discard Changes */,
                            )
                            .color(theme::ERROR_RED),
                        )
                        .clicked()
                    {
                        choice = Some(2);
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        choice = Some(3);
                    }
                });
            });

        if !keep_open || choice == Some(3) {
            state.pending_confirm = None;
        } else if let Some(c) = choice {
            state.pending_confirm = None;
            match pending {
                PendingSceneTransition::OpenNewSceneDialog => {
                    if c == 1 {
                        actions.save_current_scene = true;
                    }
                    state.open_new_scene_dialog();
                }
                PendingSceneTransition::OpenPath(p) => {
                    if c == 1 {
                        actions.save_current_scene = true;
                    }
                    actions.open_scene_replace = true;
                    actions.open_scene_path = Some(p);
                }
                PendingSceneTransition::OpenUri(u) => {
                    if c == 1 {
                        actions.save_current_scene = true;
                    }
                    actions.open_scene_replace = true;
                    actions.open_scene_uri = Some(u);
                }
                PendingSceneTransition::LoadPreset(id) => {
                    if c == 1 {
                        actions.save_current_scene = true;
                    }
                    actions.open_scene_replace = true;
                    actions.load_preset = Some(id);
                }
                PendingSceneTransition::CloseScene => {
                    if c == 1 {
                        actions.save_current_scene = true;
                    }
                    actions.close_current_scene = true;
                }
                PendingSceneTransition::CloseOpenScene { id, .. } => {
                    if c == 1 {
                        actions.save_open_scene = Some(id);
                    }
                    actions.close_open_scene = Some(id);
                }
                PendingSceneTransition::RevertScene => {
                    if c == 1 {
                        actions.save_current_scene = true;
                    }
                    actions.revert_current_scene = true;
                }
            }
        }
    }

    // ── 3. Duplicate Scene Modal ──
    if let Some(src) = state.duplicate_source.clone() {
        let mut keep_open = true;
        let mut do_dup = false;
        let mut cancel = false;
        egui::Window::new(t("scene_list.dup_modal.title") /* Duplicate Scene */)
            .id(egui::Id::new("splax_dup_scene_modal"))
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(false)
            .default_width(340.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.small(&src.rel_path);
                ui.horizontal(|ui| {
                    ui.label(t("scene_list.dup_modal.new_name") /* New Name: */);
                    ui.text_edit_singleline(&mut state.duplicate_name);
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .button(t("scene_list.dup_modal.confirm") /* Duplicate */)
                        .clicked()
                    {
                        do_dup = true;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        cancel = true;
                    }
                });
            });
        if do_dup {
            if let Some(ref src_path) = src.abs_path {
                let stem = sanitize_scene_file_stem(&state.duplicate_name);
                let ext = src_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("ron");
                let dst = src_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(format!("{stem}.{ext}"));
                match std::fs::copy(src_path, &dst) {
                    Ok(_) => {
                        state.dirty_rescan = true;
                        actions.status_message = Some(
                            tf("scene_list.duplicated_msg", &[("path", &dst.display())]) /* Duplicated scene -> {path} */,
                        );
                    }
                    Err(e) => {
                        actions.status_message = Some(format!("Duplicate failed: {e}"));
                    }
                }
            }
            state.duplicate_source = None;
        } else if cancel || !keep_open {
            state.duplicate_source = None;
        }
    }

    // ── 4. Delete Custom Scene Confirmation Modal ──
    if let Some(target) = state.pending_delete.clone() {
        let mut keep_open = true;
        let mut do_del = false;
        let mut cancel = false;
        egui::Window::new(t("scene_list.del_modal.title") /* Delete Custom Scene */)
            .id(egui::Id::new("splax_del_scene_modal"))
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(false)
            .default_width(360.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(
                    tf("scene_list.del_modal.body", &[("path", &target.rel_path)]) /* Permanently delete scene file '{path}' from disk? */,
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .button(
                            egui::RichText::new(
                                t("scene_list.del_modal.confirm") /* Delete */,
                            )
                            .color(theme::ERROR_RED),
                        )
                        .clicked()
                    {
                        do_del = true;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        cancel = true;
                    }
                });
            });
        if do_del {
            if let Some(ref p) = target.abs_path {
                match std::fs::remove_file(p) {
                    Ok(()) => {
                        state.dirty_rescan = true;
                        actions.status_message = Some(
                            tf("scene_list.deleted_msg", &[("path", &target.rel_path)]) /* Deleted scene '{path}' */,
                        );
                    }
                    Err(e) => {
                        actions.status_message = Some(format!("Delete failed: {e}"));
                    }
                }
            }
            state.pending_delete = None;
        } else if cancel || !keep_open {
            state.pending_delete = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_scene_templates_produce_valid_editable_worlds() {
        for &tpl in NewSceneTemplate::ALL {
            let world = build_new_scene_world("TestLevel", tpl);
            assert_eq!(world.meta.name, "TestLevel");
            assert!(
                world.entity_count() >= 2,
                "Template {tpl:?} must at least spawn MainCamera + SkyLight"
            );
            let doc = engine_scene::scene_doc::SceneDoc::from_world(&world);
            let roundtrip = doc.to_world();
            assert_eq!(roundtrip.entity_count(), world.entity_count());
        }
    }

    #[test]
    fn scan_engine_scenes_indexes_and_categorizes_workspace_scenes() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");
        let entries = scan_engine_scenes(Some(root), "scenes");
        assert!(
            entries.len() >= 30,
            "Expected >= 30 indexed scenes in workspace, found {}",
            entries.len()
        );
        assert!(entries
            .iter()
            .any(|e| e.stem == "floating_island" && e.is_builtin));
        assert!(entries
            .iter()
            .any(|e| e.stem == "diorama_micro_motion_lab" && e.is_builtin));
        assert!(entries.iter().any(|e| e.doc_rel_path.is_some()));

        // Verify project whitebox scanning using a self-contained temp directory
        let tmp_root = std::env::temp_dir().join(format!(
            "splax_whitebox_scan_test_{}",
            std::process::id()
        ));
        let wb_dir = tmp_root.join(crate::outliner::WHITEBOX_DIR_REL);
        std::fs::create_dir_all(&wb_dir).expect("create temp whitebox dir");
        std::fs::write(wb_dir.join("sample_blockout.skp"), b"SKP_PLACEHOLDER")
            .expect("write dummy skp");
        let whiteboxes = crate::outliner::scan_project_whiteboxes(Some(&tmp_root));
        let _ = std::fs::remove_dir_all(&tmp_root);
        assert!(
            whiteboxes
                .iter()
                .any(|w| w.ext_badge == "SKP" && w.name == "sample_blockout"),
            "Expected scanned .skp whitebox under assets/whiteboxes/"
        );
    }

    #[test]
    fn scene_groups_default_whitebox_custom_rename_and_delete_fallback() {
        let mut cfg = SceneGroupsConfig::default();
        let groups = cfg.all_groups();
        assert_eq!(groups[0].id, GROUP_ID_DEFAULT);
        assert!(!groups[0].deletable);
        assert_eq!(groups[1].id, GROUP_ID_WHITEBOX);
        assert!(groups[1].always_show_when_empty);

        let ungrouped = SceneIndexEntry {
            stem: "my_level".into(),
            display_name_en: "my_level".into(),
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

        assert!(cfg.rename_scene(&ungrouped.scene_key(), "Snow Sanctuary"));
        assert_eq!(ungrouped.display_label_with_config(&cfg), "Snow Sanctuary");

        // Deleting default is forbidden; deleting custom moves its scenes back to default
        assert!(cfg.delete_group(GROUP_ID_DEFAULT).is_none());
        assert_eq!(cfg.delete_group(&g.id).as_deref(), Some("Boss Arenas"));
        assert_eq!(cfg.resolve_group_id(&ungrouped), GROUP_ID_DEFAULT);
    }
}
