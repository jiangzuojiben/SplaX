//! UE5-style World Outliner & dockable `Place Actors` panel.
//!
//! Replaces the overloaded Hierarchy button wall with a crisp, searchable entity tree featuring
//! type-colored vector icons, visibility eye toggles, inline F2 rename, right-click context menus,
//! and Content Browser `.luau` script drag-and-drop attachment.

use crate::actor_catalog::{ActorCategory, actor_catalog};
use crate::i18n::{t, tf};
use crate::icons::{IconKind, draw_inline_icon, paint_icon, small_icon_button};
use crate::scene_list::{
    OpenSceneSummary, PendingSceneTransition, SceneListActions, SceneListUiState,
    sanitize_scene_file_stem,
};
use crate::theme;
use egui::{Color32, CornerRadius, Sense, Stroke, Ui, Vec2, pos2, vec2};
use engine_audio::{AudioBankComp, AudioListenerComp, AudioRoomComp, AudioSourceComp};
use engine_chemistry::EnvironmentFieldComp;
use engine_cinematics::{CameraBrainComp, SequencerComp, VirtualCameraComp};
use engine_command::command::EngineCommand;
use engine_core::time::Instant;
use engine_curve::{SplineComp, SplineSweepComp};
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    Active, CameraComp, ClothSheetComp, DirectionalLightComp, EntityId, ForceFieldComp,
    GlobalTransform, MpmBodyComp, Name, Parent, PointLightComp, RectLightComp, ScriptComp,
    SkyLightComp, SplatAssetRefComp, SpotLightComp, Tags, Transform,
};
use engine_ecs::world::{EntityBlueprint, EntityPatch, EntitySummary, GameWorld};
use engine_gameplay::{CharacterControllerComp, NavAgentComp, NavGridComp};
use engine_gas::AbilitySystemComp;
use engine_input::PlayerInputComp;
use engine_pcg::PcgWorldComp;
use engine_runtime::host::EngineHost;
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_splat::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, PixelMaterialComp, ProceduralSdfComp,
    VegetationComp,
};
use engine_terrain::TerrainComp;
use engine_ui::UiCanvasComp;
use engine_vfx::{RibbonTrailComp, VfxEmitterComp};
use engine_volume::VolumeComp;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum OutlinerTypeFilter {
    #[default]
    All,
    Lights,
    Cameras,
    Geometry,
    Physics,
    VfxAndSplines,
    Audio,
    Scripts,
}

impl OutlinerTypeFilter {
    pub const ALL: &'static [OutlinerTypeFilter] = &[
        OutlinerTypeFilter::All,
        OutlinerTypeFilter::Lights,
        OutlinerTypeFilter::Cameras,
        OutlinerTypeFilter::Geometry,
        OutlinerTypeFilter::Physics,
        OutlinerTypeFilter::VfxAndSplines,
        OutlinerTypeFilter::Audio,
        OutlinerTypeFilter::Scripts,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => t("outliner.all_types") /* All Types */,
            Self::Lights => t("outliner.lights") /* Lights */,
            Self::Cameras => t("outliner.cameras") /* Cameras */,
            Self::Geometry => t("outliner.geometry_terrain") /* Geometry / Terrain */,
            Self::Physics => t("outliner.physics_destruct") /* Physics / Destruct */,
            Self::VfxAndSplines => t("outliner.vfx_splines_seq") /* VFX / Splines / Seq */,
            Self::Audio => t("common.audio") /* Audio */,
            Self::Scripts => t("outliner.scripts") /* Scripts */,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OutlinerCacheKey {
    is_playing: bool,
    metadata_version: u64,
    entity_count: usize,
    first_id: u64,
    last_id: u64,
    last_cmd_id: u64,
    cmd_log_len: usize,
    can_undo: bool,
    can_redo: bool,
    filter: OutlinerTypeFilter,
    search_hash: u64,
    collapsed_hash: u64,
}

#[derive(Copy, Clone, Debug)]
struct OutlinerRow {
    id: EntityId,
    depth: u16,
    has_children: bool,
    child_count: u16,
    icon: IconKind,
    accent: Color32,
    badge: &'static str,
    /// Index of the immediate parent row inside `cached_rows` (if `depth > 0`).
    parent_row_idx: Option<usize>,
    /// Bit `lvl` (0..depth) is 1 if this row is the first visible descendant inside ancestor scope `lvl`.
    scope_start_mask: u64,
    /// Bit `lvl` (0..depth) is 1 if this row is the last visible descendant inside ancestor scope `lvl`.
    scope_end_mask: u64,
}

/// Snapshot of a copied entity and its entire descendant hierarchy for Outliner Copy / Paste.
#[derive(Clone, Debug)]
pub struct OutlinerClipboardSubtree {
    /// Flattened nodes in parent-before-child DFS order. Index 0 is the copied subtree root;
    /// each entry stores `(blueprint, local_parent_index_within_nodes)`.
    pub nodes: Vec<(EntityBlueprint, Option<usize>)>,
}

/// Recommended project-relative folder for level/prop whitebox reference assets (`.skp`, `.glb`, `.obj`, etc.).
pub const WHITEBOX_DIR_REL: &str = "assets/whiteboxes";

/// Indexed project whitebox asset discovered under `assets/whiteboxes/`.
#[derive(Clone, Debug)]
pub struct WhiteboxAssetEntry {
    pub name: String,
    pub rel_path: String,
    pub res_uri: String,
    pub abs_path: PathBuf,
    pub ext_badge: String,
    pub size_bytes: u64,
}

/// Deferred actions emitted by the `Place Actors` panel (Whitebox library & actor template placement).
#[derive(Default)]
pub struct PlaceActorsActions {
    /// Immediately place this whitebox file into the scene as a whitebox reference (`(path, auto_frame)`).
    pub quick_place_whitebox: Option<(PathBuf, bool)>,
    /// Open the interactive Import Dialog pre-configured in Whitebox Reference mode.
    pub open_whitebox_import_dialog: Option<PathBuf>,
    /// Start dragging a project asset URI into the 3D Viewport.
    pub start_drag_asset_uri: Option<String>,
    pub smart_spawn_prefab: Option<String>,
    pub select_stamp_prefab: Option<String>,
    /// Toggle visibility (`Active`) of all `"whitebox"`-tagged entities in the active scene.
    pub toggle_all_whiteboxes_visibility: bool,
    /// Click-placed actor template ID (grounded smartly near viewport focus).
    pub smart_spawn_template: Option<&'static str>,
    /// Drag-started actor template ID (drop directly into 3D viewport with raycast surface snapping).
    pub start_drag_template: Option<&'static str>,
    /// Bind actor template ID as the active Viewport `RayStamp` brush.
    pub select_stamp_template: Option<&'static str>,
}

fn scan_whitebox_dir_recursive(root: &Path, dir: &Path, out: &mut Vec<WhiteboxAssetEntry>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            scan_whitebox_dir_recursive(root, &p, out);
        } else if p.is_file() {
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let low = p.to_string_lossy().to_ascii_lowercase();
            let is_wb = matches!(
                ext.as_str(),
                "skp" | "glb" | "gltf" | "obj" | "stl" | "vox" | "spxg2" | "spz" | "ply" | "splat"
            ) || low.ends_with(".prefab.ron");
            if !is_wb {
                continue;
            }
            let Ok(rel) = p.strip_prefix(root) else {
                continue;
            };
            let rel_path = rel.to_string_lossy().replace('\\', "/");
            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Whitebox")
                .to_string();
            let ext_badge = if low.ends_with(".prefab.ron") {
                "PREFAB".to_string()
            } else {
                ext.to_ascii_uppercase()
            };
            let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            out.push(WhiteboxAssetEntry {
                name,
                res_uri: format!("res://{rel_path}"),
                rel_path,
                abs_path: p,
                ext_badge,
                size_bytes,
            });
        }
    }
}

pub fn scan_project_whiteboxes(project_root: Option<&Path>) -> Vec<WhiteboxAssetEntry> {
    let Some(root) = project_root else {
        return Vec::new();
    };
    let wb_dir = root.join(WHITEBOX_DIR_REL);
    if !wb_dir.is_dir() {
        return Vec::new();
    }
    let mut out = Vec::new();
    scan_whitebox_dir_recursive(root, &wb_dir, &mut out);
    out.sort_by(|a, b| {
        // Put SketchUp (.skp) level whiteboxes first, then alphabetical
        let a_skp = a.ext_badge == "SKP";
        let b_skp = b.ext_badge == "SKP";
        b_skp
            .cmp(&a_skp)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });
    out
}

pub struct OutlinerUiState {
    pub search: String,
    pub filter: OutlinerTypeFilter,
    pub renaming: Option<(EntityId, String)>,
    /// True on the first frame inline rename activates so the input can request focus & select all.
    renaming_just_started: bool,
    pub place_category: Option<ActorCategory>,
    pub place_collapsed_categories: HashSet<ActorCategory>,
    pub place_search: String,
    pub(crate) prefabs: crate::prefab_library::PrefabLibrary,
    pub quick_add_search: String,
    /// Cached whitebox files indexed under `<project>/assets/whiteboxes/`.
    pub whitebox_assets: Vec<WhiteboxAssetEntry>,
    pub whitebox_dirty: bool,
    whitebox_last_root: Option<PathBuf>,
    /// Multi-selection set (`Ctrl`/`Shift`-click) for batch operations & CSG Boolean grouping.
    pub multi_selected: Vec<EntityId>,
    /// Entity currently being dragged in the Outliner for drag-reparenting.
    pub dragged_entity: Option<EntityId>,
    /// Copied entity hierarchy subtrees for Unity-style Copy / Paste / Paste as Child.
    pub clipboard: Vec<OutlinerClipboardSubtree>,
    /// Cached visible flattened tree rows for O(visible) virtualized rendering via `show_rows`.
    cached_key: Option<OutlinerCacheKey>,
    cached_rows: Vec<OutlinerRow>,
    last_play_rebuild: Option<Instant>,
    pub force_rebuild: bool,
    /// Unity-style foldout toggle for the active scene's entity hierarchy inside Outliner.
    pub active_scene_collapsed: bool,
}

impl Default for OutlinerUiState {
    fn default() -> Self {
        Self {
            search: String::new(),
            filter: OutlinerTypeFilter::All,
            renaming: None,
            renaming_just_started: false,
            place_category: None,
            place_collapsed_categories: HashSet::new(),
            place_search: String::new(),
            prefabs: Default::default(),
            quick_add_search: String::new(),
            whitebox_assets: Vec::new(),
            whitebox_dirty: true,
            whitebox_last_root: None,
            multi_selected: Vec::new(),
            dragged_entity: None,
            clipboard: Vec::new(),
            cached_key: None,
            cached_rows: Vec::new(),
            last_play_rebuild: None,
            force_rebuild: true,
            active_scene_collapsed: false,
        }
    }
}

impl OutlinerUiState {
    /// Start inline renaming for `id`, focusing and selecting all text on the next frame.
    pub fn begin_rename(&mut self, id: EntityId, current_name: String) {
        self.renaming = Some((id, current_name));
        self.renaming_just_started = true;
    }

    pub fn ensure_whiteboxes_scanned(&mut self, project_root: Option<&Path>) {
        let root_buf = project_root.map(Path::to_path_buf);
        if !self.whitebox_dirty && self.whitebox_last_root == root_buf {
            return;
        }
        self.whitebox_last_root = root_buf;
        self.whitebox_dirty = false;
        self.whitebox_assets = scan_project_whiteboxes(project_root);
    }
}

/// Deferred Outliner actions handled atomically by `EditorShell`.
#[derive(Default)]
pub struct OutlinerActions {
    pub save_prefab_entity: Option<EntityId>,
    pub focus_selected: bool,
    pub focus_entity: Option<EntityId>,
    pub attach_script_uri: Option<(EntityId, String)>,
    pub create_csg_group: Option<(Vec<EntityId>, engine_splat::sdf::CsgOp)>,
    pub freeze_to_spxg2: Option<EntityId>,
    /// Create a new Empty Parent at the target(s)' common parent & pivot, reparenting targets
    /// while preserving world transforms as one atomic undo step.
    pub create_empty_parent: Option<Vec<EntityId>>,
    /// Create a new Empty entity under `parent` with a suggested name, selecting & renaming it.
    pub create_empty: Option<(Option<EntityId>, String)>,
    /// Spawn a catalog actor blueprint under `parent` (or root), expanding parent & selecting it.
    pub spawn_actor_blueprint: Option<(EntityBlueprint, Option<EntityId>)>,
    /// Reparent `targets` under `new_parent` (`None` = Root) preserving exact world transforms.
    pub reparent_entities: Option<(Vec<EntityId>, Option<EntityId>)>,
    /// Duplicate selected entities including their entire descendant subtrees.
    pub duplicate_entities: Option<Vec<EntityId>>,
    /// Paste clipboard subtrees under `target_parent` (`None` = Root).
    pub paste_clipboard: Option<Option<EntityId>>,
    /// Delete selected entities AND all their descendants atomically.
    pub delete_entities: Option<Vec<EntityId>>,
    /// Unpack a parent entity: move direct children up to its parent (preserving world transforms)
    /// and delete only the parent entity itself.
    pub unpack_parent: Option<EntityId>,
    /// Reset local Transform to identity on all targets atomically.
    pub reset_transforms: Option<Vec<EntityId>>,
    /// Set `Active` on all targets atomically.
    pub set_active: Option<(Vec<EntityId>, bool)>,
    /// Optional status feedback (e.g. "Copied N object(s) to clipboard").
    pub status_message: Option<String>,
}

/// Classify an entity for its primary Outliner icon, accent color, and short badge.
pub fn entity_visual_badge(ent: &EntitySummary) -> (IconKind, Color32, &'static str) {
    let has = |k: &str| ent.components.iter().any(|c| c == k);
    if has("directional_light") || has("point_light") || has("spot_light") || has("rect_light") || has("sky_light") {
        (IconKind::Light, theme::CAT_LIGHT, "LIGHT")
    } else if has("camera") || has("virtual_camera") || has("camera_brain") {
        (IconKind::Camera, theme::CAT_SCENE, "CAM")
    } else if has("sequencer") {
        (IconKind::Sequence, theme::CAT_SEQUENCE, "SEQ")
    } else if has("vfx_emitter") || has("ribbon_trail") {
        (IconKind::Vfx, theme::CAT_VFX, "VFX")
    } else if has("spline") || has("spline_sweep") {
        (IconKind::Spline, theme::CAT_VFX, "SPL")
    } else if has("terrain") || has("pcg_world") {
        (IconKind::Terrain, theme::CAT_TERRAIN, "TERR")
    } else if has("volume") {
        (IconKind::Volume, theme::CAT_TERRAIN, "VOL")
    } else if has("environment_field") {
        (IconKind::Chem, theme::CAT_TERRAIN, "CHEM")
    } else if has("destructible_voxel") {
        (IconKind::Destruct, theme::CAT_PHYSICS, "VOX")
    } else if has("audio_source") || has("audio_listener") || has("audio_room") || has("audio_bank") {
        (IconKind::Audio, theme::CAT_AUDIO, "AUD")
    } else if has("character_controller") || has("nav_agent") || has("nav_grid") {
        (IconKind::Character, theme::CAT_GAMEPLAY, "CHAR")
    } else if has("mpm_body") || has("cloth") || has("force_field") {
        (IconKind::Physics, theme::CAT_PHYSICS, "MPM")
    } else if has("ui_canvas") || has("player_input") {
        (IconKind::Input, theme::CAT_INPUT, "UI")
    } else if has("script") || has("ability_system") {
        (IconKind::Script, theme::CAT_SCRIPT, "LUAU")
    } else if has("vegetation") {
        (IconKind::Terrain, theme::CAT_TERRAIN, "VEG")
    } else if has("geo_form") {
        (IconKind::Cube, theme::CAT_TERRAIN, "GEO")
    } else if has("arch_build") {
        (IconKind::Cube, theme::CAT_MESH, "ARCH")
    } else if has("cable_cloth") {
        (IconKind::Spline, theme::CAT_VFX, "CABLE")
    } else if has("sdf") || has("splat_asset") || has("sprite_extrude") {
        (IconKind::Cube, theme::CAT_MESH, "MESH")
    } else {
        (IconKind::EmptyNode, Color32::from_rgb(148, 162, 184), "")
    }
}

const FLAG_LIGHT: u32 = 1 << 0;
const FLAG_CAMERA: u32 = 1 << 1;
const FLAG_SEQ: u32 = 1 << 2;
const FLAG_VFX: u32 = 1 << 3;
const FLAG_SPLINE: u32 = 1 << 4;
const FLAG_TERRAIN: u32 = 1 << 5;
const FLAG_PCG: u32 = 1 << 6;
const FLAG_VOLUME: u32 = 1 << 7;
const FLAG_CHEM: u32 = 1 << 8;
const FLAG_DESTRUCT: u32 = 1 << 9;
const FLAG_AUDIO: u32 = 1 << 10;
const FLAG_CHAR: u32 = 1 << 11;
const FLAG_MPM: u32 = 1 << 12;
const FLAG_UI: u32 = 1 << 13;
const FLAG_SCRIPT: u32 = 1 << 14;
const FLAG_VEG: u32 = 1 << 15;
const FLAG_GEO: u32 = 1 << 16;
const FLAG_ARCH: u32 = 1 << 17;
const FLAG_CABLE: u32 = 1 << 18;
const FLAG_MESH: u32 = 1 << 19;

#[inline]
fn badge_from_flags(flags: u32, has_children: bool) -> (IconKind, Color32, &'static str) {
    if (flags & FLAG_LIGHT) != 0 {
        (IconKind::Light, theme::CAT_LIGHT, "LIGHT")
    } else if (flags & FLAG_CAMERA) != 0 {
        (IconKind::Camera, theme::CAT_SCENE, "CAM")
    } else if (flags & FLAG_SEQ) != 0 {
        (IconKind::Sequence, theme::CAT_SEQUENCE, "SEQ")
    } else if (flags & FLAG_VFX) != 0 {
        (IconKind::Vfx, theme::CAT_VFX, "VFX")
    } else if (flags & FLAG_SPLINE) != 0 {
        (IconKind::Spline, theme::CAT_VFX, "SPL")
    } else if (flags & (FLAG_TERRAIN | FLAG_PCG)) != 0 {
        (IconKind::Terrain, theme::CAT_TERRAIN, "TERR")
    } else if (flags & FLAG_VOLUME) != 0 {
        (IconKind::Volume, theme::CAT_TERRAIN, "VOL")
    } else if (flags & FLAG_CHEM) != 0 {
        (IconKind::Chem, theme::CAT_TERRAIN, "CHEM")
    } else if (flags & FLAG_DESTRUCT) != 0 {
        (IconKind::Destruct, theme::CAT_PHYSICS, "VOX")
    } else if (flags & FLAG_AUDIO) != 0 {
        (IconKind::Audio, theme::CAT_AUDIO, "AUD")
    } else if (flags & FLAG_CHAR) != 0 {
        (IconKind::Character, theme::CAT_GAMEPLAY, "CHAR")
    } else if (flags & FLAG_MPM) != 0 {
        (IconKind::Physics, theme::CAT_PHYSICS, "MPM")
    } else if (flags & FLAG_UI) != 0 {
        (IconKind::Input, theme::CAT_INPUT, "UI")
    } else if (flags & FLAG_SCRIPT) != 0 {
        (IconKind::Script, theme::CAT_SCRIPT, "LUAU")
    } else if (flags & FLAG_VEG) != 0 {
        (IconKind::Terrain, theme::CAT_TERRAIN, "VEG")
    } else if (flags & FLAG_GEO) != 0 {
        (IconKind::Cube, theme::CAT_TERRAIN, "GEO")
    } else if (flags & FLAG_ARCH) != 0 {
        (IconKind::Cube, theme::CAT_MESH, "ARCH")
    } else if (flags & FLAG_CABLE) != 0 {
        (IconKind::Spline, theme::CAT_VFX, "CABLE")
    } else if (flags & FLAG_MESH) != 0 {
        (IconKind::Cube, theme::CAT_MESH, "MESH")
    } else if has_children {
        (IconKind::GroupNode, Color32::from_rgb(138, 178, 228), "")
    } else {
        (IconKind::EmptyNode, Color32::from_rgb(148, 162, 184), "")
    }
}

#[inline]
fn badge_display_label(badge: &'static str) -> &'static str {
    match badge {
        "LIGHT" => t("outliner.light") /* LIGHT */,
        "CAM" => t("outliner.cam") /* CAM */,
        "SEQ" => t("outliner.seq") /* SEQ */,
        "VFX" => t("outliner.vfx") /* VFX */,
        "SPL" => t("outliner.spl") /* SPL */,
        "TERR" => t("outliner.terr") /* TERR */,
        "VOL" => t("outliner.vol") /* VOL */,
        "CHEM" => t("outliner.chem") /* CHEM */,
        "VOX" => t("outliner.vox") /* VOX */,
        "AUD" => t("outliner.aud") /* AUD */,
        "CHAR" => t("outliner.char") /* CHAR */,
        "VEG" => t("outliner.veg") /* VEG */,
        "GEO" => t("outliner.geo") /* GEO */,
        "ARCH" => t("outliner.arch") /* ARCH */,
        "CABLE" => t("outliner.cable") /* CABLE */,
        "MESH" => t("outliner.mesh") /* MESH */,
        other => other,
    }
}

#[inline]
fn matches_filter_flags(flags: u32, filter: OutlinerTypeFilter) -> bool {
    match filter {
        OutlinerTypeFilter::All => true,
        OutlinerTypeFilter::Lights => (flags & FLAG_LIGHT) != 0,
        OutlinerTypeFilter::Cameras => (flags & FLAG_CAMERA) != 0,
        OutlinerTypeFilter::Geometry => {
            (flags
                & (FLAG_MESH
                    | FLAG_TERRAIN
                    | FLAG_VOLUME
                    | FLAG_VEG
                    | FLAG_GEO
                    | FLAG_ARCH
                    | FLAG_CABLE))
                != 0
        }
        OutlinerTypeFilter::Physics => (flags & (FLAG_MPM | FLAG_DESTRUCT | FLAG_CHEM)) != 0,
        OutlinerTypeFilter::VfxAndSplines => (flags & (FLAG_VFX | FLAG_SPLINE | FLAG_SEQ)) != 0,
        OutlinerTypeFilter::Audio => (flags & FLAG_AUDIO) != 0,
        OutlinerTypeFilter::Scripts => (flags & FLAG_SCRIPT) != 0,
    }
}

/// Populate per-entity Outliner visual/filter bitmasks using sparse `hecs` archetype queries
/// (ZERO reflection calls, ZERO JSON serialization!).
fn collect_entity_component_flags(world: &GameWorld) -> HashMap<EntityId, u32> {
    let mut flags: HashMap<EntityId, u32> = HashMap::with_capacity(world.entity_count());
    macro_rules! mark {
        ($T:ty, $bit:expr) => {
            for (_, (&id, _)) in world.ecs.query::<(&EntityId, &$T)>().iter() {
                *flags.entry(id).or_insert(0) |= $bit;
            }
        };
    }
    mark!(DirectionalLightComp, FLAG_LIGHT);
    mark!(PointLightComp, FLAG_LIGHT);
    mark!(SpotLightComp, FLAG_LIGHT);
    mark!(RectLightComp, FLAG_LIGHT);
    mark!(SkyLightComp, FLAG_LIGHT);
    mark!(CameraComp, FLAG_CAMERA);
    mark!(VirtualCameraComp, FLAG_CAMERA);
    mark!(CameraBrainComp, FLAG_CAMERA);
    mark!(SequencerComp, FLAG_SEQ);
    mark!(VfxEmitterComp, FLAG_VFX);
    mark!(RibbonTrailComp, FLAG_VFX);
    mark!(SplineComp, FLAG_SPLINE);
    mark!(SplineSweepComp, FLAG_SPLINE);
    mark!(TerrainComp, FLAG_TERRAIN);
    mark!(PcgWorldComp, FLAG_PCG);
    mark!(VolumeComp, FLAG_VOLUME);
    mark!(EnvironmentFieldComp, FLAG_CHEM);
    mark!(DestructibleVoxelComp, FLAG_DESTRUCT);
    mark!(AudioSourceComp, FLAG_AUDIO);
    mark!(AudioListenerComp, FLAG_AUDIO);
    mark!(AudioRoomComp, FLAG_AUDIO);
    mark!(AudioBankComp, FLAG_AUDIO);
    mark!(CharacterControllerComp, FLAG_CHAR);
    mark!(NavAgentComp, FLAG_CHAR);
    mark!(NavGridComp, FLAG_CHAR);
    mark!(MpmBodyComp, FLAG_MPM);
    mark!(ClothSheetComp, FLAG_MPM);
    mark!(ForceFieldComp, FLAG_MPM);
    mark!(UiCanvasComp, FLAG_UI);
    mark!(PlayerInputComp, FLAG_UI);
    mark!(ScriptComp, FLAG_SCRIPT);
    mark!(AbilitySystemComp, FLAG_SCRIPT);
    mark!(VegetationComp, FLAG_VEG);
    mark!(GeoFormComp, FLAG_GEO);
    mark!(ArchBuildComp, FLAG_ARCH);
    mark!(CableAndClothComp, FLAG_CABLE);
    mark!(ProceduralSdfComp, FLAG_MESH);
    mark!(SplatAssetRefComp, FLAG_MESH);
    mark!(SpriteExtrudeComp, FLAG_MESH);
    flags
}

fn hash_str(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

fn hash_entity_set(set: &HashSet<EntityId>) -> u64 {
    let mut xor_acc = set.len() as u64;
    let mut sum_acc = 0u64;
    for &id in set {
        let m = id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        xor_acc ^= m;
        sum_acc = sum_acc.wrapping_add(m.rotate_left(17));
    }
    xor_acc ^ sum_acc.rotate_left(31)
}

fn entity_matches_self(
    world: &GameWorld,
    id: EntityId,
    flags: u32,
    needle: &str,
    filter: OutlinerTypeFilter,
) -> bool {
    if !matches_filter_flags(flags, filter) {
        return false;
    }
    if needle.is_empty() {
        return true;
    }
    if id.0.to_string().contains(needle) {
        return true;
    }
    let Some(e) = world.hecs_entity(id) else {
        return false;
    };
    if let Ok(n) = world.ecs.get::<&Name>(e) {
        if n.0.to_ascii_lowercase().contains(needle) {
            return true;
        }
    }
    if let Ok(tags) = world.ecs.get::<&Tags>(e) {
        if tags.0.iter().any(|t| t.to_ascii_lowercase().contains(needle)) {
            return true;
        }
    }
    false
}

fn compute_subtree_matches_memo(
    world: &GameWorld,
    id: EntityId,
    flags_by_id: &HashMap<EntityId, u32>,
    children_map: &HashMap<EntityId, Vec<EntityId>>,
    needle: &str,
    filter: OutlinerTypeFilter,
    depth: usize,
    memo: &mut HashMap<EntityId, bool>,
) -> bool {
    if depth > 32 {
        return false;
    }
    if let Some(&cached) = memo.get(&id) {
        return cached;
    }
    let flags = flags_by_id.get(&id).copied().unwrap_or(0);
    let mut matched = entity_matches_self(world, id, flags, needle, filter);
    if !matched {
        if let Some(kids) = children_map.get(&id) {
            for &k in kids {
                if compute_subtree_matches_memo(
                    world,
                    k,
                    flags_by_id,
                    children_map,
                    needle,
                    filter,
                    depth + 1,
                    memo,
                ) {
                    matched = true;
                    break;
                }
            }
        }
    }
    memo.insert(id, matched);
    matched
}

#[allow(clippy::too_many_arguments)]
fn flatten_outliner_rows(
    world: &GameWorld,
    id: EntityId,
    depth: u16,
    parent_row_idx: Option<usize>,
    flags_by_id: &HashMap<EntityId, u32>,
    children_map: &HashMap<EntityId, Vec<EntityId>>,
    collapsed_nodes: &HashSet<EntityId>,
    filtering: bool,
    needle: &str,
    filter: OutlinerTypeFilter,
    memo: &mut HashMap<EntityId, bool>,
    visited: &mut HashSet<EntityId>,
    out_rows: &mut Vec<OutlinerRow>,
) {
    if depth > 32 || !visited.insert(id) {
        return;
    }
    if filtering
        && !compute_subtree_matches_memo(
            world,
            id,
            flags_by_id,
            children_map,
            needle,
            filter,
            0,
            memo,
        )
    {
        return;
    }
    let child_count = children_map
        .get(&id)
        .map(|v| v.len().min(u16::MAX as usize) as u16)
        .unwrap_or(0);
    let has_children = child_count > 0;
    let flags = flags_by_id.get(&id).copied().unwrap_or(0);
    let (icon, accent, badge) = badge_from_flags(flags, has_children);
    let my_row_idx = out_rows.len();
    out_rows.push(OutlinerRow {
        id,
        depth,
        has_children,
        child_count,
        icon,
        accent,
        badge,
        parent_row_idx,
        scope_start_mask: 0,
        scope_end_mask: 0,
    });
    let is_collapsed = !filtering && collapsed_nodes.contains(&id);
    if has_children && !is_collapsed {
        if let Some(kids) = children_map.get(&id) {
            for &kid in kids {
                flatten_outliner_rows(
                    world,
                    kid,
                    depth + 1,
                    Some(my_row_idx),
                    flags_by_id,
                    children_map,
                    collapsed_nodes,
                    filtering,
                    needle,
                    filter,
                    memo,
                    visited,
                    out_rows,
                );
            }
        }
    }
}

/// Populate `scope_start_mask` and `scope_end_mask` on every flattened row so virtualized
/// rendering can paint continuous Unity-style vertical nesting guide bars in O(depth) per visible row.
fn compute_scope_guide_masks(rows: &mut [OutlinerRow]) {
    let n = rows.len();
    for i in 0..n {
        let d = rows[i].depth as usize;
        if d == 0 {
            rows[i].scope_start_mask = 0;
            rows[i].scope_end_mask = 0;
            continue;
        }
        let prev_d = if i > 0 { rows[i - 1].depth as usize } else { 0 };
        let next_d = if i + 1 < n { rows[i + 1].depth as usize } else { 0 };

        let mut start_mask = 0u64;
        for lvl in prev_d..d.min(64) {
            start_mask |= 1u64 << lvl;
        }
        let mut end_mask = 0u64;
        for lvl in next_d..d.min(64) {
            end_mask |= 1u64 << lvl;
        }
        rows[i].scope_start_mask = start_mask;
        rows[i].scope_end_mask = end_mask;
    }
}

fn is_engine_internal_entity(world: &GameWorld, id: EntityId) -> bool {
    world
        .hecs_entity(id)
        .and_then(|e| world.ecs.get::<&Name>(e).ok().map(|n| n.0.starts_with("__")))
        .unwrap_or(false)
}

fn rebuild_outliner_rows(
    world: &GameWorld,
    collapsed_nodes: &HashSet<EntityId>,
    needle: &str,
    filter: OutlinerTypeFilter,
    out_rows: &mut Vec<OutlinerRow>,
) {
    out_rows.clear();
    let entity_ids = world.entity_ids();
    let flags_by_id = collect_entity_component_flags(world);
    let mut children_map: HashMap<EntityId, Vec<EntityId>> = HashMap::new();
    let mut roots: Vec<EntityId> = Vec::new();
    for &id in entity_ids {
        // Hide internal Play-mode runtime pools (`__PhysSpark_*`, `__PhysWaterTile_*`,
        // `__PhysRibbonSeg_*`, `__ElemProj_*`, `__ElemDipOrb_*`) so Play mode never floods Outliner.
        if is_engine_internal_entity(world, id) {
            continue;
        }
        let parent = world
            .hecs_entity(id)
            .and_then(|e| world.ecs.get::<&Parent>(e).ok().map(|p| p.0));
        if let Some(pid) = parent {
            if world.hecs_entity(pid).is_some() && !is_engine_internal_entity(world, pid) {
                children_map.entry(pid).or_default().push(id);
            } else {
                roots.push(id);
            }
        } else {
            roots.push(id);
        }
    }
    let filtering = !needle.is_empty() || filter != OutlinerTypeFilter::All;
    let mut memo: HashMap<EntityId, bool> = if filtering {
        HashMap::with_capacity(entity_ids.len())
    } else {
        HashMap::new()
    };
    let mut visited: HashSet<EntityId> = HashSet::with_capacity(entity_ids.len());
    for root_id in roots {
        flatten_outliner_rows(
            world,
            root_id,
            0,
            None,
            &flags_by_id,
            &children_map,
            collapsed_nodes,
            filtering,
            needle,
            filter,
            &mut memo,
            &mut visited,
            out_rows,
        );
    }
    compute_scope_guide_masks(out_rows);
}

// ── Hierarchy Utility & Atomic Batch Builders (Shared with EditorShell) ────────

/// Filter a list of target entities down to top-level roots only (dropping any entity whose
/// ancestor is also present in `targets`) while preserving deduplicated input order.
pub fn prune_nested_targets(world: &GameWorld, targets: &[EntityId]) -> Vec<EntityId> {
    let mut unique: Vec<EntityId> = Vec::with_capacity(targets.len());
    for &id in targets {
        if world.hecs_entity(id).is_some() && !unique.contains(&id) {
            unique.push(id);
        }
    }
    unique
        .iter()
        .copied()
        .filter(|&id| {
            !unique
                .iter()
                .any(|&other| other != id && world.is_same_or_descendant(id, other))
        })
        .collect()
}

/// Decompose a 4x4 transform matrix back into SplaX `Transform` (YXZ Euler degrees),
/// matching `Transform::to_mat4` cleanly and scrubbing floating-point noise.
pub fn decompose_mat4_to_transform(m: glam::Mat4) -> Transform {
    let (scale, rot, pos) = m.to_scale_rotation_translation();
    let (ry, rx, rz) = rot.normalize().to_euler(glam::EulerRot::YXZ);
    let clean = |v: f32| {
        if !v.is_finite() || v.abs() < 1e-5 {
            0.0
        } else {
            v
        }
    };
    let clean_s = |v: f32| {
        if !v.is_finite() || v.abs() < 1e-4 {
            1.0
        } else {
            v
        }
    };
    Transform {
        pos: [clean(pos.x), clean(pos.y), clean(pos.z)],
        rot_deg: [
            clean(rx.to_degrees()),
            clean(ry.to_degrees()),
            clean(rz.to_degrees()),
        ],
        scale: [clean_s(scale.x), clean_s(scale.y), clean_s(scale.z)],
    }
}

/// Read an entity's world-space `GlobalTransform` matrix (falling back to local `Transform`).
pub fn entity_world_matrix(world: &GameWorld, id: EntityId) -> glam::Mat4 {
    let Some(e) = world.hecs_entity(id) else {
        return glam::Mat4::IDENTITY;
    };
    world
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .or_else(|_| world.ecs.get::<&Transform>(e).map(|t| t.to_mat4()))
        .unwrap_or(glam::Mat4::IDENTITY)
}

/// Compute the local `Transform` for `child_id` so that moving it under `new_parent`
/// (`None` = Root) preserves its exact world-space position, rotation, and scale.
pub fn compute_local_transform_for_new_parent(
    world: &GameWorld,
    child_id: EntityId,
    new_parent: Option<EntityId>,
) -> Transform {
    let child_world = entity_world_matrix(world, child_id);
    let parent_world = new_parent
        .map(|pid| entity_world_matrix(world, pid))
        .unwrap_or(glam::Mat4::IDENTITY);
    let local_mat = parent_world.inverse() * child_world;
    decompose_mat4_to_transform(local_mat)
}

/// Allocate a fresh unused `EntityId` cursor starting strictly above all live entities.
fn initial_free_entity_id(world: &GameWorld) -> u64 {
    world
        .entity_ids()
        .iter()
        .map(|id| id.0)
        .max()
        .unwrap_or(0)
        .saturating_add(1)
}

fn next_free_entity_id(world: &GameWorld, cursor: &mut u64) -> EntityId {
    loop {
        let cand = EntityId(*cursor);
        *cursor = cursor.saturating_add(1);
        if world.hecs_entity(cand).is_none() {
            return cand;
        }
    }
}

/// Generate a clean non-colliding sibling name (e.g. `Foo_Parent`, `Foo_Parent_2`).
fn unique_entity_name(world: &GameWorld, base: &str) -> String {
    let existing: HashSet<String> = world
        .entity_ids()
        .iter()
        .filter_map(|&id| {
            world
                .hecs_entity(id)
                .and_then(|e| world.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
        })
        .collect();
    if !existing.contains(base) {
        return base.to_string();
    }
    for idx in 2..10_000 {
        let cand = format!("{base}_{idx}");
        if !existing.contains(&cand) {
            return cand;
        }
    }
    format!("{base}_New")
}

/// Build an atomic command batch for Unity-style `Create Empty Parent`:
/// spawns a new Empty Parent at the target(s)' common parent & world pivot, then reparents
/// all top-level targets under it while preserving their exact world transforms.
/// Returns `(new_parent_id, new_parent_name, common_parent, commands)`.
pub fn build_create_empty_parent_batch(
    world: &GameWorld,
    raw_targets: &[EntityId],
) -> Option<(EntityId, String, Option<EntityId>, Vec<EngineCommand>)> {
    let targets = prune_nested_targets(world, raw_targets);
    if targets.is_empty() {
        return None;
    }

    // Common parent: if all targets share the exact same parent, place the new parent there; else Root.
    let first_parent = world.parent_of(targets[0]);
    let common_parent = if targets.iter().all(|&id| world.parent_of(id) == first_parent) {
        first_parent
    } else {
        None
    };

    // World pivot = target's world pos (single) or centroid of targets (multi).
    let mut sum = glam::Vec3::ZERO;
    for &id in &targets {
        let (_, _, wp) = entity_world_matrix(world, id).to_scale_rotation_translation();
        sum += wp;
    }
    let pivot_world = sum / (targets.len() as f32);

    let common_parent_world = common_parent
        .map(|pid| entity_world_matrix(world, pid))
        .unwrap_or(glam::Mat4::IDENTITY);
    let local_pivot = common_parent_world.inverse().transform_point3(pivot_world);
    let clean = |v: f32| if !v.is_finite() || v.abs() < 1e-5 { 0.0 } else { v };
    let parent_local_tr = Transform {
        pos: [clean(local_pivot.x), clean(local_pivot.y), clean(local_pivot.z)],
        rot_deg: [0.0, 0.0, 0.0],
        scale: [1.0, 1.0, 1.0],
    };
    let new_parent_world = common_parent_world * parent_local_tr.to_mat4();
    let new_parent_world_inv = new_parent_world.inverse();

    let base_name = if targets.len() == 1 {
        let tname = world
            .hecs_entity(targets[0])
            .and_then(|e| world.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
            .unwrap_or_else(|| format!("Entity_{}", targets[0].0));
        format!("{tname}_Parent")
    } else {
        "Group".to_string()
    };
    let parent_name = unique_entity_name(world, &base_name);

    let mut cursor = initial_free_entity_id(world);
    let new_parent_id = next_free_entity_id(world, &mut cursor);

    let mut cmds = Vec::with_capacity(1 + targets.len());
    cmds.push(EngineCommand::SpawnEntity {
        blueprint: EntityBlueprint {
            id: Some(new_parent_id),
            name: parent_name.clone(),
            parent: common_parent,
            transform: parent_local_tr,
            ..Default::default()
        },
    });

    for &tid in &targets {
        let child_world = entity_world_matrix(world, tid);
        let new_child_local = decompose_mat4_to_transform(new_parent_world_inv * child_world);
        cmds.push(EngineCommand::PatchEntity {
            id: tid,
            patch: EntityPatch {
                parent: Some(Some(new_parent_id)),
                transform: Some(new_child_local),
                ..Default::default()
            },
        });
    }

    Some((new_parent_id, parent_name, common_parent, cmds))
}

/// Build an atomic reparent batch moving `raw_targets` under `new_parent` (`None` = Root)
/// while preserving every target's exact world transform and preventing hierarchy cycles.
pub fn build_reparent_batch(
    world: &GameWorld,
    raw_targets: &[EntityId],
    new_parent: Option<EntityId>,
) -> Vec<EngineCommand> {
    let targets = prune_nested_targets(world, raw_targets);
    let mut cmds = Vec::new();
    for tid in targets {
        if world.parent_of(tid) == new_parent {
            continue;
        }
        if let Some(pid) = new_parent {
            if pid == tid || world.is_same_or_descendant(pid, tid) {
                continue;
            }
        }
        let local_tr = compute_local_transform_for_new_parent(world, tid, new_parent);
        cmds.push(EngineCommand::PatchEntity {
            id: tid,
            patch: EntityPatch {
                parent: Some(new_parent),
                transform: Some(local_tr),
                ..Default::default()
            },
        });
    }
    cmds
}

/// Recursively collect an entity's full subtree into a clipboard snapshot (DFS parent-before-child).
fn collect_subtree_dfs(
    world: &GameWorld,
    id: EntityId,
    local_parent_idx: Option<usize>,
    visited: &mut HashSet<EntityId>,
    nodes: &mut Vec<(EntityBlueprint, Option<usize>)>,
) {
    if !visited.insert(id) {
        return;
    }
    let Some(bp) = world.export_blueprint(id) else {
        return;
    };
    let my_idx = nodes.len();
    nodes.push((bp, local_parent_idx));
    for kid in world.children_of(id) {
        collect_subtree_dfs(world, kid, Some(my_idx), visited, nodes);
    }
}

/// Capture selected entities (pruned to top-level roots) and all of their descendants for Copy/Duplicate.
pub fn capture_clipboard_subtrees(
    world: &GameWorld,
    raw_targets: &[EntityId],
) -> Vec<OutlinerClipboardSubtree> {
    let roots = prune_nested_targets(world, raw_targets);
    let mut out = Vec::with_capacity(roots.len());
    let mut visited = HashSet::new();
    for root in roots {
        let mut nodes = Vec::new();
        collect_subtree_dfs(world, root, None, &mut visited, &mut nodes);
        if !nodes.is_empty() {
            out.push(OutlinerClipboardSubtree { nodes });
        }
    }
    out
}

/// Materialize copied subtrees into an atomic batch of `SpawnEntity` commands under `override_parent`.
/// When `override_parent` is `Some(parent_opt)`, every subtree root gets `parent_opt` (used by Paste / Paste as Child).
/// When `override_parent` is `None`, each subtree root keeps its original parent (used by Duplicate).
/// Returns `(spawned_root_ids, commands)`.
pub fn build_spawn_subtrees_batch(
    world: &GameWorld,
    subtrees: &[OutlinerClipboardSubtree],
    override_parent: Option<Option<EntityId>>,
    append_copy_suffix: bool,
) -> (Vec<EntityId>, Vec<EngineCommand>) {
    let mut cursor = initial_free_entity_id(world);
    let mut outline_seq = (world.entity_count() as u16).saturating_add(15);
    let mut spawned_roots = Vec::with_capacity(subtrees.len());
    let mut cmds = Vec::new();

    for tree in subtrees {
        if tree.nodes.is_empty() {
            continue;
        }
        let mut assigned_ids: Vec<EntityId> = Vec::with_capacity(tree.nodes.len());
        for (idx, (orig_bp, local_parent)) in tree.nodes.iter().enumerate() {
            let new_id = next_free_entity_id(world, &mut cursor);
            assigned_ids.push(new_id);

            let mut bp = orig_bp.clone();
            bp.id = Some(new_id);
            if idx == 0 {
                spawned_roots.push(new_id);
                if let Some(p_override) = override_parent {
                    bp.parent = p_override;
                }
                if append_copy_suffix {
                    bp.name = format!("{}_Copy", bp.name);
                }
            } else if let Some(pi) = local_parent {
                bp.parent = assigned_ids.get(*pi).copied();
            }
            if let Some(mut m) = bp.get_comp::<PixelMaterialComp>("material") {
                m.outline_group_id = outline_seq.min(60000);
                outline_seq = outline_seq.saturating_add(1);
                bp.set_comp("material", &m);
            }
            cmds.push(EngineCommand::SpawnEntity { blueprint: bp });
        }
    }

    (spawned_roots, cmds)
}

/// Build an atomic command batch deleting `raw_targets` AND all of their descendants (children first).
pub fn build_delete_subtrees_batch(
    world: &GameWorld,
    raw_targets: &[EntityId],
) -> Vec<EngineCommand> {
    fn collect_postorder(
        world: &GameWorld,
        id: EntityId,
        visited: &mut HashSet<EntityId>,
        out: &mut Vec<EntityId>,
    ) {
        if !visited.insert(id) || world.hecs_entity(id).is_none() {
            return;
        }
        for kid in world.children_of(id) {
            collect_postorder(world, kid, visited, out);
        }
        out.push(id);
    }

    let roots = prune_nested_targets(world, raw_targets);
    let mut visited = HashSet::new();
    let mut to_delete = Vec::new();
    for root in roots {
        collect_postorder(world, root, &mut visited, &mut to_delete);
    }
    to_delete
        .into_iter()
        .map(|id| EngineCommand::DeleteEntity { id })
        .collect()
}

/// Build an atomic command batch to unpack a parent entity: move all direct children up to its
/// own parent while preserving exact world transforms, then delete ONLY the parent entity itself.
/// Returns `(parent_name, child_count, commands)`.
pub fn build_unpack_parent_batch(
    world: &GameWorld,
    parent_id: EntityId,
) -> Option<(String, usize, Vec<EngineCommand>)> {
    let e = world.hecs_entity(parent_id)?;
    let parent_name = world
        .ecs
        .get::<&Name>(e)
        .map(|n| n.0.clone())
        .unwrap_or_else(|_| format!("Entity_{}", parent_id.0));
    let grand_parent = world.parent_of(parent_id);
    let children = world.children_of(parent_id);
    let child_count = children.len();
    let mut cmds = Vec::with_capacity(child_count + 1);
    for kid in children {
        let local_tr = compute_local_transform_for_new_parent(world, kid, grand_parent);
        cmds.push(EngineCommand::PatchEntity {
            id: kid,
            patch: EntityPatch {
                parent: Some(grand_parent),
                transform: Some(local_tr),
                ..Default::default()
            },
        });
    }
    cmds.push(EngineCommand::DeleteEntity { id: parent_id });
    Some((parent_name, child_count, cmds))
}

/// Compute a clean camera focus target (center + suggested distance) for an entity and its subtree.
pub fn compute_entity_focus_target(world: &GameWorld, root_id: EntityId) -> Option<(glam::Vec3, f32)> {
    fn gather_positions(
        world: &GameWorld,
        id: EntityId,
        visited: &mut HashSet<EntityId>,
        min_p: &mut glam::Vec3,
        max_p: &mut glam::Vec3,
        count: &mut usize,
    ) {
        if !visited.insert(id) || world.hecs_entity(id).is_none() {
            return;
        }
        let (scale, _, wp) = entity_world_matrix(world, id).to_scale_rotation_translation();
        let approx_r = scale.abs().max_element().clamp(0.4, 25.0) * 0.5;
        let r_vec = glam::Vec3::splat(approx_r);
        *min_p = min_p.min(wp - r_vec);
        *max_p = max_p.max(wp + r_vec);
        *count += 1;
        for kid in world.children_of(id) {
            gather_positions(world, kid, visited, min_p, max_p, count);
        }
    }

    world.hecs_entity(root_id)?;
    let mut min_p = glam::Vec3::splat(f32::INFINITY);
    let mut max_p = glam::Vec3::splat(f32::NEG_INFINITY);
    let mut count = 0usize;
    let mut visited = HashSet::new();
    gather_positions(world, root_id, &mut visited, &mut min_p, &mut max_p, &mut count);
    if count == 0 || !min_p.is_finite() || !max_p.is_finite() {
        return None;
    }
    let center = (min_p + max_p) * 0.5;
    let radius = ((max_p - min_p).length() * 0.5).max(0.8);
    let dist = (radius * 2.8).clamp(2.5, 45.0);
    Some((center, dist))
}

/// Collect all descendants of `root_id` (excluding `root_id` itself) in DFS order.
fn collect_descendants(world: &GameWorld, root_id: EntityId, out: &mut Vec<EntityId>) {
    fn walk(world: &GameWorld, id: EntityId, visited: &mut HashSet<EntityId>, out: &mut Vec<EntityId>) {
        for kid in world.children_of(id) {
            if visited.insert(kid) {
                out.push(kid);
                walk(world, kid, visited, out);
            }
        }
    }
    let mut visited = HashSet::new();
    visited.insert(root_id);
    walk(world, root_id, &mut visited, out);
}

fn expand_subtree(world: &GameWorld, root_id: EntityId, collapsed_nodes: &mut HashSet<EntityId>) {
    collapsed_nodes.remove(&root_id);
    let mut desc = Vec::new();
    collect_descendants(world, root_id, &mut desc);
    for d in desc {
        collapsed_nodes.remove(&d);
    }
}

fn collapse_subtree(world: &GameWorld, root_id: EntityId, collapsed_nodes: &mut HashSet<EntityId>) {
    if !world.children_of(root_id).is_empty() {
        collapsed_nodes.insert(root_id);
    }
    let mut desc = Vec::new();
    collect_descendants(world, root_id, &mut desc);
    for d in desc {
        if !world.children_of(d).is_empty() {
            collapsed_nodes.insert(d);
        }
    }
}

fn collapse_all_parents(world: &GameWorld, collapsed_nodes: &mut HashSet<EntityId>) {
    for &id in world.entity_ids() {
        if !world.children_of(id).is_empty() {
            collapsed_nodes.insert(id);
        }
    }
}

const OUTLINER_LEFT_PAD: f32 = 8.0;
const OUTLINER_INDENT_STEP: f32 = 21.0;
const OUTLINER_CHEVRON_W: f32 = 12.0;
const OUTLINER_ICON_GAP: f32 = 2.5;
const OUTLINER_ICON_SZ: f32 = 13.5;
const OUTLINER_ROW_H: f32 = 23.0;
const OUTLINER_EYE_W: f32 = 20.0;
const OUTLINER_BADGE_W: f32 = 34.0;

#[inline]
fn outliner_chevron_left(row_left: f32, depth: usize) -> f32 {
    row_left + OUTLINER_LEFT_PAD + (depth as f32) * OUTLINER_INDENT_STEP
}

#[inline]
fn outliner_icon_left(row_left: f32, depth: usize) -> f32 {
    outliner_chevron_left(row_left, depth) + OUTLINER_CHEVRON_W + OUTLINER_ICON_GAP
}

/// Center X of the vertical nesting guide bar for ancestor level `lvl`:
/// aligned directly beneath the parent row's icon while staying clear of the next level's foldout arrow.
#[inline]
fn outliner_guide_x(row_left: f32, lvl: usize) -> f32 {
    (outliner_icon_left(row_left, lvl) + OUTLINER_ICON_SZ * 0.5).round()
}

/// Paint a crisp small framed button inside a custom single-response row (zero click-stealing!).
#[allow(clippy::too_many_arguments)]
fn paint_compact_card_button(
    painter: &egui::Painter,
    rect: egui::Rect,
    label: &str,
    font_size: f32,
    hovered: bool,
    enabled: bool,
    danger: bool,
    accent_amber: bool,
) {
    let (fill, border, fg) = if !enabled {
        (
            Color32::from_rgba_unmultiplied(36, 40, 50, 120),
            theme::BORDER_SUBTLE,
            theme::TEXT_MUTED,
        )
    } else if danger {
        if hovered {
            (
                Color32::from_rgba_unmultiplied(212, 68, 68, 92),
                theme::ERROR_RED,
                Color32::WHITE,
            )
        } else {
            (
                Color32::from_rgb(42, 48, 60),
                theme::BORDER_STRONG,
                theme::TEXT_PRIMARY,
            )
        }
    } else if accent_amber {
        if hovered {
            (
                Color32::from_rgba_unmultiplied(236, 168, 52, 72),
                theme::PAUSE_AMBER,
                Color32::WHITE,
            )
        } else {
            (
                Color32::from_rgba_unmultiplied(236, 168, 52, 34),
                theme::PAUSE_AMBER.gamma_multiply(0.85),
                theme::PAUSE_AMBER,
            )
        }
    } else if hovered {
        (
            theme::ACCENT_BLUE_DIM,
            theme::ACCENT_BLUE,
            Color32::WHITE,
        )
    } else {
        (
            Color32::from_rgb(40, 46, 58),
            theme::BORDER_SUBTLE,
            theme::TEXT_PRIMARY,
        )
    };
    painter.rect_filled(rect, CornerRadius::same(3), fill);
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0_f32, border),
        egui::StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(font_size),
        fg,
    );
}

/// Draw a compact Unity-style background (inactive/collapsed) open scene bar inside Outliner.
/// Uses single-rect allocation + manual sub-rect hit-testing so `context_menu` never steals clicks.
fn draw_outliner_background_scene_bar(
    ui: &mut Ui,
    slot: &OpenSceneSummary,
    is_playing: bool,
    open_count: usize,
    scene_list_state: &mut SceneListUiState,
    scene_list_actions: &mut SceneListActions,
) {
    let emerald = Color32::from_rgb(58, 204, 146);
    let avail_w = ui.available_width().max(160.0);
    let (rect, resp) = ui.allocate_exact_size(vec2(avail_w, 24.0), Sense::click());
    let ptr = ui.input(|i| i.pointer.hover_pos());
    let hovered = resp.hovered();

    let bg = if hovered {
        Color32::from_rgb(35, 42, 54)
    } else {
        Color32::from_rgb(26, 30, 39)
    };
    ui.painter().rect_filled(rect, CornerRadius::same(3), bg);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0_f32, theme::BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );
    ui.painter().rect_filled(
        egui::Rect::from_min_max(rect.min, pos2(rect.left() + 2.5, rect.bottom())),
        CornerRadius::ZERO,
        emerald,
    );

    // Prominent small square framed Close (`×`) button on the right (always clearly boxed!)
    let close_rect = egui::Rect::from_center_size(
        pos2(rect.right() - 13.0, rect.center().y),
        vec2(18.0, 18.0),
    );
    let close_hovered = hovered && ptr.map_or(false, |p| close_rect.contains(p));
    paint_compact_card_button(
        ui.painter(),
        close_rect,
        "×",
        12.5,
        close_hovered,
        true,
        true,
        false,
    );

    // Count + optional Unsaved label to the left of the Close square box
    let mut right_cursor = close_rect.left() - 6.0;
    let count_galley = ui.painter().layout_no_wrap(
        format!("({})", slot.entity_count),
        egui::FontId::proportional(10.0),
        theme::TEXT_MUTED,
    );
    let count_w = count_galley.size().x;
    ui.painter().galley(
        pos2(right_cursor - count_w, rect.center().y - count_galley.size().y * 0.5),
        count_galley,
        theme::TEXT_MUTED,
    );
    right_cursor -= count_w + 6.0;

    if slot.dirty {
        let unsaved_galley = ui.painter().layout_no_wrap(
            t("scene_list.unsaved") /* Unsaved */.to_string(),
            egui::FontId::proportional(9.5),
            theme::PAUSE_AMBER,
        );
        let uw = unsaved_galley.size().x;
        ui.painter().galley(
            pos2(right_cursor - uw, rect.center().y - unsaved_galley.size().y * 0.5),
            unsaved_galley,
            theme::PAUSE_AMBER,
        );
        right_cursor -= uw + 6.0;
    }

    // Left: collapsed triangle + scene icon + clipped scene name
    let tri_rect = egui::Rect::from_center_size(
        pos2(rect.left() + 12.0, rect.center().y),
        vec2(9.0, 9.0),
    );
    paint_icon(ui.painter(), tri_rect, IconKind::TriangleRight, theme::TEXT_MUTED);
    let icon_rect = egui::Rect::from_center_size(
        pos2(rect.left() + 26.0, rect.center().y),
        vec2(12.5, 12.5),
    );
    paint_icon(ui.painter(), icon_rect, IconKind::Scene, emerald);

    let title_left = icon_rect.right() + 5.0;
    let title_rect = egui::Rect::from_min_max(
        pos2(title_left, rect.top() + 2.0),
        pos2(right_cursor.max(title_left + 20.0), rect.bottom() - 2.0),
    );
    let title = if slot.dirty {
        format!("{} *", slot.name)
    } else {
        slot.name.clone()
    };
    let title_col = if hovered && !close_hovered {
        Color32::WHITE
    } else {
        theme::TEXT_PRIMARY
    };
    let title_galley = ui
        .painter()
        .layout_no_wrap(title, egui::FontId::proportional(11.5), title_col);
    ui.painter().with_clip_rect(title_rect).galley(
        pos2(title_rect.left(), title_rect.center().y - title_galley.size().y * 0.5),
        title_galley,
        title_col,
    );

    if resp.clicked() {
        let click_pos = resp.interact_pointer_pos().or(ptr);
        if click_pos.map_or(false, |p| close_rect.contains(p)) {
            if slot.dirty {
                scene_list_state.pending_confirm = Some(PendingSceneTransition::CloseOpenScene {
                    id: slot.id,
                    name: slot.name.clone(),
                });
            } else {
                scene_list_actions.close_open_scene = Some(slot.id);
            }
        } else {
            scene_list_actions.switch_open_scene = Some(slot.id);
        }
    }

    let tip = if close_hovered {
        t("scene_list.close_btn") /* Close */
    } else {
        t("outliner.scene_card.background_hint") /* Click to switch to this scene (unsaved edits preserved) */
    };
    resp.on_hover_text(tip).context_menu(|ui| {
        ui.label(egui::RichText::new(&slot.name).strong());
        ui.separator();
        if ui
            .button(t("outliner.scene_card.switch_to") /* Switch to Scene */)
            .clicked()
        {
            scene_list_actions.switch_open_scene = Some(slot.id);
            ui.close_menu();
        }
        if ui
            .button(t("scene_list.close_btn") /* Close */)
            .clicked()
        {
            if slot.dirty {
                scene_list_state.pending_confirm = Some(PendingSceneTransition::CloseOpenScene {
                    id: slot.id,
                    name: slot.name.clone(),
                });
            } else {
                scene_list_actions.close_open_scene = Some(slot.id);
            }
            ui.close_menu();
        }
        if !is_playing
            && open_count > 1
            && ui
                .button(t("outliner.scene_card.close_others") /* Close Other Open Scenes */)
                .clicked()
        {
            scene_list_actions.close_other_open_scenes = Some(slot.id);
            ui.close_menu();
        }
    });
}

/// Draw the slim single-row Unity-style Active Scene Status Card directly on top of the active
/// scene's entities inside Outliner. Uses single-rect allocation + manual sub-rect hit-testing
/// so Save / Save As / Close buttons and right-click context menu all work cleanly without conflict.
#[allow(clippy::too_many_arguments)]
fn draw_outliner_active_scene_card(
    ui: &mut Ui,
    host: &EngineHost,
    slot: &OpenSceneSummary,
    open_count: usize,
    is_playing: bool,
    active_collapsed: &mut bool,
    scene_list_state: &mut SceneListUiState,
    scene_list_actions: &mut SceneListActions,
) {
    let project_root = host.project.vfs.project_root().map(Path::to_path_buf);
    let subtitle = slot.display_subtitle(project_root.as_deref());

    let avail_w = ui.available_width().max(160.0);
    let (card_rect, card_resp) = ui.allocate_exact_size(vec2(avail_w, 26.0), Sense::click());
    let ptr = ui.input(|i| i.pointer.hover_pos());
    let hovered = card_resp.hovered();

    ui.painter().rect_filled(
        card_rect,
        CornerRadius::same(4),
        Color32::from_rgb(31, 36, 46),
    );
    ui.painter().rect_stroke(
        card_rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, theme::ACCENT_BLUE.gamma_multiply(0.55)),
        egui::StrokeKind::Inside,
    );
    ui.painter().rect_filled(
        egui::Rect::from_min_max(
            pos2(card_rect.left(), card_rect.top() + 2.0),
            pos2(card_rect.left() + 3.0, card_rect.bottom() - 2.0),
        ),
        CornerRadius::same(1),
        theme::ACCENT_BLUE,
    );

    // Layout right-aligned compact action buttons cleanly inside the slim 26px bar
    let mut right_cursor = card_rect.right() - 5.0;
    let btn_h = 18.0_f32;
    let cy = card_rect.center().y;

    // 1. Close button: when collapsed, draw a prominent 18x18 framed square box (`×`);
    //    when expanded, draw a compact framed `Close` / `关闭` button.
    let close_label = if *active_collapsed {
        "×"
    } else {
        t("scene_list.close_btn") /* Close */
    };
    let close_w = if *active_collapsed {
        18.0_f32
    } else {
        let g = ui.painter().layout_no_wrap(
            close_label.to_string(),
            egui::FontId::proportional(10.5),
            Color32::WHITE,
        );
        (g.size().x + 10.0).max(28.0)
    };
    let btn_close_rect = egui::Rect::from_min_size(
        pos2(right_cursor - close_w, cy - btn_h * 0.5),
        vec2(close_w, btn_h),
    );
    right_cursor = btn_close_rect.left() - 4.0;

    // 2. Save As button
    let save_as_label = t("scene_list.save_as_btn") /* Save As */;
    let save_as_w = (ui
        .painter()
        .layout_no_wrap(
            save_as_label.to_string(),
            egui::FontId::proportional(10.5),
            Color32::WHITE,
        )
        .size()
        .x
        + 10.0)
        .max(36.0);
    let btn_save_as_rect = egui::Rect::from_min_size(
        pos2(right_cursor - save_as_w, cy - btn_h * 0.5),
        vec2(save_as_w, btn_h),
    );
    right_cursor = btn_save_as_rect.left() - 4.0;

    // 3. Save button
    let save_label = t("scene_list.save_btn") /* Save */;
    let save_w = (ui
        .painter()
        .layout_no_wrap(
            save_label.to_string(),
            egui::FontId::proportional(10.5),
            Color32::WHITE,
        )
        .size()
        .x
        + 10.0)
        .max(30.0);
    let btn_save_rect = egui::Rect::from_min_size(
        pos2(right_cursor - save_w, cy - btn_h * 0.5),
        vec2(save_w, btn_h),
    );
    right_cursor = btn_save_rect.left() - 6.0;

    let close_hov = !is_playing && hovered && ptr.map_or(false, |p| btn_close_rect.contains(p));
    let save_as_hov = !is_playing && hovered && ptr.map_or(false, |p| btn_save_as_rect.contains(p));
    let save_hov = !is_playing && hovered && ptr.map_or(false, |p| btn_save_rect.contains(p));

    paint_compact_card_button(
        ui.painter(),
        btn_close_rect,
        close_label,
        if *active_collapsed { 12.5 } else { 10.5 },
        close_hov,
        !is_playing,
        true,
        false,
    );
    paint_compact_card_button(
        ui.painter(),
        btn_save_as_rect,
        save_as_label,
        10.5,
        save_as_hov,
        !is_playing,
        false,
        false,
    );
    paint_compact_card_button(
        ui.painter(),
        btn_save_rect,
        save_label,
        10.5,
        save_hov,
        !is_playing,
        false,
        slot.dirty,
    );

    // Compact `(N)` entity count + optional `Active` badge (when multi-open) to the left of buttons
    if right_cursor > card_rect.left() + 145.0 {
        let count_galley = ui.painter().layout_no_wrap(
            format!("({})", slot.entity_count),
            egui::FontId::proportional(10.0),
            theme::TEXT_MUTED,
        );
        let cw = count_galley.size().x;
        ui.painter().galley(
            pos2(right_cursor - cw, cy - count_galley.size().y * 0.5),
            count_galley,
            theme::TEXT_MUTED,
        );
        right_cursor -= cw + 5.0;
    }

    if open_count > 1 && right_cursor > card_rect.left() + 130.0 {
        let active_txt = t("outliner.scene_card.active_badge") /* Active */;
        let g = ui.painter().layout_no_wrap(
            active_txt.to_string(),
            egui::FontId::proportional(9.5),
            Color32::WHITE,
        );
        let pw = g.size().x + 8.0;
        let pill = egui::Rect::from_min_size(pos2(right_cursor - pw, cy - 7.5), vec2(pw, 15.0));
        ui.painter()
            .rect_filled(pill, CornerRadius::same(3), theme::ACCENT_BLUE);
        ui.painter().galley(
            pos2(pill.center().x - g.size().x * 0.5, cy - g.size().y * 0.5),
            g,
            Color32::WHITE,
        );
        right_cursor -= pw + 5.0;
    }

    // Left: foldout triangle + scene icon + clipped bold title (+ `*` if dirty)
    let fold_rect = egui::Rect::from_center_size(pos2(card_rect.left() + 12.0, cy), vec2(14.0, 16.0));
    let fold_hov = hovered && ptr.map_or(false, |p| fold_rect.contains(p));
    paint_icon(
        ui.painter(),
        egui::Rect::from_center_size(fold_rect.center(), vec2(9.0, 9.0)),
        if *active_collapsed {
            IconKind::TriangleRight
        } else {
            IconKind::TriangleDown
        },
        if fold_hov {
            Color32::WHITE
        } else {
            theme::TEXT_SECONDARY
        },
    );
    let icon_rect = egui::Rect::from_center_size(pos2(card_rect.left() + 26.5, cy), vec2(13.0, 13.0));
    paint_icon(ui.painter(), icon_rect, IconKind::Scene, theme::ACCENT_BLUE);

    let title_left = icon_rect.right() + 5.0;
    let title_rect = egui::Rect::from_min_max(
        pos2(title_left, card_rect.top() + 2.0),
        pos2(right_cursor.max(title_left + 20.0), card_rect.bottom() - 2.0),
    );
    let title = if slot.dirty {
        format!("{} *", slot.name)
    } else {
        slot.name.clone()
    };
    let title_col = if slot.dirty {
        theme::PAUSE_AMBER
    } else {
        Color32::WHITE
    };
    let title_galley = ui
        .painter()
        .layout_no_wrap(title, egui::FontId::proportional(11.5), title_col);
    ui.painter().with_clip_rect(title_rect).galley(
        pos2(title_rect.left(), cy - title_galley.size().y * 0.5),
        title_galley,
        title_col,
    );

    // Handle click cleanly across Save / Save As / Close / Foldout
    if card_resp.clicked() {
        let click_pos = card_resp.interact_pointer_pos().or(ptr);
        if !is_playing && click_pos.map_or(false, |p| btn_close_rect.contains(p)) {
            if slot.dirty {
                scene_list_state.pending_confirm = Some(PendingSceneTransition::CloseOpenScene {
                    id: slot.id,
                    name: slot.name.clone(),
                });
            } else {
                scene_list_actions.close_open_scene = Some(slot.id);
            }
        } else if !is_playing && click_pos.map_or(false, |p| btn_save_as_rect.contains(p)) {
            let safe = sanitize_scene_file_stem(&slot.name);
            let mut dlg = rfd::FileDialog::new()
                .set_file_name(format!("{safe}.ron"))
                .add_filter(t("menu.ron_scene") /* RON Scene */, &["ron"]);
            if let Some(ref root) = project_root {
                let sdir = root.join(&host.project.manifest.paths.scenes);
                if sdir.is_dir() {
                    dlg = dlg.set_directory(sdir);
                }
            }
            if let Some(p) = dlg.save_file() {
                scene_list_actions.save_scene_as_ron = Some(p);
            }
        } else if !is_playing && click_pos.map_or(false, |p| btn_save_rect.contains(p)) {
            scene_list_actions.save_current_scene = true;
        } else {
            *active_collapsed = !*active_collapsed;
        }
    }

    let hover_tip = if close_hov {
        t("scene_list.close_btn") /* Close */.to_string()
    } else if save_as_hov {
        t("scene_list.save_as_btn") /* Save As */.to_string()
    } else if save_hov {
        t("scene_list.save_btn") /* Save */.to_string()
    } else {
        subtitle.clone()
    };

    // Context menu on the active scene card (New / Open / Save / Save As / Revert / Close / Close Others)
    card_resp.on_hover_text(hover_tip).context_menu(|ui| {
        ui.label(egui::RichText::new(&slot.name).strong());
        ui.small(&subtitle);
        ui.separator();
        if !is_playing && ui.button(t("scene_list.new_btn") /* + New */).clicked() {
            scene_list_state.open_new_scene_dialog();
            ui.close_menu();
        }
        if !is_playing && ui.button(t("scene_list.open_btn") /* Open... */).clicked() {
            let mut dlg = rfd::FileDialog::new()
                .add_filter(t("menu.ron_scene") /* RON Scene */, &["ron", "json"]);
            if let Some(ref root) = project_root {
                let sdir = root.join(&host.project.manifest.paths.scenes);
                if sdir.is_dir() {
                    dlg = dlg.set_directory(sdir);
                }
            }
            if let Some(p) = dlg.pick_file() {
                scene_list_actions.open_scene_replace = false;
                scene_list_actions.open_scene_path = Some(p);
            }
            ui.close_menu();
        }
        ui.separator();
        if !is_playing && ui.button(t("scene_list.save_btn") /* Save */).clicked() {
            scene_list_actions.save_current_scene = true;
            ui.close_menu();
        }
        if !is_playing && ui.button(t("scene_list.save_as_btn") /* Save As */).clicked() {
            let safe = sanitize_scene_file_stem(&slot.name);
            let mut dlg = rfd::FileDialog::new()
                .set_file_name(format!("{safe}.ron"))
                .add_filter(t("menu.ron_scene") /* RON Scene */, &["ron"]);
            if let Some(ref root) = project_root {
                let sdir = root.join(&host.project.manifest.paths.scenes);
                if sdir.is_dir() {
                    dlg = dlg.set_directory(sdir);
                }
            }
            if let Some(p) = dlg.save_file() {
                scene_list_actions.save_scene_as_ron = Some(p);
            }
            ui.close_menu();
        }
        let can_revert = slot.path.is_some() || slot.uri.starts_with("res://");
        if !is_playing
            && can_revert
            && ui
                .button(t("outliner.scene_card.revert") /* Revert to Saved */)
                .clicked()
        {
            if slot.dirty {
                scene_list_state.pending_confirm = Some(PendingSceneTransition::RevertScene);
            } else {
                scene_list_actions.revert_current_scene = true;
            }
            ui.close_menu();
        }
        ui.separator();
        if !is_playing && ui.button(t("scene_list.close_btn") /* Close */).clicked() {
            if slot.dirty {
                scene_list_state.pending_confirm = Some(PendingSceneTransition::CloseOpenScene {
                    id: slot.id,
                    name: slot.name.clone(),
                });
            } else {
                scene_list_actions.close_open_scene = Some(slot.id);
            }
            ui.close_menu();
        }
        if !is_playing
            && open_count > 1
            && ui
                .button(t("outliner.scene_card.close_others") /* Close Other Open Scenes */)
                .clicked()
        {
            scene_list_actions.close_other_open_scenes = Some(slot.id);
            ui.close_menu();
        }
    });
}

/// Draw the Object List (Outliner) panel with Unity-style multi-scene status cards,
/// vertical nesting guide bars, crisp vector icons, inline F2 rename, and context menus.
#[allow(clippy::too_many_arguments)]
pub fn draw_world_outliner(
    ui: &mut Ui,
    host: &EngineHost,
    selected_entity: &mut Option<EntityId>,
    collapsed_nodes: &mut HashSet<EntityId>,
    state: &mut OutlinerUiState,
    open_scenes: &[OpenSceneSummary],
    scene_list_state: &mut SceneListUiState,
    scene_list_actions: &mut SceneListActions,
    dragged_asset_uri: Option<&str>,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> OutlinerActions {
    let mut actions = OutlinerActions::default();
    let is_playing = host.mode.is_playing();
    let world = host.active_world();
    let entity_count = world
        .entity_ids()
        .iter()
        .filter(|&&id| !is_engine_internal_entity(world, id))
        .count();

    // ── Header Bar: Search + Filter + Quick Add ──
    ui.horizontal(|ui| {
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        let clear_w = if state.search.is_empty() { 0.0 } else { 22.0 };
        let search_w = (ui.available_width() - 134.0 - clear_w).max(60.0);
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width(search_w)
                .hint_text(t("outliner.search_outliner") /* Search Outliner... */),
        );
        if !state.search.is_empty()
            && ui
                .small_button("×")
                .on_hover_text(t("outliner.clear_search") /* Clear search */)
                .clicked()
        {
            state.search.clear();
        }
        egui::ComboBox::from_id_salt("outliner_type_filter")
            .width(84.0)
            .selected_text(state.filter.label())
            .show_ui(ui, |ui| {
                for &f in OutlinerTypeFilter::ALL {
                    ui.selectable_value(&mut state.filter, f, f.label());
                }
            });
        ui.add_enabled_ui(!is_playing, |ui| {
            ui.menu_button("+", |ui| {
                draw_quick_add_actor_menu_contents(
                    ui,
                    entity_count,
                    *selected_entity,
                    &mut state.quick_add_search,
                    commands_out,
                );
            })
            .response
            .on_hover_text(t("outliner.quick_add_actor") /* Quick Add Actor */);
        });
    });

    // Keep multi_selected pruned to live entities in O(|multi_selected|) with ZERO HashSet allocation!
    state.multi_selected.retain(|&id| world.hecs_entity(id).is_some());
    if let Some(sel) = *selected_entity {
        if state.multi_selected.is_empty() && world.hecs_entity(sel).is_some() {
            state.multi_selected.push(sel);
        }
    } else {
        state.multi_selected.clear();
    }

    // Multi-Select Batch Action Toolbar (appears when 2+ entities are selected via Ctrl/Shift+Click)
    if state.multi_selected.len() >= 2 && !is_playing {
        let sel_count = state.multi_selected.len();
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(tf("outliner.sel_count_selected", &[("sel_count", &sel_count)]) /* {sel_count} selected: */)
                    .size(11.0)
                    .strong()
                    .color(theme::ACCENT_BLUE),
            );
            if ui
                .small_button(t("outliner.create_empty_parent") /* Create Empty Parent */)
                .clicked()
            {
                actions.create_empty_parent = Some(state.multi_selected.clone());
            }
            if ui
                .small_button(t("outliner.csg_union") /* ⊕ CSG Union */)
                .on_hover_text(t("outliner.group_selected_sdf_entities_into") /* Group selected SDF entities into a 1-click CSG Union container */)
                .clicked()
            {
                actions.create_csg_group =
                    Some((state.multi_selected.clone(), engine_splat::sdf::CsgOp::Union));
            }
            if ui
                .small_button(t("outliner.csg_sub") /* ⊖ CSG Sub */)
                .on_hover_text(t("outliner.group_selected_entities_second_subtracting") /* Group selected entities with second+ subtracting from first */)
                .clicked()
            {
                actions.create_csg_group =
                    Some((state.multi_selected.clone(), engine_splat::sdf::CsgOp::Subtract));
            }
            if ui
                .small_button(t("outliner.csg_intersect") /* ⊗ CSG Intersect */)
                .on_hover_text(t("outliner.group_selected_entities_csg_intersection") /* Group selected entities with CSG Intersection */)
                .clicked()
            {
                actions.create_csg_group =
                    Some((state.multi_selected.clone(), engine_splat::sdf::CsgOp::Intersect));
            }
            if ui
                .small_button("×")
                .on_hover_text(t("outliner.clear_multi_selection") /* Clear multi-selection */)
                .clicked()
            {
                state.multi_selected.clear();
                if let Some(sel) = *selected_entity {
                    state.multi_selected.push(sel);
                }
            }
        });
    }

    // Clear stale drag if pointer released anywhere
    if ui.input(|i| !i.pointer.any_down() && !i.pointer.any_released()) {
        state.dragged_entity = None;
    }

    // Rebuild cached flattened rows ONLY when scene structure (`metadata_version`), search/filter,
    // or collapse state changes. Zero `list_entities(None)` JSON and zero Play-mode periodic churn!
    let entity_ids = world.entity_ids();
    let recent_log = host.bus.recent_log();
    let cache_key = OutlinerCacheKey {
        is_playing,
        metadata_version: world.metadata_version(),
        entity_count,
        first_id: entity_ids.first().map(|id| id.0).unwrap_or(0),
        last_id: entity_ids.last().map(|id| id.0).unwrap_or(0),
        last_cmd_id: recent_log.last().map(|e| e.id).unwrap_or(0),
        cmd_log_len: recent_log.len(),
        can_undo: host.bus.can_undo(),
        can_redo: host.bus.can_redo(),
        filter: state.filter,
        search_hash: hash_str(state.search.trim()),
        collapsed_hash: hash_entity_set(collapsed_nodes),
    };
    if state.force_rebuild || state.cached_key.as_ref() != Some(&cache_key) {
        let needle = state.search.trim().to_ascii_lowercase();
        rebuild_outliner_rows(
            world,
            collapsed_nodes,
            &needle,
            state.filter,
            &mut state.cached_rows,
        );
        state.cached_key = Some(cache_key);
        state.force_rebuild = false;
        if is_playing {
            state.last_play_rebuild = Some(Instant::now());
        }
    }

    let filtering = !state.search.trim().is_empty() || state.filter != OutlinerTypeFilter::All;
    let total_rows = state.cached_rows.len();

    // ── Column Header Bar (Item Label | Expand/Collapse | Type | Eye) + Drop-to-Root Target ──
    let (hdr_rect, hdr_resp) =
        ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::click());
    let hdr_unparent_hover = !is_playing && state.dragged_entity.is_some() && hdr_resp.hovered();
    ui.painter().rect_filled(
        hdr_rect,
        CornerRadius::same(2),
        if hdr_unparent_hover {
            Color32::from_rgba_unmultiplied(45, 127, 249, 60)
        } else {
            theme::BG_WINDOW
        },
    );
    ui.painter().line_segment(
        [
            pos2(hdr_rect.left(), hdr_rect.bottom()),
            pos2(hdr_rect.right(), hdr_rect.bottom()),
        ],
        Stroke::new(
            1.0_f32,
            if hdr_unparent_hover {
                theme::ACCENT_BLUE
            } else {
                theme::BORDER_SUBTLE
            },
        ),
    );
    let header_title = if hdr_unparent_hover {
        t("outliner.drop_to_unparent") /* Drop to move to Root */.to_string()
    } else if filtering {
        tf(
            "outliner.filtered_count_label",
            &[("shown", &total_rows), ("total", &entity_count)],
        ) /* Item Label ({shown} / {total}) */
    } else {
        tf(
            "outliner.item_label_entity_count",
            &[("entity_count", &entity_count)],
        ) /* Item Label ({entity_count}) */
    };
    ui.painter().text(
        pos2(hdr_rect.left() + 8.0, hdr_rect.center().y),
        egui::Align2::LEFT_CENTER,
        header_title,
        egui::FontId::proportional(11.0),
        if hdr_unparent_hover {
            Color32::WHITE
        } else {
            theme::TEXT_MUTED
        },
    );

    // Header right columns: Expand/Collapse micro buttons, Type label, Eye icon
    let hdr_eye_rect = egui::Rect::from_center_size(
        pos2(hdr_rect.right() - 13.0, hdr_rect.center().y),
        Vec2::splat(11.0),
    );
    paint_icon(
        ui.painter(),
        hdr_eye_rect,
        IconKind::Eye,
        theme::TEXT_MUTED.gamma_multiply(0.75),
    );
    ui.painter().text(
        pos2(hdr_rect.right() - OUTLINER_EYE_W - 8.0, hdr_rect.center().y),
        egui::Align2::RIGHT_CENTER,
        t("outliner.type") /* Type */,
        egui::FontId::proportional(11.0),
        theme::TEXT_MUTED,
    );
    // Tiny Expand All / Collapse All icon buttons to the left of "Type"
    let hdr_collapse_rect = egui::Rect::from_center_size(
        pos2(
            hdr_rect.right() - OUTLINER_EYE_W - OUTLINER_BADGE_W - 14.0,
            hdr_rect.center().y,
        ),
        Vec2::splat(15.0),
    );
    let hdr_expand_rect = egui::Rect::from_center_size(
        pos2(hdr_collapse_rect.left() - 10.0, hdr_rect.center().y),
        Vec2::splat(15.0),
    );
    let hdr_ptr = ui.input(|i| i.pointer.hover_pos());
    let exp_hov = hdr_ptr.map(|p| hdr_expand_rect.contains(p)).unwrap_or(false) && hdr_resp.hovered();
    let col_hov = hdr_ptr.map(|p| hdr_collapse_rect.contains(p)).unwrap_or(false) && hdr_resp.hovered();
    if exp_hov {
        ui.painter().rect_filled(hdr_expand_rect, CornerRadius::same(2), theme::BG_HOVER);
    }
    if col_hov {
        ui.painter().rect_filled(hdr_collapse_rect, CornerRadius::same(2), theme::BG_HOVER);
    }
    paint_icon(
        ui.painter(),
        hdr_expand_rect.shrink(2.0),
        IconKind::ExpandAll,
        if exp_hov { Color32::WHITE } else { theme::TEXT_MUTED },
    );
    paint_icon(
        ui.painter(),
        hdr_collapse_rect.shrink(2.0),
        IconKind::CollapseAll,
        if col_hov { Color32::WHITE } else { theme::TEXT_MUTED },
    );
    if hdr_resp.clicked() {
        let click_pos = hdr_resp.interact_pointer_pos().or(hdr_ptr);
        if click_pos.map(|p| hdr_expand_rect.contains(p)).unwrap_or(false) {
            collapsed_nodes.clear();
            state.force_rebuild = true;
        } else if click_pos.map(|p| hdr_collapse_rect.contains(p)).unwrap_or(false) {
            collapse_all_parents(world, collapsed_nodes);
            state.force_rebuild = true;
        }
    }
    let hdr_resp = if exp_hov {
        hdr_resp.on_hover_text(t("outliner.expand_all") /* Expand All */)
    } else if col_hov {
        hdr_resp.on_hover_text(t("outliner.collapse_all") /* Collapse All */)
    } else {
        hdr_resp
    };
    let _ = hdr_resp;
    if hdr_unparent_hover && ui.input(|i| i.pointer.any_released()) {
        if let Some(src) = state.dragged_entity.take() {
            let drag_targets = dragged_entity_targets(state, src);
            actions.reparent_entities = Some((drag_targets, None));
            state.force_rebuild = true;
        }
    }

    // Build highlighted ancestor scope set (every selected entity + all its ancestors) so
    // the vertical nesting guide bar for the active branch lights up cleanly like Unity/VS Code.
    let mut highlighted_scopes: HashSet<EntityId> = HashSet::new();
    for &sid in &state.multi_selected {
        let mut cur = Some(sid);
        for _ in 0..34 {
            let Some(cid) = cur else { break };
            if !highlighted_scopes.insert(cid) {
                break;
            }
            cur = world.parent_of(cid);
        }
    }
    if let Some(sel) = *selected_entity {
        let mut cur = Some(sel);
        for _ in 0..34 {
            let Some(cid) = cur else { break };
            if !highlighted_scopes.insert(cid) {
                break;
            }
            cur = world.parent_of(cid);
        }
    }

    let dragging_script = dragged_asset_uri
        .map(|u| u.to_ascii_lowercase().ends_with(".luau") || u.to_ascii_lowercase().ends_with(".lua"))
        .unwrap_or(false);
    let row_h = OUTLINER_ROW_H;

    // ── Unity-Style Multi-Scene Status Cards (Pinned Right Above Corresponding Scene Hierarchy) ──
    if open_scenes.is_empty() {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(Color32::from_rgb(31, 35, 44))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(egui::Margin::symmetric(8, 6))
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .show(ui, |ui| {
                ui.style_mut().interaction.selectable_labels = false;
                ui.horizontal(|ui| {
                    draw_inline_icon(ui, 13.5, IconKind::Scene, theme::TEXT_MUTED);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(t("scene_list.no_scene_open") /* No Scene Open */)
                                .strong()
                                .color(theme::TEXT_MUTED),
                        )
                        .selectable(false),
                    );
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            !is_playing,
                            egui::Button::new(t("scene_list.new_btn") /* + New */).small(),
                        )
                        .clicked()
                    {
                        scene_list_state.open_new_scene_dialog();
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
                        if let Some(root) = host.project.vfs.project_root() {
                            let sdir = root.join(&host.project.manifest.paths.scenes);
                            if sdir.is_dir() {
                                dlg = dlg.set_directory(sdir);
                            }
                        }
                        if let Some(p) = dlg.pick_file() {
                            scene_list_actions.open_scene_replace = false;
                            scene_list_actions.open_scene_path = Some(p);
                        }
                    }
                });
            });
        return actions;
    }

    let active_idx = open_scenes.iter().position(|s| s.is_active).unwrap_or(0);
    let leading_scenes = &open_scenes[..active_idx];
    let active_scene = &open_scenes[active_idx];
    let trailing_scenes = &open_scenes[active_idx + 1..];

    ui.add_space(3.0);
    if open_scenes.len() > 1 {
        ui.horizontal(|ui| {
            ui.style_mut().interaction.selectable_labels = false;
            ui.add_space(4.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(tf(
                        "outliner.scene_card.open_scenes_count",
                        &[("count", &open_scenes.len())],
                    ) /* {count} Open Scenes */)
                    .size(10.0)
                    .color(theme::TEXT_MUTED),
                )
                .selectable(false),
            );
        });
        ui.add_space(1.0);
    }
    for bg in leading_scenes {
        draw_outliner_background_scene_bar(
            ui,
            bg,
            is_playing,
            open_scenes.len(),
            scene_list_state,
            scene_list_actions,
        );
        ui.add_space(2.0);
    }

    draw_outliner_active_scene_card(
        ui,
        host,
        active_scene,
        open_scenes.len(),
        is_playing,
        &mut state.active_scene_collapsed,
        scene_list_state,
        scene_list_actions,
    );
    ui.add_space(2.0);

    let trailing_reserve = if trailing_scenes.is_empty() {
        0.0
    } else {
        (trailing_scenes.len() as f32) * 26.0 + 6.0
    };

    if state.active_scene_collapsed {
        let (col_rect, col_resp) =
            ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::click());
        ui.painter().text(
            pos2(col_rect.left() + 18.0, col_rect.center().y),
            egui::Align2::LEFT_CENTER,
            tf(
                "outliner.scene_card.collapsed_hint",
                &[("count", &entity_count)],
            ) /* Scene collapsed (click to expand {count} objects) */,
            egui::FontId::proportional(11.0),
            if col_resp.hovered() {
                theme::ACCENT_BLUE
            } else {
                theme::TEXT_MUTED
            },
        );
        if col_resp.clicked() {
            state.active_scene_collapsed = false;
        }
    } else {
        ui.scope(|ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let mut scroll = egui::ScrollArea::vertical()
                .id_salt("ue5_outliner_scroll")
                .auto_shrink([false, false]);
            if trailing_reserve > 0.0 {
                scroll = scroll.max_height((ui.available_height() - trailing_reserve).max(60.0));
            }
            if total_rows == 0 {
                let scroll_out = scroll.show(ui, |ui| {
                    let empty_h = ui.available_height().max(80.0);
                    let (empty_rect, empty_resp) =
                        ui.allocate_exact_size(vec2(ui.available_width(), empty_h), Sense::click());
                    ui.painter().text(
                        pos2(empty_rect.center().x, empty_rect.top() + 26.0),
                        egui::Align2::CENTER_CENTER,
                        if filtering {
                            t("outliner.no_matching_entities") /* No matching entities. */
                        } else {
                            t("outliner.no_entities_scene_click_above") /* No entities in scene (click + above to add actors). */
                        },
                        egui::FontId::proportional(12.0),
                        theme::TEXT_MUTED,
                    );
                    empty_resp.context_menu(|ui| {
                        draw_empty_space_context_menu(
                            ui,
                            world,
                            entity_count,
                            is_playing,
                            state,
                            collapsed_nodes,
                            &mut actions,
                        );
                    });
                });
                let _ = scroll_out;
            } else {
                let scroll_out = scroll.show_rows(ui, row_h, total_rows, |ui, row_range| {
                    for row_idx in row_range {
                        let row = state.cached_rows[row_idx];
                        let mut active_guide_mask = 0u64;
                        let mut p_idx = row.parent_row_idx;
                        while let Some(pi) = p_idx {
                            let prow = state.cached_rows[pi];
                            if prow.depth < 64 && highlighted_scopes.contains(&prow.id) {
                                active_guide_mask |= 1u64 << prow.depth;
                            }
                            p_idx = prow.parent_row_idx;
                        }
                        draw_outliner_row(
                            ui,
                            world,
                            row,
                            row_idx,
                            row_h,
                            active_guide_mask,
                            filtering,
                            dragging_script,
                            state,
                            selected_entity,
                            collapsed_nodes,
                            dragged_asset_uri,
                            is_playing,
                            commands_out,
                            &mut actions,
                        );
                    }
                });

                // Empty space below the last visible row: click to deselect, drop to unparent to Root,
                // or right-click to open Unity-style scene creation menu!
                let rows_bottom = scroll_out.inner_rect.top()
                    + (total_rows as f32) * row_h
                    - scroll_out.state.offset.y;
                let empty_top = rows_bottom.max(scroll_out.inner_rect.top());
                if empty_top + 4.0 < scroll_out.inner_rect.bottom() {
                    let empty_rect = egui::Rect::from_min_max(
                        pos2(scroll_out.inner_rect.left(), empty_top),
                        scroll_out.inner_rect.max,
                    );
                    let empty_resp = ui.interact(
                        empty_rect,
                        ui.id().with("outliner_empty_space_zone"),
                        Sense::click(),
                    );
                    if empty_resp.clicked() {
                        *selected_entity = None;
                        state.multi_selected.clear();
                        state.renaming = None;
                    }
                    let drop_root_hover =
                        !is_playing && state.dragged_entity.is_some() && empty_resp.hovered();
                    if drop_root_hover {
                        ui.painter().line_segment(
                            [
                                pos2(empty_rect.left() + 6.0, empty_rect.top() + 2.0),
                                pos2(empty_rect.right() - 6.0, empty_rect.top() + 2.0),
                            ],
                            Stroke::new(2.0_f32, theme::ACCENT_BLUE),
                        );
                        ui.painter().text(
                            pos2(empty_rect.center().x, (empty_rect.top() + 18.0).min(empty_rect.center().y)),
                            egui::Align2::CENTER_CENTER,
                            t("outliner.drop_to_unparent") /* Drop to move to Root */,
                            egui::FontId::proportional(11.0),
                            theme::ACCENT_BLUE,
                        );
                        if ui.input(|i| i.pointer.any_released()) {
                            if let Some(src) = state.dragged_entity.take() {
                                let drag_targets = dragged_entity_targets(state, src);
                                actions.reparent_entities = Some((drag_targets, None));
                                state.force_rebuild = true;
                            }
                        }
                    }
                    empty_resp.context_menu(|ui| {
                        draw_empty_space_context_menu(
                            ui,
                            world,
                            entity_count,
                            is_playing,
                            state,
                            collapsed_nodes,
                            &mut actions,
                        );
                    });
                }
            }
        });
    }

    if !trailing_scenes.is_empty() {
        ui.add_space(3.0);
        for bg in trailing_scenes {
            draw_outliner_background_scene_bar(
                ui,
                bg,
                is_playing,
                open_scenes.len(),
                scene_list_state,
                scene_list_actions,
            );
            ui.add_space(2.0);
        }
    }

    // Floating drag ghost pill while dragging entity(ies) for reparenting
    if let Some(drag_id) = state.dragged_entity {
        if let Some(ptr) = ui.ctx().pointer_interact_pos() {
            let drag_targets = dragged_entity_targets(state, drag_id);
            let ghost_text = if drag_targets.len() >= 2 {
                tf(
                    "outliner.selected_count_header",
                    &[("count", &drag_targets.len())],
                ) /* {count} Objects Selected */
            } else {
                world
                    .hecs_entity(drag_id)
                    .and_then(|e| world.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
                    .unwrap_or_else(|| format!("Entity_{}", drag_id.0))
            };
            let painter = ui.ctx().layer_painter(egui::LayerId::new(
                egui::Order::Tooltip,
                ui.id().with("outliner_drag_ghost_layer"),
            ));
            let font_id = egui::FontId::proportional(11.5);
            let galley = painter.layout_no_wrap(ghost_text, font_id, Color32::WHITE);
            let pill_min = ptr + vec2(14.0, 10.0);
            let pill_size = galley.size() + vec2(16.0, 8.0);
            let pill_rect = egui::Rect::from_min_size(pill_min, pill_size);
            painter.rect(
                pill_rect,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(28, 56, 104, 235),
                Stroke::new(1.0_f32, theme::ACCENT_BLUE),
                egui::StrokeKind::Inside,
            );
            painter.galley(pill_rect.min + vec2(8.0, 4.0), galley, Color32::WHITE);
        }
    }

    actions
}

fn dragged_entity_targets(state: &OutlinerUiState, drag_src: EntityId) -> Vec<EntityId> {
    if state.multi_selected.len() >= 2 && state.multi_selected.contains(&drag_src) {
        state.multi_selected.clone()
    } else {
        vec![drag_src]
    }
}

/// Draw the Unity-style right-click menu for empty space in the Object List.
fn draw_empty_space_context_menu(
    ui: &mut Ui,
    world: &GameWorld,
    entity_count: usize,
    is_playing: bool,
    state: &mut OutlinerUiState,
    collapsed_nodes: &mut HashSet<EntityId>,
    actions: &mut OutlinerActions,
) {
    ui.set_min_width(185.0);
    ui.add_enabled_ui(!is_playing, |ui| {
        if ui
            .button(t("outliner.create_empty") /* Create Empty */)
            .clicked()
        {
            actions.create_empty = Some((None, "Empty".to_string()));
            ui.close_menu();
        }
        ui.menu_button(
            t("outliner.create_object_submenu") /* Create Object */,
            |ui| {
                draw_create_object_submenu(ui, entity_count, None, actions);
            },
        );
        ui.separator();
        ui.add_enabled_ui(!state.clipboard.is_empty(), |ui| {
            if ui
                .button(t("outliner.paste_ctrl_v") /* Paste (Ctrl+V) */)
                .clicked()
            {
                actions.paste_clipboard = Some(None);
                ui.close_menu();
            }
        });
    });
    ui.separator();
    if ui
        .button(t("outliner.expand_all") /* Expand All */)
        .clicked()
    {
        collapsed_nodes.clear();
        state.force_rebuild = true;
        ui.close_menu();
    }
    if ui
        .button(t("outliner.collapse_all") /* Collapse All */)
        .clicked()
    {
        collapse_all_parents(world, collapsed_nodes);
        state.force_rebuild = true;
        ui.close_menu();
    }
}

/// Categorized Unity-style `Create Object ▸` submenu spawning actors under `target_parent` (`None` = Root).
fn draw_create_object_submenu(
    ui: &mut Ui,
    entity_count: usize,
    target_parent: Option<EntityId>,
    actions: &mut OutlinerActions,
) {
    ui.set_min_width(190.0);
    let catalog = actor_catalog();
    for &cat in ActorCategory::ALL {
        ui.menu_button(cat.label(), |ui| {
            ui.set_min_width(200.0);
            for tmpl in catalog.iter().filter(|a| a.category == cat) {
                if draw_actor_menu_row(
                    ui,
                    tmpl.icon,
                    cat.color(),
                    tmpl.display_label(),
                    tmpl.display_description(),
                ) {
                    let mut bp = (tmpl.build)(entity_count, target_parent);
                    bp.parent = target_parent;
                    if target_parent.is_some() {
                        bp.transform.pos = [0.0, 0.0, 0.0];
                    }
                    actions.spawn_actor_blueprint = Some((bp, target_parent));
                    ui.close_menu();
                }
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_outliner_row(
    ui: &mut Ui,
    world: &GameWorld,
    row: OutlinerRow,
    row_idx: usize,
    row_h: f32,
    active_guide_mask: u64,
    filtering: bool,
    dragging_script: bool,
    state: &mut OutlinerUiState,
    selected_entity: &mut Option<EntityId>,
    collapsed_nodes: &mut HashSet<EntityId>,
    dragged_asset_uri: Option<&str>,
    is_playing: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
    actions: &mut OutlinerActions,
) {
    let id = row.id;
    let Some(e) = world.hecs_entity(id) else {
        return;
    };
    let ent_name = world
        .ecs
        .get::<&Name>(e)
        .map(|n| n.0.clone())
        .unwrap_or_else(|_| format!("Entity_{}", id.0));
    let ent_active = world.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
    let ent_active_in_hierarchy = world.is_entity_effective_active(e);
    let ent_parent = world.ecs.get::<&Parent>(e).ok().map(|p| p.0);

    let is_collapsed = !filtering && collapsed_nodes.contains(&id);
    let is_primary_selected = *selected_entity == Some(id);
    let is_multi_selected = state.multi_selected.contains(&id);
    let is_selected = is_primary_selected || is_multi_selected;
    let (icon, accent, badge) = (row.icon, row.accent, row.badge);

    let avail_w = ui.available_width();
    let (row_rect, row_resp) =
        ui.allocate_exact_size(vec2(avail_w, row_h), Sense::click_and_drag());

    // Compute pixel-aligned sub-rects inside `row_rect`
    let depth_usize = (row.depth as usize).min(63);
    let indent_x = outliner_chevron_left(row_rect.left(), depth_usize);
    let chevron_rect = egui::Rect::from_min_size(
        pos2(indent_x, row_rect.top()),
        vec2(OUTLINER_CHEVRON_W, row_h),
    );
    let icon_left = outliner_icon_left(row_rect.left(), depth_usize);
    let icon_rect = egui::Rect::from_center_size(
        pos2(icon_left + OUTLINER_ICON_SZ * 0.5, row_rect.center().y),
        Vec2::splat(OUTLINER_ICON_SZ),
    );
    let eye_rect = egui::Rect::from_center_size(
        pos2(row_rect.right() - 13.0, row_rect.center().y),
        Vec2::splat(18.0),
    );
    let badge_right = row_rect.right() - OUTLINER_EYE_W - 8.0;
    let name_left = icon_rect.right() + 5.5;
    let name_right = (if badge.is_empty() {
        eye_rect.left() - 6.0
    } else {
        badge_right - OUTLINER_BADGE_W
    })
    .max(name_left + 20.0);
    let name_rect = egui::Rect::from_min_max(
        pos2(name_left, row_rect.top() + 1.0),
        pos2(name_right, row_rect.bottom() - 1.0),
    );

    let pointer_pos = ui.input(|i| i.pointer.hover_pos());
    let chevron_hovered = row.has_children
        && pointer_pos.map(|p| chevron_rect.contains(p)).unwrap_or(false)
        && row_resp.hovered();
    let eye_hovered = !is_playing
        && pointer_pos.map(|p| eye_rect.contains(p)).unwrap_or(false)
        && row_resp.hovered();

    // Begin Outliner entity drag for drag-reparenting (outside chevron / eye micro-targets)
    if !is_playing && row_resp.drag_started() {
        let start_pos = row_resp.interact_pointer_pos().or(pointer_pos);
        let on_ctrl = start_pos
            .map(|p| (row.has_children && chevron_rect.contains(p)) || eye_rect.contains(p))
            .unwrap_or(false);
        if !on_ctrl {
            if !is_selected {
                state.multi_selected.clear();
                state.multi_selected.push(id);
                *selected_entity = Some(id);
            }
            state.dragged_entity = Some(id);
        }
    }
    let entity_drop_hover = !is_playing
        && state
            .dragged_entity
            .map(|src| {
                let targets = dragged_entity_targets(state, src);
                !targets.is_empty()
                    && targets
                        .iter()
                        .all(|&t| t != id && !world.is_same_or_descendant(id, t))
            })
            .unwrap_or(false)
        && row_resp.hovered();

    let script_drop_hover = dragging_script && row_resp.hovered() && !is_playing;

    // ── 1. Row Background & Selection Accent Strip ──
    let bg = if script_drop_hover {
        Color32::from_rgb(76, 42, 128)
    } else if entity_drop_hover {
        Color32::from_rgba_unmultiplied(45, 127, 249, 68)
    } else if is_primary_selected {
        theme::ACCENT_BLUE_DIM
    } else if is_multi_selected {
        Color32::from_rgb(28, 60, 108)
    } else if row_resp.hovered() {
        theme::BG_HOVER
    } else if row_idx % 2 == 1 {
        Color32::from_rgb(26, 29, 36)
    } else {
        Color32::TRANSPARENT
    };
    if bg != Color32::TRANSPARENT {
        ui.painter().rect_filled(row_rect, CornerRadius::ZERO, bg);
    }
    if is_selected {
        ui.painter().rect_filled(
            egui::Rect::from_min_max(row_rect.min, pos2(row_rect.left() + 2.5, row_rect.bottom())),
            CornerRadius::ZERO,
            if is_primary_selected {
                theme::ACCENT_BLUE
            } else {
                theme::ACCENT_BLUE.gamma_multiply(0.75)
            },
        );
    }
    if entity_drop_hover {
        ui.painter().rect_stroke(
            row_rect,
            CornerRadius::same(2),
            Stroke::new(1.4_f32, theme::ACCENT_BLUE),
            egui::StrokeKind::Inside,
        );
        if ui.input(|i| i.pointer.any_released()) {
            if let Some(src) = state.dragged_entity.take() {
                let drag_targets = dragged_entity_targets(state, src);
                collapsed_nodes.remove(&id);
                actions.reparent_entities = Some((drag_targets, Some(id)));
                state.force_rebuild = true;
            }
        }
    }
    if script_drop_hover {
        ui.painter().rect_stroke(
            row_rect,
            CornerRadius::same(2),
            Stroke::new(1.2_f32, theme::CAT_SCRIPT),
            egui::StrokeKind::Inside,
        );
        if ui.input(|i| i.pointer.any_released()) {
            if let Some(uri) = dragged_asset_uri {
                actions.attach_script_uri = Some((id, uri.to_string()));
            }
        }
    }

    // ── 2. Unity-Style Vertical Nesting Scope Guide Bars ("嵌套包括线") ──
    // Aligned dead-center beneath each ancestor's icon (keeping foldout arrows untouched on the left).
    let guide_idle_col = Color32::from_rgba_unmultiplied(156, 170, 194, 112);
    let guide_active_col = Color32::from_rgba_unmultiplied(120, 182, 255, 220);
    for lvl in 0..depth_usize {
        let is_active_branch = (active_guide_mask & (1u64 << lvl)) != 0;
        let is_start = (row.scope_start_mask & (1u64 << lvl)) != 0;
        let is_end = (row.scope_end_mask & (1u64 << lvl)) != 0;
        let gx = outliner_guide_x(row_rect.left(), lvl);
        let half_w = if is_active_branch { 1.0_f32 } else { 0.75_f32 };
        let y_top = if is_start {
            row_rect.top() + 1.0
        } else {
            row_rect.top()
        };
        let y_bot = if is_end {
            row_rect.bottom() - 3.5
        } else {
            row_rect.bottom()
        };
        if y_bot > y_top {
            let rounding = CornerRadius {
                nw: if is_start { 1 } else { 0 },
                ne: if is_start { 1 } else { 0 },
                sw: if is_end { 1 } else { 0 },
                se: if is_end { 1 } else { 0 },
            };
            ui.painter().rect_filled(
                egui::Rect::from_min_max(pos2(gx - half_w, y_top), pos2(gx + half_w, y_bot)),
                rounding,
                if is_active_branch {
                    guide_active_col
                } else {
                    guide_idle_col
                },
            );
        }
    }

    // ── 3. Crisp Vector Foldout Triangle (Zero Font Tofu Boxes) ──
    if row.has_children {
        if chevron_hovered {
            ui.painter().rect_filled(
                egui::Rect::from_center_size(chevron_rect.center(), Vec2::splat(12.0)),
                CornerRadius::same(3),
                Color32::from_rgba_unmultiplied(255, 255, 255, 24),
            );
        }
        let tri_kind = if is_collapsed {
            IconKind::TriangleRight
        } else {
            IconKind::TriangleDown
        };
        let tri_col = if chevron_hovered || is_selected {
            Color32::WHITE
        } else {
            theme::TEXT_SECONDARY
        };
        paint_icon(
            ui.painter(),
            egui::Rect::from_center_size(chevron_rect.center(), Vec2::splat(9.5)),
            tri_kind,
            tri_col,
        );
    }

    // ── 4. Type Vector Icon ──
    let icon_color = if ent_active_in_hierarchy {
        accent
    } else {
        theme::TEXT_MUTED
    };
    paint_icon(ui.painter(), icon_rect, icon, icon_color);

    // ── 5. Inline F2 Rename Input OR Clipped Non-Blocking Name Paint ──
    let is_renaming = state
        .renaming
        .as_ref()
        .map(|(eid, _)| *eid == id)
        .unwrap_or(false);
    if is_renaming {
        let just_started = state.renaming_just_started;
        state.renaming_just_started = false;
        if let Some((_, ref mut draft)) = state.renaming {
            let mut rename_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(name_rect)
                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
            );
            let output = egui::TextEdit::singleline(draft)
                .desired_width(name_rect.width().max(60.0))
                .margin(egui::Margin::symmetric(4, 1))
                .show(&mut rename_ui);
            let te = output.response;
            if just_started {
                te.request_focus();
                let mut te_state = output.state;
                te_state.cursor.set_char_range(Some(egui::text::CCursorRange::two(
                    egui::text::CCursor::new(0),
                    egui::text::CCursor::new(draft.chars().count()),
                )));
                te_state.store(rename_ui.ctx(), te.id);
            }
            let enter = rename_ui.input(|i| i.key_pressed(egui::Key::Enter));
            let esc = rename_ui.input(|i| i.key_pressed(egui::Key::Escape));
            if esc {
                state.renaming = None;
            } else if !just_started && (enter || te.lost_focus()) {
                let new_name = draft.trim().to_string();
                if !new_name.is_empty() && new_name != ent_name {
                    commands_out.push((
                        EngineCommand::PatchEntity {
                            id,
                            patch: EntityPatch {
                                name: Some(new_name),
                                ..Default::default()
                            },
                        },
                        None,
                    ));
                    state.force_rebuild = true;
                }
                state.renaming = None;
            }
        }
    } else {
        let name_col = if is_selected {
            Color32::WHITE
        } else if ent_active_in_hierarchy {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        let mut job = egui::text::LayoutJob::single_section(
            ent_name.clone(),
            egui::TextFormat::simple(egui::FontId::proportional(12.5), name_col),
        );
        if is_collapsed && row.child_count > 0 {
            job.append(
                &format!("  ({})", row.child_count),
                0.0,
                egui::TextFormat::simple(
                    egui::FontId::proportional(10.5),
                    if is_selected {
                        Color32::from_rgba_unmultiplied(215, 232, 255, 200)
                    } else {
                        theme::TEXT_MUTED
                    },
                ),
            );
        }
        job.wrap = egui::text::TextWrapping {
            max_rows: 1,
            break_anywhere: true,
            overflow_character: Some('…'),
            max_width: name_rect.width().max(16.0),
        };
        let galley = ui.painter().layout_job(job);
        let text_pos = pos2(name_rect.left(), row_rect.center().y - galley.size().y * 0.5);
        ui.painter()
            .with_clip_rect(name_rect)
            .galley(text_pos, galley, name_col);
    }

    // ── 6. Right Columns: Type Badge + Eye Visibility Toggle ──
    if !badge.is_empty() {
        let badge_col = if ent_active_in_hierarchy {
            accent.gamma_multiply(0.88)
        } else {
            theme::TEXT_MUTED
        };
        ui.painter().text(
            pos2(badge_right, row_rect.center().y),
            egui::Align2::RIGHT_CENTER,
            badge_display_label(badge),
            egui::FontId::proportional(9.5),
            badge_col,
        );
    }
    let eye_kind = if ent_active {
        IconKind::Eye
    } else {
        IconKind::EyeOff
    };
    let eye_col = if !ent_active {
        theme::ERROR_RED
    } else if !ent_active_in_hierarchy {
        Color32::from_rgba_unmultiplied(150, 158, 172, 110)
    } else if eye_hovered {
        Color32::WHITE
    } else if row_resp.hovered() || is_selected {
        theme::TEXT_SECONDARY
    } else {
        Color32::from_rgba_unmultiplied(140, 150, 165, 85)
    };
    if eye_hovered {
        ui.painter().rect_filled(eye_rect, CornerRadius::same(3), theme::BG_HOVER);
    }
    paint_icon(ui.painter(), eye_rect.shrink(2.5), eye_kind, eye_col);

    // ── 7. Unified Row Interaction (Click, Double-Click, Right-Click on ANY Pixel) ──
    if row_resp.clicked() {
        let click_pos = row_resp.interact_pointer_pos().or(pointer_pos);
        if row.has_children && click_pos.map(|p| chevron_rect.contains(p)).unwrap_or(false) {
            let alt_held = ui.input(|i| i.modifiers.alt);
            if alt_held {
                if is_collapsed {
                    expand_subtree(world, id, collapsed_nodes);
                } else {
                    collapse_subtree(world, id, collapsed_nodes);
                }
            } else if is_collapsed {
                collapsed_nodes.remove(&id);
            } else {
                collapsed_nodes.insert(id);
            }
            state.force_rebuild = true;
        } else if !is_playing && click_pos.map(|p| eye_rect.contains(p)).unwrap_or(false) {
            commands_out.push((
                EngineCommand::PatchEntity {
                    id,
                    patch: EntityPatch {
                        active: Some(!ent_active),
                        ..Default::default()
                    },
                },
                None,
            ));
        } else {
            let (ctrl, shift) =
                ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
            if shift {
                if let Some(anchor) = *selected_entity {
                    if let Some(anchor_idx) = state.cached_rows.iter().position(|r| r.id == anchor) {
                        let (lo, hi) = if anchor_idx <= row_idx {
                            (anchor_idx, row_idx)
                        } else {
                            (row_idx, anchor_idx)
                        };
                        state.multi_selected.clear();
                        for r in &state.cached_rows[lo..=hi] {
                            state.multi_selected.push(r.id);
                        }
                    } else {
                        state.multi_selected.clear();
                        state.multi_selected.push(id);
                    }
                } else {
                    state.multi_selected.clear();
                    state.multi_selected.push(id);
                }
                *selected_entity = Some(id);
            } else if ctrl {
                if let Some(pos) = state.multi_selected.iter().position(|&x| x == id) {
                    if state.multi_selected.len() > 1 {
                        state.multi_selected.remove(pos);
                    }
                } else {
                    state.multi_selected.push(id);
                }
                *selected_entity = Some(id);
            } else {
                state.multi_selected.clear();
                state.multi_selected.push(id);
                *selected_entity = Some(id);
            }
        }
    }

    if row_resp.double_clicked() && !is_playing {
        let click_pos = row_resp.interact_pointer_pos().or(pointer_pos);
        let on_ctrl = click_pos
            .map(|p| (row.has_children && chevron_rect.contains(p)) || eye_rect.contains(p))
            .unwrap_or(false);
        if !on_ctrl {
            state.begin_rename(id, ent_name.clone());
        }
    }

    // Right-clicking an unselected row selects it first (like Unity); right-clicking a row
    // already inside a multi-selection preserves the entire multi-selection for batch actions!
    if row_resp.secondary_clicked() && !is_selected {
        state.multi_selected.clear();
        state.multi_selected.push(id);
        *selected_entity = Some(id);
    }

    let row_resp = if eye_hovered {
        let tip = if !ent_active {
            t("outliner.show_entity") /* Show Entity */
        } else if !ent_active_in_hierarchy {
            t("outliner.hidden_by_parent") /* Hidden by parent (click to toggle self) */
        } else {
            t("outliner.hide_entity") /* Hide Entity */
        };
        row_resp.on_hover_text(tip)
    } else {
        row_resp
    };

    // ── 8. Full-Row Unity-Style Right-Click Context Menu ──
    let entity_count = world.entity_count();
    row_resp.context_menu(|ui| {
        ui.set_min_width(210.0);
        let sel_targets: Vec<EntityId> =
            if state.multi_selected.len() >= 2 && state.multi_selected.contains(&id) {
                state.multi_selected.clone()
            } else {
                vec![id]
            };
        let multi = sel_targets.len() >= 2;
        if multi {
            ui.label(
                egui::RichText::new(tf(
                    "outliner.selected_count_header",
                    &[("count", &sel_targets.len())],
                ) /* {count} Objects Selected */)
                .strong()
                .color(theme::ACCENT_BLUE),
            );
        } else {
            ui.label(egui::RichText::new(format!("#{} {}", id.0, ent_name)).strong());
        }
        ui.separator();

        // ── Section 1: Clipboard & Edit (Unity top section) ──
        ui.add_enabled_ui(!is_playing, |ui| {
            if ui
                .button(t("outliner.copy_ctrl_c") /* Copy (Ctrl+C) */)
                .clicked()
            {
                let copied = capture_clipboard_subtrees(world, &sel_targets);
                let count = copied.len();
                state.clipboard = copied;
                if count > 0 {
                    actions.status_message = Some(tf(
                        "shell.copied_entities_status",
                        &[("count", &count)],
                    ) /* Copied {count} object(s) to clipboard */);
                }
                ui.close_menu();
            }
            ui.add_enabled_ui(!state.clipboard.is_empty(), |ui| {
                if ui
                    .button(t("outliner.paste_ctrl_v") /* Paste (Ctrl+V) */)
                    .clicked()
                {
                    actions.paste_clipboard = Some(ent_parent);
                    ui.close_menu();
                }
                if ui
                    .button(t("outliner.paste_as_child") /* Paste as Child */)
                    .clicked()
                {
                    collapsed_nodes.remove(&id);
                    actions.paste_clipboard = Some(Some(id));
                    ui.close_menu();
                }
            });
            if ui
                .button(t("outliner.duplicate_ctrl_d") /* Duplicate (Ctrl+D) */)
                .clicked()
            {
                actions.duplicate_entities = Some(sel_targets.clone());
                ui.close_menu();
            }
            if !multi
                && ui
                    .button(t("outliner.rename_f2") /* Rename (F2) */)
                    .clicked()
            {
                state.begin_rename(id, ent_name.clone());
                ui.close_menu();
            }
            ui.separator();

            // ── Section 2: Unity Hierarchy Operations (Create Parent / Child / Object / Unparent) ──
            if ui
                .button(
                    egui::RichText::new(
                        t("outliner.create_empty_parent") /* Create Empty Parent */,
                    )
                    .strong(),
                )
                .clicked()
            {
                actions.create_empty_parent = Some(sel_targets.clone());
                ui.close_menu();
            }
            if !multi
                && ui
                    .button(t("outliner.create_child_empty") /* Create Child Empty */)
                    .clicked()
            {
                collapsed_nodes.remove(&id);
                actions.create_empty = Some((Some(id), format!("{ent_name}_Child")));
                ui.close_menu();
            }
            if ui
                .button(t("outliner.create_empty") /* Create Empty */)
                .clicked()
            {
                actions.create_empty = Some((ent_parent, "Empty".to_string()));
                ui.close_menu();
            }
            ui.menu_button(
                t("outliner.create_object_submenu") /* Create Object */,
                |ui| {
                    let parent_target = if multi { ent_parent } else { Some(id) };
                    if let Some(pid) = parent_target {
                        collapsed_nodes.remove(&pid);
                    }
                    draw_create_object_submenu(ui, entity_count, parent_target, actions);
                },
            );

            let any_has_parent = sel_targets.iter().any(|&tid| world.parent_of(tid).is_some());
            if any_has_parent
                && ui
                    .button(t("outliner.unparent_to_root") /* Unparent to Root */)
                    .clicked()
            {
                actions.reparent_entities = Some((sel_targets.clone(), None));
                state.force_rebuild = true;
                ui.close_menu();
            }
            if !multi
                && row.has_children
                && ui
                    .button(
                        t("outliner.unpack_parent_keep_children") /* Unpack Parent (Keep Children) */,
                    )
                    .clicked()
            {
                actions.unpack_parent = Some(id);
                state.force_rebuild = true;
                ui.close_menu();
            }
        });

        // ── Section 3: Selection, Tree Folding & Viewport Focus ──
        ui.separator();
        if ui
            .button(t("outliner.focus_in_viewport_f") /* Focus in Viewport (F) */)
            .clicked()
        {
            *selected_entity = Some(id);
            actions.focus_selected = true;
            actions.focus_entity = Some(id);
            ui.close_menu();
        }
        if row.has_children {
            if ui
                .button(t("outliner.select_children") /* Select Children */)
                .clicked()
            {
                expand_subtree(world, id, collapsed_nodes);
                let mut desc = Vec::new();
                collect_descendants(world, id, &mut desc);
                if !desc.is_empty() {
                    *selected_entity = Some(desc[0]);
                    state.multi_selected = desc;
                }
                state.force_rebuild = true;
                ui.close_menu();
            }
            if ui
                .button(t("outliner.expand_children") /* Expand Children */)
                .clicked()
            {
                expand_subtree(world, id, collapsed_nodes);
                state.force_rebuild = true;
                ui.close_menu();
            }
            if ui
                .button(t("outliner.collapse_children") /* Collapse Children */)
                .clicked()
            {
                collapse_subtree(world, id, collapsed_nodes);
                state.force_rebuild = true;
                ui.close_menu();
            }
        }
        if ui
            .button(t("outliner.expand_all") /* Expand All */)
            .clicked()
        {
            collapsed_nodes.clear();
            state.force_rebuild = true;
            ui.close_menu();
        }
        if ui
            .button(t("outliner.collapse_all") /* Collapse All */)
            .clicked()
        {
            collapse_all_parents(world, collapsed_nodes);
            state.force_rebuild = true;
            ui.close_menu();
        }

        // ── Section 4: Transform, Visibility & SplaX Asset Tools ──
        ui.separator();
        ui.add_enabled_ui(!is_playing, |ui| {
            let toggle_vis_label = if ent_active {
                t("outliner.hide_entity") /* Hide Entity */
            } else {
                t("outliner.show_entity") /* Show Entity */
            };
            if ui.button(toggle_vis_label).clicked() {
                actions.set_active = Some((sel_targets.clone(), !ent_active));
                ui.close_menu();
            }
            if ui
                .button(t("outliner.reset_transform") /* Reset Transform */)
                .clicked()
            {
                actions.reset_transforms = Some(sel_targets.clone());
                ui.close_menu();
            }
            if multi {
                ui.menu_button(
                    t("outliner.group_csg_submenu") /* CSG Boolean Group */,
                    |ui| {
                        if ui
                            .button(t("outliner.csg_union") /* ⊕ CSG Union */)
                            .clicked()
                        {
                            actions.create_csg_group =
                                Some((sel_targets.clone(), engine_splat::sdf::CsgOp::Union));
                            ui.close_menu();
                        }
                        if ui
                            .button(t("outliner.csg_sub") /* ⊖ CSG Sub */)
                            .clicked()
                        {
                            actions.create_csg_group =
                                Some((sel_targets.clone(), engine_splat::sdf::CsgOp::Subtract));
                            ui.close_menu();
                        }
                        if ui
                            .button(t("outliner.csg_intersect") /* ⊗ CSG Intersect */)
                            .clicked()
                        {
                            actions.create_csg_group =
                                Some((sel_targets.clone(), engine_splat::sdf::CsgOp::Intersect));
                            ui.close_menu();
                        }
                    },
                );
            }
            if !multi {
                if ui
                    .button(t("outliner.freeze_to_spxg2_asset") /* ❄ Freeze to .spxg2 Asset */)
                    .on_hover_text(t("outliner.bake_this_procedural_csg_entity") /* Bake this procedural/CSG entity into a lightweight streaming .spxg2 asset */)
                    .clicked()
                {
                    actions.freeze_to_spxg2 = Some(id);
                    ui.close_menu();
                }
                if ui
                    .button(t("outliner.save_as_prefab") /* Save as Prefab... */)
                    .clicked()
                {
                    actions.save_prefab_entity = Some(id);
                    ui.close_menu();
                }
            }
            ui.separator();
            if ui
                .button(
                    egui::RichText::new(t("outliner.delete_del") /* Delete (Del) */)
                        .color(theme::ERROR_RED),
                )
                .clicked()
            {
                actions.delete_entities = Some(sel_targets);
                ui.close_menu();
            }
        });
    });
}

/// Draw the searchable categorized `+ Add Actor` popup menu (shared by Toolbar `+ Add` and Outliner `+`).
pub fn draw_quick_add_actor_menu_contents(
    ui: &mut Ui,
    entity_count: usize,
    selected_entity: Option<EntityId>,
    search: &mut String,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    ui.set_min_width(240.0);
    ui.horizontal(|ui| {
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        ui.add(
            egui::TextEdit::singleline(search)
                .desired_width(200.0)
                .hint_text(t("outliner.search_actors") /* Search Actors... */),
        );
    });
    ui.separator();

    let needle = search.trim().to_ascii_lowercase();
    egui::ScrollArea::vertical()
        .max_height(360.0)
        .show(ui, |ui| {
            let catalog = actor_catalog();
            if !needle.is_empty() {
                let mut hits = 0usize;
                for t in catalog {
                    let disp = t.display_label();
                    if disp.to_ascii_lowercase().contains(&needle)
                        || t.label.to_ascii_lowercase().contains(&needle)
                        || t.id.contains(&needle)
                        || t.category.label().to_ascii_lowercase().contains(&needle)
                        || t.category.label_en().to_ascii_lowercase().contains(&needle)
                    {
                        hits += 1;
                        if draw_actor_menu_row(
                            ui,
                            t.icon,
                            t.category.color(),
                            disp,
                            t.display_description(),
                        ) {
                            let bp = (t.build)(entity_count, selected_entity);
                            commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                            search.clear();
                            ui.close_menu();
                        }
                    }
                }
                if hits == 0 {
                    ui.weak(t("outliner.no_matching_actors") /* No matching actors. */);
                }
            } else {
                for &cat in ActorCategory::ALL {
                    ui.menu_button(cat.label(), |ui| {
                        ui.set_min_width(200.0);
                        for t in catalog.iter().filter(|a| a.category == cat) {
                            if draw_actor_menu_row(
                                ui,
                                t.icon,
                                cat.color(),
                                t.display_label(),
                                t.display_description(),
                            ) {
                                let bp = (t.build)(entity_count, selected_entity);
                                commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                                ui.close_menu();
                            }
                        }
                    });
                }
            }
        });
}

fn draw_actor_menu_row(
    ui: &mut Ui,
    icon: IconKind,
    color: Color32,
    label: &str,
    tooltip: &str,
) -> bool {
    let desired = vec2(ui.available_width().max(180.0), 22.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if resp.hovered() {
        ui.painter().rect_filled(rect, CornerRadius::same(3), theme::BG_HOVER);
    }
    let ir = egui::Rect::from_center_size(pos2(rect.left() + 12.0, rect.center().y), Vec2::splat(13.0));
    paint_icon(ui.painter(), ir, icon, color);
    ui.painter().text(
        pos2(ir.right() + 7.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(12.5),
        theme::TEXT_PRIMARY,
    );
    resp.on_hover_text(tooltip).clicked()
}

/// Draw the dockable UE5 `Place Actors` panel (collapsible categorized actor list + nested Whitebox library).
pub fn draw_place_actors_panel(
    ui: &mut Ui,
    host: &EngineHost,
    previews: &mut crate::asset_preview::AssetPreviewCache,
    state: &mut OutlinerUiState,
    active_stamp_template_id: Option<&str>,
) -> PlaceActorsActions {
    let mut actions = PlaceActorsActions::default();
    let is_playing = host.mode.is_playing();
    let project_root = host.project.vfs.project_root();
    state.ensure_whiteboxes_scanned(project_root);
    state.prefabs.ensure_indexed(&host.project);
    ui.style_mut().interaction.selectable_labels = false;

    // ── Compact Search Bar + Collapse/Expand All Toggle ──
    let all_collapsed = ActorCategory::ALL
        .iter()
        .all(|c| state.place_collapsed_categories.contains(c))
        && state.prefabs.all_collapsed();
    ui.horizontal(|ui| {
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        let search_w = (ui.available_width() - 28.0).max(80.0);
        ui.add(
            egui::TextEdit::singleline(&mut state.place_search)
                .desired_width(search_w)
                .hint_text(t("outliner.search_place_actors") /* Search Place Actors... */),
        )
        .on_hover_text(
            t("outliner.place_drag_hint") /* Click: place grounded · Drag to viewport: ray-snap · Right-click: stamp brush */,
        );
        let toggle_icon = if all_collapsed {
            IconKind::ExpandAll
        } else {
            IconKind::CollapseAll
        };
        let toggle_tip = if all_collapsed {
            t("outliner.expand_all") /* Expand All */
        } else {
            t("outliner.collapse_all") /* Collapse All */
        };
        if small_icon_button(ui, toggle_icon, theme::TEXT_SECONDARY, 20.0)
            .on_hover_text(toggle_tip)
            .clicked()
        {
            state.prefabs.set_expanded(all_collapsed);
            if all_collapsed {
                state.place_collapsed_categories.clear();
            } else {
                for &cat in ActorCategory::ALL {
                    state.place_collapsed_categories.insert(cat);
                }
            }
        }
    });
    ui.add_space(2.0);
    ui.separator();

    ui.add_enabled_ui(!is_playing, |ui| {
        let needle = state.place_search.trim().to_ascii_lowercase();
        let catalog = actor_catalog();
        let scrollbar_gutter = 14.0;

        egui::ScrollArea::vertical()
            .id_salt("place_actors_scroll")
            .show(ui, |ui| {
                let mut shown = state.prefabs.draw(
                    ui, host.project.vfs.as_ref(), previews, &needle,
                    active_stamp_template_id, &mut actions,
                );

                for &cat in ActorCategory::ALL {
                    let matching_templates: Vec<&crate::actor_catalog::ActorTemplate> = catalog
                        .iter()
                        .filter(|tmpl| {
                            if tmpl.category != cat {
                                return false;
                            }
                            if needle.is_empty() {
                                return true;
                            }
                            let disp = tmpl.display_label();
                            disp.to_ascii_lowercase().contains(&needle)
                                || tmpl.label.to_ascii_lowercase().contains(&needle)
                                || tmpl.id.contains(&needle)
                                || tmpl.category.label().to_ascii_lowercase().contains(&needle)
                                || tmpl.category.label_en().to_ascii_lowercase().contains(&needle)
                        })
                        .collect();

                    let matching_wbs: Vec<WhiteboxAssetEntry> = if cat == ActorCategory::Whitebox {
                        state
                            .whitebox_assets
                            .iter()
                            .filter(|wb| {
                                needle.is_empty()
                                    || wb.name.to_ascii_lowercase().contains(&needle)
                                    || wb.rel_path.to_ascii_lowercase().contains(&needle)
                                    || wb.ext_badge.to_ascii_lowercase().contains(&needle)
                                    || "whitebox 白盒 skp sketchup".contains(&needle)
                            })
                            .cloned()
                            .collect()
                    } else {
                        Vec::new()
                    };

                    let cat_count = matching_templates.len() + matching_wbs.len();
                    if !needle.is_empty() && cat_count == 0 {
                        continue;
                    }

                    // Auto-expand matching categories during search; otherwise honor user fold state
                    let is_collapsed =
                        needle.is_empty() && state.place_collapsed_categories.contains(&cat);
                    let cat_col = cat.color();

                    // ── Collapsible Category Header Bar ──
                    let hdr_w = (ui.available_width() - scrollbar_gutter).max(150.0);
                    let (hdr_rect, hdr_resp) =
                        ui.allocate_exact_size(vec2(hdr_w, 24.0), Sense::click());
                    let hdr_bg = if hdr_resp.hovered() {
                        Color32::from_rgb(38, 45, 59)
                    } else {
                        Color32::from_rgb(28, 33, 44)
                    };
                    ui.painter()
                        .rect_filled(hdr_rect, CornerRadius::same(4), hdr_bg);
                    ui.painter().rect_stroke(
                        hdr_rect,
                        CornerRadius::same(4),
                        Stroke::new(1.0_f32, theme::BORDER_SUBTLE),
                        egui::StrokeKind::Inside,
                    );
                    let tri_c = pos2(hdr_rect.left() + 10.0, hdr_rect.center().y);
                    let tri_pts = if is_collapsed {
                        vec![
                            pos2(tri_c.x - 2.5, tri_c.y - 4.0),
                            pos2(tri_c.x + 3.5, tri_c.y),
                            pos2(tri_c.x - 2.5, tri_c.y + 4.0),
                        ]
                    } else {
                        vec![
                            pos2(tri_c.x - 4.0, tri_c.y - 2.5),
                            pos2(tri_c.x + 4.0, tri_c.y - 2.5),
                            pos2(tri_c.x, tri_c.y + 3.5),
                        ]
                    };
                    ui.painter().add(egui::Shape::convex_polygon(
                        tri_pts,
                        theme::TEXT_SECONDARY,
                        Stroke::NONE,
                    ));
                    let cat_icon_rect = egui::Rect::from_center_size(
                        pos2(hdr_rect.left() + 25.0, hdr_rect.center().y),
                        Vec2::splat(12.5),
                    );
                    paint_icon(ui.painter(), cat_icon_rect, cat.icon(), cat_col);
                    ui.painter().text(
                        pos2(cat_icon_rect.right() + 6.0, hdr_rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        cat.label(),
                        egui::FontId::proportional(11.8),
                        cat_col,
                    );
                    ui.painter().text(
                        pos2(hdr_rect.right() - 8.0, hdr_rect.center().y),
                        egui::Align2::RIGHT_CENTER,
                        format!("({cat_count})"),
                        egui::FontId::proportional(10.5),
                        theme::TEXT_MUTED,
                    );
                    if hdr_resp.clicked() && needle.is_empty() {
                        if state.place_collapsed_categories.contains(&cat) {
                            state.place_collapsed_categories.remove(&cat);
                        } else {
                            state.place_collapsed_categories.insert(cat);
                        }
                    }

                    if is_collapsed {
                        ui.add_space(3.0);
                        continue;
                    }

                    ui.add_space(2.0);

                    // ── Nested Project Whitebox Library inside the `Whitebox` category ──
                    if cat == ActorCategory::Whitebox {
                        let wb_card_w = (ui.available_width() - scrollbar_gutter - 6.0).max(150.0);
                        ui.horizontal(|ui| {
                            ui.add_space(6.0);
                            ui.allocate_ui_with_layout(
                                vec2(wb_card_w, 0.0),
                                egui::Layout::top_down(egui::Align::LEFT),
                                |ui| {
                                    egui::Frame::new()
                                        .fill(Color32::from_rgb(31, 35, 44))
                                        .corner_radius(CornerRadius::same(4))
                                        .inner_margin(egui::Margin::symmetric(7, 6))
                                        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                draw_inline_icon(
                                                    ui,
                                                    13.0,
                                                    IconKind::Mesh3D,
                                                    Color32::from_rgb(135, 195, 255),
                                                );
                                                ui.label(
                                                    egui::RichText::new(
                                                        t("outliner.whitebox_library_header") /* Project Whitebox Library (assets/whiteboxes/) */,
                                                    )
                                                    .strong()
                                                    .size(11.0),
                                                );
                                            });
                                            ui.add_space(3.0);
                                            ui.horizontal_wrapped(|ui| {
                                                ui.spacing_mut().item_spacing.x = 4.0;
                                                if ui
                                                    .small_button(
                                                        t("outliner.import_whitebox_btn") /* + Import Whitebox */,
                                                    )
                                                    .on_hover_text(
                                                        t("outliner.import_whitebox_tooltip") /* Pick a SketchUp (.skp) or 3D model from disk to import as a whitebox reference into assets/whiteboxes/ */,
                                                    )
                                                    .clicked()
                                                {
                                                    if let Some(p) = rfd::FileDialog::new()
                                                        .add_filter(
                                                            "Whitebox 3D (.skp, .glb, .gltf, .obj, .stl, .vox)",
                                                            &["skp", "glb", "gltf", "obj", "stl", "vox", "spxg2"],
                                                        )
                                                        .pick_file()
                                                    {
                                                        actions.open_whitebox_import_dialog = Some(p);
                                                    }
                                                }
                                                if ui
                                                    .small_button(
                                                        t("outliner.toggle_whitebox_vis_btn") /* Toggle Whitebox */,
                                                    )
                                                    .on_hover_text(
                                                        t("outliner.toggle_whitebox_vis_tooltip") /* Toggle visibility of all whitebox reference entities in the active scene */,
                                                    )
                                                    .clicked()
                                                {
                                                    actions.toggle_all_whiteboxes_visibility = true;
                                                }
                                                if small_icon_button(ui, IconKind::Reset, theme::TEXT_SECONDARY, 18.0)
                                                    .on_hover_text(
                                                        t("outliner.refresh_whitebox_tooltip") /* Rescan assets/whiteboxes/ directory */,
                                                    )
                                                    .clicked()
                                                {
                                                    state.whitebox_dirty = true;
                                                }
                                            });
                                            ui.add_space(4.0);

                                            if matching_wbs.is_empty() {
                                                if needle.is_empty() {
                                                    ui.label(
                                                        egui::RichText::new(
                                                            t("outliner.no_whitebox_assets_hint") /* No whitebox files in assets/whiteboxes/ yet; drag & drop a .skp/.glb/.obj or click '+ Import Whitebox' */,
                                                        )
                                                        .size(10.5)
                                                        .color(theme::TEXT_MUTED),
                                                    );
                                                }
                                            } else {
                                                for wb in &matching_wbs {
                                                    shown += 1;
                                                    let avail_w = ui.available_width().max(140.0);
                                                    let (rect, resp) = ui.allocate_exact_size(
                                                        vec2(avail_w, 24.0),
                                                        Sense::click_and_drag(),
                                                    );
                                                    if resp.hovered() {
                                                        ui.painter().rect_filled(
                                                            rect,
                                                            CornerRadius::same(3),
                                                            theme::BG_HOVER,
                                                        );
                                                    }
                                                    let badge_col = if wb.ext_badge == "SKP" {
                                                        Color32::from_rgb(100, 195, 255)
                                                    } else {
                                                        Color32::from_rgb(195, 205, 220)
                                                    };
                                                    let ir = egui::Rect::from_center_size(
                                                        pos2(rect.left() + 11.0, rect.center().y),
                                                        Vec2::splat(13.0),
                                                    );
                                                    paint_icon(ui.painter(), ir, IconKind::Mesh3D, badge_col);
                                                    ui.painter().text(
                                                        pos2(ir.right() + 6.0, rect.center().y),
                                                        egui::Align2::LEFT_CENTER,
                                                        &wb.name,
                                                        egui::FontId::proportional(12.0),
                                                        theme::TEXT_PRIMARY,
                                                    );
                                                    let sz_kb = (wb.size_bytes as f64 / 1024.0).max(1.0);
                                                    let right_txt = format!("{} · {:.0} KB", wb.ext_badge, sz_kb);
                                                    ui.painter().text(
                                                        pos2(rect.right() - 6.0, rect.center().y),
                                                        egui::Align2::RIGHT_CENTER,
                                                        right_txt,
                                                        egui::FontId::proportional(9.5),
                                                        badge_col.gamma_multiply(0.85),
                                                    );

                                                    if resp.drag_started() {
                                                        actions.start_drag_asset_uri = Some(wb.res_uri.clone());
                                                    }
                                                    if resp.clicked() {
                                                        actions.quick_place_whitebox =
                                                            Some((wb.abs_path.clone(), true));
                                                    }
                                                    let hover_tip = tf(
                                                        "outliner.click_or_drag_whitebox_tooltip",
                                                        &[("rel", &wb.rel_path)],
                                                    ) /* Click to place into scene as a whitebox reference, or drag into Viewport ({rel}) */;
                                                    resp.on_hover_text(hover_tip).context_menu(|ui| {
                                                        ui.label(egui::RichText::new(&wb.name).strong());
                                                        ui.small(&wb.rel_path);
                                                        ui.separator();
                                                        if ui
                                                            .button(t("outliner.place_and_frame") /* Place & Frame Camera */)
                                                            .clicked()
                                                        {
                                                            actions.quick_place_whitebox =
                                                                Some((wb.abs_path.clone(), true));
                                                            ui.close_menu();
                                                        }
                                                        if ui
                                                            .button(t("outliner.place_at_origin") /* Place at Origin */)
                                                            .clicked()
                                                        {
                                                            actions.quick_place_whitebox =
                                                                Some((wb.abs_path.clone(), false));
                                                            ui.close_menu();
                                                        }
                                                        if ui
                                                            .button(
                                                                t("outliner.open_import_options") /* Open with Advanced Import Dialog... */,
                                                            )
                                                            .clicked()
                                                        {
                                                            actions.open_whitebox_import_dialog =
                                                                Some(wb.abs_path.clone());
                                                            ui.close_menu();
                                                        }
                                                    });
                                                }
                                            }
                                        });
                                },
                            );
                        });
                        if !matching_templates.is_empty() {
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.add_space(10.0);
                                ui.label(
                                    egui::RichText::new(
                                        t("outliner.whitebox_blocks_header") /* Parametric Whitebox Blocks */,
                                    )
                                    .strong()
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                                );
                            });
                            ui.add_space(1.0);
                        }
                    }

                    // ── Actor Template Rows under this Category ──
                    for tmpl in matching_templates {
                        shown += 1;
                        let is_brush = active_stamp_template_id == Some(tmpl.id);
                        let disp = tmpl.display_label();
                        let row_w = (ui.available_width() - scrollbar_gutter).max(150.0);
                        let (rect, resp) =
                            ui.allocate_exact_size(vec2(row_w, 23.0), Sense::click_and_drag());
                        let inner_rect = egui::Rect::from_min_max(
                            pos2(rect.left() + 6.0, rect.top()),
                            rect.max,
                        );
                        if is_brush {
                            ui.painter().rect_filled(
                                inner_rect,
                                CornerRadius::same(3),
                                Color32::from_rgba_unmultiplied(82, 224, 152, 34),
                            );
                            ui.painter().rect_stroke(
                                inner_rect,
                                CornerRadius::same(3),
                                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(82, 224, 152, 160)),
                                egui::StrokeKind::Inside,
                            );
                        } else if resp.hovered() {
                            ui.painter()
                                .rect_filled(inner_rect, CornerRadius::same(3), theme::BG_HOVER);
                        }
                        let ir = egui::Rect::from_center_size(
                            pos2(inner_rect.left() + 12.0, inner_rect.center().y),
                            Vec2::splat(13.0),
                        );
                        paint_icon(ui.painter(), ir, tmpl.icon, cat_col);
                        ui.painter().text(
                            pos2(ir.right() + 7.0, inner_rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            disp,
                            egui::FontId::proportional(12.2),
                            if is_brush {
                                Color32::from_rgb(132, 244, 184)
                            } else {
                                theme::TEXT_PRIMARY
                            },
                        );
                        let stamp_rect = egui::Rect::from_center_size(
                            pos2(inner_rect.right() - 12.0, inner_rect.center().y),
                            Vec2::splat(16.0),
                        );
                        if is_brush || resp.hovered() {
                            let over_stamp = resp
                                .hover_pos()
                                .is_some_and(|p| stamp_rect.contains(p));
                            if over_stamp {
                                ui.painter().rect_filled(
                                    stamp_rect,
                                    CornerRadius::same(3),
                                    Color32::from_rgba_unmultiplied(82, 224, 152, 55),
                                );
                            }
                            paint_icon(
                                ui.painter(),
                                stamp_rect.shrink(2.0),
                                IconKind::Stamp,
                                if is_brush || over_stamp {
                                    Color32::from_rgb(82, 224, 152)
                                } else {
                                    theme::TEXT_MUTED
                                },
                            );
                        }

                        if resp.drag_started() {
                            actions.start_drag_template = Some(tmpl.id);
                        }
                        if resp.clicked() {
                            let clicked_stamp = resp
                                .interact_pointer_pos()
                                .is_some_and(|p| stamp_rect.contains(p));
                            if clicked_stamp {
                                actions.select_stamp_template = Some(tmpl.id);
                            } else {
                                actions.smart_spawn_template = Some(tmpl.id);
                            }
                        }
                        let tip = tmpl.display_description();
                        resp.on_hover_text(tip).context_menu(|ui| {
                            ui.label(egui::RichText::new(disp).strong());
                            ui.separator();
                            if ui
                                .button(t("outliner.place_grounded_here") /* Place Grounded at Viewport Focus */)
                                .clicked()
                            {
                                actions.smart_spawn_template = Some(tmpl.id);
                                ui.close_menu();
                            }
                            if ui
                                .button(t("outliner.use_as_ray_stamp_brush") /* Use as Viewport Ray Stamp Brush */)
                                .clicked()
                            {
                                actions.select_stamp_template = Some(tmpl.id);
                                ui.close_menu();
                            }
                        });
                    }
                    ui.add_space(4.0);
                }
                if shown == 0 {
                    ui.weak(t("outliner.no_matching_actors") /* No matching actors. */);
                }
            });
    });
    actions
}

/// Build an entity patch attaching a `res://scripts/...luau` URI cleanly as `ScriptComp`.
pub fn make_attach_script_patch(uri: &str, scripts_dir: &str) -> EntityPatch {
    let rel = uri.trim().strip_prefix("res://").unwrap_or(uri.trim());
    let prefix = format!("{}/", scripts_dir.trim_matches('/'));
    let mod_path = rel
        .strip_prefix(&prefix)
        .unwrap_or(rel)
        .trim_end_matches(".luau")
        .trim_end_matches(".lua")
        .to_string();
    EntityPatch::default().with_set(
        "script",
        &ScriptComp {
            script_path: mod_path,
            enabled: true,
            params: BTreeMap::new(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::world::SceneMeta;

    fn apply_cmds(world: &mut GameWorld, cmds: Vec<EngineCommand>) {
        for cmd in cmds {
            match cmd {
                EngineCommand::SpawnEntity { blueprint } => {
                    world.spawn_blueprint(blueprint);
                }
                EngineCommand::PatchEntity { id, patch } => {
                    world.patch_entity(id, patch).expect("patch_entity ok");
                }
                EngineCommand::DeleteEntity { id } => {
                    world.despawn(id).expect("despawn ok");
                }
                other => panic!("unexpected command in outliner test: {other:?}"),
            }
        }
    }

    fn assert_mat4_close(a: glam::Mat4, b: glam::Mat4, eps: f32) {
        let aa = a.to_cols_array();
        let bb = b.to_cols_array();
        for i in 0..16 {
            assert!(
                (aa[i] - bb[i]).abs() <= eps,
                "mat4 mismatch at idx {i}: {} vs {} (a={a:?}, b={b:?})",
                aa[i],
                bb[i]
            );
        }
    }

    #[test]
    fn scope_guide_masks_match_multi_level_unity_hierarchy() {
        let mut world = GameWorld::new(SceneMeta::default());
        let root_a = world.spawn_blueprint(EntityBlueprint {
            name: "SnowCanvasEasel".into(),
            ..Default::default()
        });
        let child_1 = world.spawn_blueprint(EntityBlueprint {
            name: "EaselBoard".into(),
            parent: Some(root_a),
            ..Default::default()
        });
        let grandchild = world.spawn_blueprint(EntityBlueprint {
            name: "CanvasCloth".into(),
            parent: Some(child_1),
            ..Default::default()
        });
        let child_2 = world.spawn_blueprint(EntityBlueprint {
            name: "EaselLegBack".into(),
            parent: Some(root_a),
            ..Default::default()
        });
        let root_b = world.spawn_blueprint(EntityBlueprint {
            name: "CompanionSnowman".into(),
            ..Default::default()
        });

        let collapsed = HashSet::new();
        let mut rows = Vec::new();
        rebuild_outliner_rows(&world, &collapsed, "", OutlinerTypeFilter::All, &mut rows);

        assert_eq!(rows.len(), 5);
        // Row 0: SnowCanvasEasel (depth 0, empty parent -> GroupNode)
        assert_eq!(rows[0].id, root_a);
        assert_eq!(rows[0].depth, 0);
        assert!(rows[0].has_children);
        assert_eq!(rows[0].child_count, 2);
        assert_eq!(rows[0].icon, IconKind::GroupNode);
        assert_eq!(rows[0].scope_start_mask, 0);
        assert_eq!(rows[0].scope_end_mask, 0);

        // Row 1: EaselBoard (depth 1, starts lvl 0 scope, does NOT end lvl 0)
        assert_eq!(rows[1].id, child_1);
        assert_eq!(rows[1].depth, 1);
        assert_eq!(rows[1].parent_row_idx, Some(0));
        assert_eq!(rows[1].scope_start_mask, 0b01);
        assert_eq!(rows[1].scope_end_mask, 0b00);

        // Row 2: CanvasCloth (depth 2, starts & ends lvl 1 scope; lvl 0 continues)
        assert_eq!(rows[2].id, grandchild);
        assert_eq!(rows[2].depth, 2);
        assert_eq!(rows[2].parent_row_idx, Some(1));
        assert_eq!(rows[2].icon, IconKind::EmptyNode);
        assert_eq!(rows[2].scope_start_mask, 0b10);
        assert_eq!(rows[2].scope_end_mask, 0b10);

        // Row 3: EaselLegBack (depth 1, ends lvl 0 scope)
        assert_eq!(rows[3].id, child_2);
        assert_eq!(rows[3].depth, 1);
        assert_eq!(rows[3].parent_row_idx, Some(0));
        assert_eq!(rows[3].scope_start_mask, 0b00);
        assert_eq!(rows[3].scope_end_mask, 0b01);

        // Row 4: CompanionSnowman (depth 0 leaf)
        assert_eq!(rows[4].id, root_b);
        assert_eq!(rows[4].depth, 0);
        assert_eq!(rows[4].scope_start_mask, 0);
        assert_eq!(rows[4].scope_end_mask, 0);
    }

    #[test]
    fn create_empty_parent_preserves_world_transforms_for_single_and_multi() {
        let mut world = GameWorld::new(SceneMeta::default());
        let outer = world.spawn_blueprint(EntityBlueprint {
            name: "Outer".into(),
            transform: Transform {
                pos: [10.0, 2.0, -4.0],
                rot_deg: [0.0, 45.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            ..Default::default()
        });
        let a = world.spawn_blueprint(EntityBlueprint {
            name: "BoxA".into(),
            parent: Some(outer),
            transform: Transform {
                pos: [2.0, 1.0, 0.0],
                rot_deg: [15.0, 30.0, 10.0],
                scale: [1.5, 2.0, 0.5],
            },
            ..Default::default()
        });
        let b = world.spawn_blueprint(EntityBlueprint {
            name: "BoxB".into(),
            parent: Some(outer),
            transform: Transform {
                pos: [-2.0, 3.0, 4.0],
                rot_deg: [0.0, -25.0, 5.0],
                scale: [1.0, 1.0, 1.0],
            },
            ..Default::default()
        });
        let a_world_before = entity_world_matrix(&world, a);
        let b_world_before = entity_world_matrix(&world, b);

        let (new_pid, _name, common_parent, cmds) =
            build_create_empty_parent_batch(&world, &[a, b]).expect("batch built");
        assert_eq!(common_parent, Some(outer));
        apply_cmds(&mut world, cmds);

        assert_eq!(world.parent_of(new_pid), Some(outer));
        assert_eq!(world.parent_of(a), Some(new_pid));
        assert_eq!(world.parent_of(b), Some(new_pid));
        assert_mat4_close(entity_world_matrix(&world, a), a_world_before, 1e-3);
        assert_mat4_close(entity_world_matrix(&world, b), b_world_before, 1e-3);
    }

    #[test]
    fn duplicate_paste_unpack_and_delete_preserve_full_hierarchy() {
        let mut world = GameWorld::new(SceneMeta::default());
        let parent = world.spawn_blueprint(EntityBlueprint {
            name: "Easel".into(),
            transform: Transform {
                pos: [3.0, 0.0, -2.0],
                rot_deg: [0.0, 30.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            ..Default::default()
        });
        let c1 = world.spawn_blueprint(EntityBlueprint {
            name: "Board".into(),
            parent: Some(parent),
            transform: Transform {
                pos: [0.0, 1.5, 0.0],
                rot_deg: [10.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            ..Default::default()
        });
        let c2 = world.spawn_blueprint(EntityBlueprint {
            name: "Leg".into(),
            parent: Some(parent),
            transform: Transform {
                pos: [0.5, 0.5, -0.5],
                ..Default::default()
            },
            ..Default::default()
        });
        let c1_world_before = entity_world_matrix(&world, c1);

        // Copy + Paste as Root
        let clip = capture_clipboard_subtrees(&world, &[parent, c1]);
        assert_eq!(clip.len(), 1, "nested child c1 should be pruned under parent");
        assert_eq!(clip[0].nodes.len(), 3);
        let (pasted_roots, paste_cmds) =
            build_spawn_subtrees_batch(&world, &clip, Some(None), true);
        apply_cmds(&mut world, paste_cmds);
        assert_eq!(pasted_roots.len(), 1);
        let dup_parent = pasted_roots[0];
        assert_eq!(world.children_of(dup_parent).len(), 2);

        // Delete duplicated subtree deletes all 3 entities
        let del_cmds = build_delete_subtrees_batch(&world, &[dup_parent]);
        assert_eq!(del_cmds.len(), 3);
        apply_cmds(&mut world, del_cmds);
        assert!(world.hecs_entity(dup_parent).is_none());
        assert_eq!(world.entity_count(), 3);

        // Unpack original parent preserves child world transform and removes only parent
        let (_pname, kept, unpack_cmds) =
            build_unpack_parent_batch(&world, parent).expect("unpack");
        assert_eq!(kept, 2);
        apply_cmds(&mut world, unpack_cmds);
        assert!(world.hecs_entity(parent).is_none());
        assert_eq!(world.parent_of(c1), None);
        assert_eq!(world.parent_of(c2), None);
        assert_mat4_close(entity_world_matrix(&world, c1), c1_world_before, 1e-3);
    }

    #[test]
    fn guide_line_aligns_under_parent_icon_without_overlapping_child_chevron() {
        // Depth 0 chevron center remains locked at 14.0px from row left
        let depth0_chevron_center = outliner_chevron_left(0.0, 0) + OUTLINER_CHEVRON_W * 0.5;
        assert!((depth0_chevron_center - 14.0).abs() < 1e-4);

        // Across nested depths 0..6, each level's vertical guide bar sits centered beneath its own
        // icon and clears the next level's painted foldout triangle + icon with comfortable margin.
        let tri_half_w = 9.5 * 0.42 * 0.62;
        for d in 0..6 {
            let icon_center = outliner_icon_left(0.0, d) + OUTLINER_ICON_SZ * 0.5;
            let gx = outliner_guide_x(0.0, d);
            assert!(
                (gx - icon_center).abs() <= 0.5,
                "depth {d} guide x={gx} must align under icon center={icon_center}"
            );
            let next_tri_left =
                outliner_chevron_left(0.0, d + 1) + OUTLINER_CHEVRON_W * 0.5 - tri_half_w;
            assert!(
                gx + 1.0 < next_tri_left,
                "depth {d} guide right ({}) must not overlap depth {} foldout triangle left ({})",
                gx + 1.0,
                d + 1,
                next_tri_left
            );
            assert!(
                gx + 1.0 < outliner_icon_left(0.0, d + 1),
                "depth {d} guide must sit left of depth {} icon",
                d + 1
            );
        }
    }
}
