//! UE5-style World Outliner & dockable `Place Actors` panel.
//!
//! Replaces the overloaded Hierarchy button wall with a crisp, searchable entity tree featuring
//! type-colored vector icons, visibility eye toggles, inline F2 rename, right-click context menus,
//! and Content Browser `.luau` script drag-and-drop attachment.

use crate::actor_catalog::{ActorCategory, actor_catalog};
use crate::i18n::{t, tf};
use crate::icons::{IconKind, draw_inline_icon, paint_icon, small_icon_button};
use crate::scene_list::{PendingSceneTransition, SceneListActions, SceneListUiState};
use crate::scene_workspace::OpenSceneSummary;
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
    MpmBodyComp, Name, Parent, PointLightComp, RectLightComp, ScriptComp, SkyLightComp,
    SplatAssetRefComp, SpotLightComp, Tags,
};
use engine_ecs::world::{EntityBlueprint, EntityPatch, EntitySummary, GameWorld};
use engine_gameplay::{CharacterControllerComp, NavAgentComp, NavGridComp};
use engine_gas::AbilitySystemComp;
use engine_input::PlayerInputComp;
use engine_pcg::PcgWorldComp;
use engine_runtime::host::EngineHost;
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_splat::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, ProceduralSdfComp, VegetationComp,
};
use engine_terrain::TerrainComp;
use engine_ui::UiCanvasComp;
use engine_vfx::{RibbonTrailComp, VfxEmitterComp};
use engine_volume::VolumeComp;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};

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
            Self::Audio => t("outliner.audio") /* Audio */,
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
    icon: IconKind,
    accent: Color32,
    badge: &'static str,
}

pub struct OutlinerUiState {
    pub search: String,
    pub filter: OutlinerTypeFilter,
    pub renaming: Option<(EntityId, String)>,
    pub quick_add_search: String,
    /// Multi-selection set (`Ctrl`/`Shift`-click) for batch CSG Boolean grouping & operations.
    pub multi_selected: Vec<EntityId>,
    /// Entity currently being dragged in the Outliner for drag-reparenting.
    pub dragged_entity: Option<EntityId>,
    /// Whether the active scene's entity hierarchy is collapsed under its Outliner scene card.
    pub active_scene_collapsed: bool,
    /// Cached visible flattened tree rows for O(visible) virtualized rendering via `show_rows`.
    cached_key: Option<OutlinerCacheKey>,
    cached_rows: Vec<OutlinerRow>,
    last_play_rebuild: Option<Instant>,
    force_rebuild: bool,
}

impl Default for OutlinerUiState {
    fn default() -> Self {
        Self {
            search: String::new(),
            filter: OutlinerTypeFilter::All,
            renaming: None,
            quick_add_search: String::new(),
            multi_selected: Vec::new(),
            dragged_entity: None,
            active_scene_collapsed: false,
            cached_key: None,
            cached_rows: Vec::new(),
            last_play_rebuild: None,
            force_rebuild: true,
        }
    }
}

impl OutlinerUiState {
    /// Clear all entity-specific transient references after switching, loading, or closing a scene.
    pub fn reset_transient_state(&mut self) {
        self.renaming = None;
        self.multi_selected.clear();
        self.dragged_entity = None;
        self.cached_key = None;
        self.cached_rows.clear();
        self.force_rebuild = true;
    }
}

/// Deferred Outliner actions handled cleanly by `EditorShell`.
#[derive(Default)]
pub struct OutlinerActions {
    pub save_prefab_entity: Option<EntityId>,
    pub focus_selected: bool,
    pub attach_script_uri: Option<(EntityId, String)>,
    pub create_csg_group: Option<(Vec<EntityId>, engine_splat::sdf::CsgOp)>,
    pub freeze_to_spxg2: Option<EntityId>,
    pub open_scene_list: bool,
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
        (IconKind::Select, theme::TEXT_MUTED, "")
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
fn badge_from_flags(flags: u32) -> (IconKind, Color32, &'static str) {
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
    } else {
        (IconKind::Select, theme::TEXT_MUTED, "")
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
    let has_children = children_map.get(&id).map(|v| !v.is_empty()).unwrap_or(false);
    let flags = flags_by_id.get(&id).copied().unwrap_or(0);
    let (icon, accent, badge) = badge_from_flags(flags);
    out_rows.push(OutlinerRow {
        id,
        depth,
        has_children,
        icon,
        accent,
        badge,
    });
    let is_collapsed = !filtering && collapsed_nodes.contains(&id);
    if has_children && !is_collapsed {
        if let Some(kids) = children_map.get(&id) {
            for &kid in kids {
                flatten_outliner_rows(
                    world,
                    kid,
                    depth + 1,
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
        let parent = world
            .hecs_entity(id)
            .and_then(|e| world.ecs.get::<&Parent>(e).ok().map(|p| p.0));
        if let Some(pid) = parent {
            if world.hecs_entity(pid).is_some() {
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
}

#[allow(clippy::too_many_arguments)]
fn paint_compact_card_button(
    painter: &egui::Painter,
    rect: egui::Rect,
    label: &str,
    font_size: f32,
    hovered: bool,
    enabled: bool,
    danger: bool,
    primary: bool,
) {
    let fill = if !enabled {
        Color32::from_rgb(30, 34, 42)
    } else if hovered && danger {
        Color32::from_rgb(156, 48, 56)
    } else if hovered && primary {
        theme::ACCENT_BLUE
    } else if hovered {
        Color32::from_rgb(56, 66, 84)
    } else if primary {
        theme::ACCENT_BLUE_DIM
    } else {
        Color32::from_rgb(38, 44, 56)
    };
    let border = if !enabled {
        theme::BORDER_SUBTLE
    } else if hovered && danger {
        Color32::from_rgb(232, 92, 102)
    } else if primary || hovered {
        theme::ACCENT_BLUE
    } else {
        theme::BORDER_STRONG
    };
    let text_col = if !enabled {
        theme::TEXT_MUTED
    } else if hovered || primary {
        Color32::WHITE
    } else {
        theme::TEXT_PRIMARY
    };
    painter.rect(
        rect,
        CornerRadius::same(3),
        fill,
        Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(font_size),
        text_col,
    );
}

#[allow(clippy::too_many_arguments)]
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

    let close_rect = egui::Rect::from_center_size(
        pos2(rect.right() - 13.0, rect.center().y),
        vec2(18.0, 18.0),
    );
    let close_hovered = !is_playing && hovered && ptr.is_some_and(|p| close_rect.contains(p));
    paint_compact_card_button(
        ui.painter(),
        close_rect,
        "×",
        12.5,
        close_hovered,
        !is_playing,
        true,
        false,
    );

    let mut right_cursor = close_rect.left() - 6.0;
    let count_galley = ui.painter().layout_no_wrap(
        format!("({})", slot.entity_count),
        egui::FontId::proportional(10.0),
        theme::TEXT_MUTED,
    );
    let count_w = count_galley.size().x;
    ui.painter().galley(
        pos2(
            right_cursor - count_w,
            rect.center().y - count_galley.size().y * 0.5,
        ),
        count_galley,
        theme::TEXT_MUTED,
    );
    right_cursor -= count_w + 6.0;

    if slot.dirty {
        let unsaved_galley = ui.painter().layout_no_wrap(
            (t("outliner.unsaved_badge") /* Unsaved */).to_string(),
            egui::FontId::proportional(9.5),
            theme::PAUSE_AMBER,
        );
        let uw = unsaved_galley.size().x;
        ui.painter().galley(
            pos2(
                right_cursor - uw,
                rect.center().y - unsaved_galley.size().y * 0.5,
            ),
            unsaved_galley,
            theme::PAUSE_AMBER,
        );
        right_cursor -= uw + 6.0;
    }

    let tri_rect = egui::Rect::from_center_size(
        pos2(rect.left() + 12.0, rect.center().y),
        vec2(9.0, 9.0),
    );
    paint_icon(
        ui.painter(),
        tri_rect,
        IconKind::TriangleRight,
        theme::TEXT_MUTED,
    );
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
    let title_galley =
        ui.painter()
            .layout_no_wrap(title, egui::FontId::proportional(11.5), title_col);
    ui.painter().with_clip_rect(title_rect).galley(
        pos2(
            title_rect.left(),
            title_rect.center().y - title_galley.size().y * 0.5,
        ),
        title_galley,
        title_col,
    );

    if !is_playing && resp.clicked() {
        let click_pos = resp.interact_pointer_pos().or(ptr);
        if click_pos.is_some_and(|p| close_rect.contains(p)) {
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
        t("outliner.close_scene_tip") /* Close scene */
    } else {
        t("outliner.switch_bg_scene_tip") /* Click to switch to this scene (unsaved edits preserved) */
    };
    resp.on_hover_text(tip).context_menu(|ui| {
        ui.label(egui::RichText::new(&slot.name).strong());
        ui.separator();
        if !is_playing
            && ui
                .button(t("outliner.switch_to_scene") /* Switch to Scene */)
                .clicked()
        {
            scene_list_actions.switch_open_scene = Some(slot.id);
            ui.close_menu();
        }
        if !is_playing
            && ui.button(t("common.close") /* Close */).clicked()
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
                .button(t("outliner.close_other_open_scenes") /* Close Other Open Scenes */)
                .clicked()
        {
            scene_list_actions.close_other_open_scenes = Some(slot.id);
            ui.close_menu();
        }
    });
}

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
    let project_root = host.project.vfs.project_root().map(std::path::Path::to_path_buf);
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

    let mut right_cursor = card_rect.right() - 5.0;
    let btn_h = 18.0_f32;
    let cy = card_rect.center().y;

    // 1. Close button
    let close_label = if *active_collapsed {
        "×"
    } else {
        t("common.close") /* Close */
    };
    let close_w = if *active_collapsed {
        18.0_f32
    } else {
        (ui.painter()
            .layout_no_wrap(
                close_label.to_string(),
                egui::FontId::proportional(10.5),
                Color32::WHITE,
            )
            .size()
            .x
            + 10.0)
            .max(36.0)
    };
    let btn_close_rect = egui::Rect::from_min_size(
        pos2(right_cursor - close_w, cy - btn_h * 0.5),
        vec2(close_w, btn_h),
    );
    right_cursor = btn_close_rect.left() - 4.0;

    // 2. Save As button
    let save_as_label = t("menu.save_as") /* Save As */;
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
        .max(46.0);
    let btn_save_as_rect = egui::Rect::from_min_size(
        pos2(right_cursor - save_as_w, cy - btn_h * 0.5),
        vec2(save_as_w, btn_h),
    );
    right_cursor = btn_save_as_rect.left() - 4.0;

    // 3. Save button
    let save_label = t("common.save") /* Save */;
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
        .max(34.0);
    let btn_save_rect = egui::Rect::from_min_size(
        pos2(right_cursor - save_w, cy - btn_h * 0.5),
        vec2(save_w, btn_h),
    );
    right_cursor = btn_save_rect.left() - 6.0;

    let close_hov = !is_playing && hovered && ptr.is_some_and(|p| btn_close_rect.contains(p));
    let save_as_hov = hovered && ptr.is_some_and(|p| btn_save_as_rect.contains(p));
    let save_hov = hovered && ptr.is_some_and(|p| btn_save_rect.contains(p));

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
        true,
        false,
        false,
    );
    paint_compact_card_button(
        ui.painter(),
        btn_save_rect,
        save_label,
        10.5,
        save_hov,
        true,
        false,
        slot.dirty,
    );

    // Left: collapse triangle + scene icon + scene title
    let tri_rect = egui::Rect::from_center_size(
        pos2(card_rect.left() + 13.0, cy),
        vec2(9.0, 9.0),
    );
    paint_icon(
        ui.painter(),
        tri_rect,
        if *active_collapsed {
            IconKind::TriangleRight
        } else {
            IconKind::TriangleDown
        },
        theme::TEXT_SECONDARY,
    );
    let icon_rect = egui::Rect::from_center_size(
        pos2(card_rect.left() + 27.0, cy),
        vec2(13.0, 13.0),
    );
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
    let title_g = ui
        .painter()
        .layout_no_wrap(title, egui::FontId::proportional(11.5), title_col);
    ui.painter().with_clip_rect(title_rect).galley(
        pos2(title_rect.left(), cy - title_g.size().y * 0.5),
        title_g,
        title_col,
    );

    if card_resp.clicked() {
        let click_pos = card_resp.interact_pointer_pos().or(ptr);
        if click_pos.is_some_and(|p| btn_close_rect.contains(p)) && !is_playing {
            if slot.dirty {
                scene_list_state.pending_confirm = Some(PendingSceneTransition::CloseOpenScene {
                    id: slot.id,
                    name: slot.name.clone(),
                });
            } else {
                scene_list_actions.close_open_scene = Some(slot.id);
            }
        } else if click_pos.is_some_and(|p| btn_save_as_rect.contains(p)) {
            if let Some(p) = rfd::FileDialog::new()
                .set_file_name(format!("{}.ron", crate::scene_list::sanitize_scene_file_stem(&slot.name)))
                .add_filter(t("menu.ron_scene") /* RON Scene */, &["ron"])
                .save_file()
            {
                scene_list_actions.save_scene_as_ron = Some(p);
            }
        } else if click_pos.is_some_and(|p| btn_save_rect.contains(p)) {
            scene_list_actions.save_current_scene = true;
        } else {
            *active_collapsed = !*active_collapsed;
        }
    }

    let hover_tip = if close_hov {
        (t("outliner.close_active_scene_tip") /* Close active scene */).to_string()
    } else if save_as_hov {
        (t("outliner.save_active_scene_as_tip") /* Save active scene as .ron... */).to_string()
    } else if save_hov {
        (t("outliner.save_active_scene_tip") /* Save active scene (Ctrl+S) */).to_string()
    } else {
        tf("outliner.active_card_hover_tip", &[("subtitle", &subtitle)]) /* {subtitle}\nClick card header to collapse/expand entity tree */
    };

    card_resp.on_hover_text(hover_tip).context_menu(|ui| {
        ui.label(egui::RichText::new(&slot.name).strong());
        ui.label(
            egui::RichText::new(&subtitle)
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
        ui.separator();
        if ui
            .button(t("menu.save_scene_ctrl_s") /* Save Scene   (Ctrl+S) */)
            .clicked()
        {
            scene_list_actions.save_current_scene = true;
            ui.close_menu();
        }
        if ui
            .button(t("menu.save_scene_as_ron") /* Save Scene As .ron... */)
            .clicked()
        {
            if let Some(p) = rfd::FileDialog::new()
                .set_file_name(format!("{}.ron", crate::scene_list::sanitize_scene_file_stem(&slot.name)))
                .add_filter(t("menu.ron_scene") /* RON Scene */, &["ron"])
                .save_file()
            {
                scene_list_actions.save_scene_as_ron = Some(p);
            }
            ui.close_menu();
        }
        if !is_playing
            && slot.path.is_some()
            && ui
                .button(t("menu.revert_scene_from_disk") /* Revert Scene from Disk */)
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
        if !is_playing
            && ui
                .button(t("menu.close_scene") /* Close Scene */)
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
                .button(t("outliner.close_other_open_scenes") /* Close Other Open Scenes */)
                .clicked()
        {
            scene_list_actions.close_other_open_scenes = Some(slot.id);
            ui.close_menu();
        }
    });
}

/// Draw the pure UE5-style World Outliner panel with multi-scene cards.
#[allow(clippy::too_many_arguments)]
pub fn draw_world_outliner(
    ui: &mut Ui,
    host: &EngineHost,
    selected_entity: &mut Option<EntityId>,
    collapsed_nodes: &mut HashSet<EntityId>,
    state: &mut OutlinerUiState,
    open_scenes: &[OpenSceneSummary],
    scene_closed: bool,
    scene_list_state: &mut SceneListUiState,
    scene_list_actions: &mut SceneListActions,
    dragged_asset_uri: Option<&str>,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> OutlinerActions {
    let mut actions = OutlinerActions::default();
    let is_playing = host.mode.is_playing();

    if scene_closed || open_scenes.is_empty() {
        ui.vertical_centered(|ui| {
            ui.add_space(28.0);
            draw_inline_icon(ui, 24.0, IconKind::Scene, theme::TEXT_MUTED);
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(t("outliner.no_scene_open") /* No Scene Open */)
                    .strong()
                    .size(13.0)
                    .color(theme::TEXT_PRIMARY),
            );
            ui.label(
                egui::RichText::new(t("outliner.no_scene_open_hint") /* Create a new scene or open one from Scene List. */)
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui
                    .button(t("outliner.new_scene_btn") /* + New Scene... */)
                    .clicked()
                {
                    scene_list_state.open_new_scene_dialog();
                }
                if ui
                    .button(t("menu.open_scene_list") /* Open Scene List */)
                    .clicked()
                {
                    actions.open_scene_list = true;
                }
            });
        });
        return actions;
    }

    let world = host.active_world();
    let entity_count = world.entity_count();

    // ── Header Bar: Search + Filter + Quick Add ──
    ui.horizontal(|ui| {
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        let search_w = (ui.available_width() - 138.0).max(70.0);
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width(search_w)
                .hint_text(t("outliner.search_outliner") /* Search Outliner... */),
        );
        if !state.search.is_empty() && ui.small_button("×").clicked() {
            state.search.clear();
        }
        egui::ComboBox::from_id_salt("outliner_type_filter")
            .width(86.0)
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

    // ── Multi-Scene Card Stack ──
    let active_idx = open_scenes.iter().position(|s| s.is_active).unwrap_or(0);
    let leading_scenes = &open_scenes[..active_idx];
    let active_scene = &open_scenes[active_idx];
    let trailing_scenes = &open_scenes[active_idx + 1..];

    if open_scenes.len() > 1 {
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tf("outliner.open_scenes_count", &[("count", &open_scenes.len())]) /* {count} Open Scenes */)
                    .size(10.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
        });
    }

    for bg_slot in leading_scenes {
        draw_outliner_background_scene_bar(
            ui,
            bg_slot,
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

    // Keep multi_selected pruned to live entities in O(|multi_selected|) with ZERO HashSet allocation!
    state
        .multi_selected
        .retain(|&id| world.hecs_entity(id).is_some());
    if let Some(sel) = *selected_entity {
        if state.multi_selected.is_empty() && world.hecs_entity(sel).is_some() {
            state.multi_selected.push(sel);
        }
    } else {
        state.multi_selected.clear();
    }

    // Clear stale drag if pointer released anywhere
    if ui.input(|i| !i.pointer.any_down() && !i.pointer.any_released()) {
        state.dragged_entity = None;
    }

    if !state.active_scene_collapsed {
        // Multi-Select Boolean CSG Group Toolbar (appears when 2+ entities are selected via Ctrl/Shift+Click)
        if state.multi_selected.len() >= 2 && !is_playing {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(tf("outliner.state_multi_selected_len_selected", &[("len", &state.multi_selected.len())]) /* {len} selected: */)
                        .size(11.0)
                        .strong()
                        .color(theme::ACCENT_BLUE),
                );
                if ui
                    .small_button(t("outliner.csg_union") /* ⊕ CSG Union */)
                    .on_hover_text(t("outliner.group_selected_sdf_entities_into_1") /* Group selected SDF entities into a 1-click CSG Union container */)
                    .clicked()
                {
                    actions.create_csg_group =
                        Some((state.multi_selected.clone(), engine_splat::sdf::CsgOp::Union));
                }
                if ui
                    .small_button(t("outliner.csg_sub") /* ⊖ CSG Sub */)
                    .on_hover_text(t("outliner.group_selected_entities_with_second_subtracting") /* Group selected entities with second+ subtracting from first */)
                    .clicked()
                {
                    actions.create_csg_group = Some((
                        state.multi_selected.clone(),
                        engine_splat::sdf::CsgOp::Subtract,
                    ));
                }
                if ui
                    .small_button(t("outliner.csg_intersect") /* ⊗ CSG Intersect */)
                    .on_hover_text(t("outliner.group_selected_entities_with_csg_intersection") /* Group selected entities with CSG Intersection */)
                    .clicked()
                {
                    actions.create_csg_group = Some((
                        state.multi_selected.clone(),
                        engine_splat::sdf::CsgOp::Intersect,
                    ));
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

        // Subtle column header bar (like UE5 Outliner: Item Label | Type)
        let hdr_rect = ui.allocate_space(vec2(ui.available_width(), 18.0)).1;
        ui.painter()
            .rect_filled(hdr_rect, CornerRadius::same(2), theme::BG_WINDOW);
        ui.painter().text(
            pos2(hdr_rect.left() + 8.0, hdr_rect.center().y),
            egui::Align2::LEFT_CENTER,
            tf("outliner.item_label_entity_count", &[("entity_count", &entity_count)]) /* Item Label ({entity_count}) */,
            egui::FontId::proportional(11.0),
            theme::TEXT_MUTED,
        );
        ui.painter().text(
            pos2(hdr_rect.right() - 28.0, hdr_rect.center().y),
            egui::Align2::RIGHT_CENTER,
            t("common.type") /* Type */,
            egui::FontId::proportional(11.0),
            theme::TEXT_MUTED,
        );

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
        let dragging_script = dragged_asset_uri
            .map(|u| {
                u.to_ascii_lowercase().ends_with(".luau")
                    || u.to_ascii_lowercase().ends_with(".lua")
            })
            .unwrap_or(false);
        let row_h = 22.0;
        let total_rows = state.cached_rows.len();
        let trailing_reserve = if trailing_scenes.is_empty() {
            0.0
        } else {
            (trailing_scenes.len() as f32) * 28.0 + 6.0
        };

        ui.scope(|ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            let mut scroll = egui::ScrollArea::vertical()
                .id_salt("ue5_outliner_scroll")
                .auto_shrink([false, false]);
            if trailing_reserve > 0.0 {
                scroll = scroll.max_height((ui.available_height() - trailing_reserve).max(96.0));
            }
            scroll.show_rows(ui, row_h, total_rows, |ui, row_range| {
                for row_idx in row_range {
                    let row = state.cached_rows[row_idx];
                    draw_outliner_row(
                        ui,
                        host,
                        world,
                        row,
                        row_idx,
                        row_h,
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
        });
    }

    if !trailing_scenes.is_empty() {
        ui.add_space(4.0);
        for bg_slot in trailing_scenes {
            draw_outliner_background_scene_bar(
                ui,
                bg_slot,
                is_playing,
                open_scenes.len(),
                scene_list_state,
                scene_list_actions,
            );
            ui.add_space(2.0);
        }
    }

    actions
}

#[allow(clippy::too_many_arguments)]
fn draw_outliner_row(
    ui: &mut Ui,
    host: &EngineHost,
    world: &GameWorld,
    row: OutlinerRow,
    row_idx: usize,
    row_h: f32,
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
    let (row_rect, row_resp) = ui.allocate_exact_size(vec2(avail_w, row_h), Sense::click_and_drag());

    // Begin Outliner entity drag for drag-reparenting
    if !is_playing && row_resp.drag_started() {
        state.dragged_entity = Some(id);
    }
    let entity_drop_hover = !is_playing
        && state
            .dragged_entity
            .map(|src| src != id && !world.is_same_or_descendant(id, src))
            .unwrap_or(false)
        && row_resp.hovered();

    let script_drop_hover = dragging_script && row_resp.hovered() && !is_playing;

    let bg = if script_drop_hover || entity_drop_hover {
        Color32::from_rgb(76, 42, 128)
    } else if is_selected {
        theme::ACCENT_BLUE_DIM
    } else if row_resp.hovered() {
        theme::BG_HOVER
    } else if row_idx % 2 == 1 {
        Color32::from_rgb(27, 30, 37)
    } else {
        Color32::TRANSPARENT
    };
    if bg != Color32::TRANSPARENT {
        ui.painter().rect_filled(row_rect, CornerRadius::same(2), bg);
    }
    if is_selected {
        ui.painter().rect_filled(
            egui::Rect::from_min_max(row_rect.min, pos2(row_rect.left() + 2.5, row_rect.bottom())),
            CornerRadius::ZERO,
            theme::ACCENT_BLUE,
        );
    }
    if entity_drop_hover {
        ui.painter().rect_stroke(
            row_rect,
            CornerRadius::same(2),
            Stroke::new(1.2, theme::ACCENT_BLUE),
            egui::StrokeKind::Inside,
        );
        if ui.input(|i| i.pointer.any_released()) {
            if let Some(src) = state.dragged_entity.take() {
                commands_out.push((
                    EngineCommand::PatchEntity {
                        id: src,
                        patch: EntityPatch {
                            parent: Some(Some(id)),
                            ..Default::default()
                        },
                    },
                    None,
                ));
                state.force_rebuild = true;
            }
        }
    }
    if script_drop_hover {
        ui.painter().rect_stroke(
            row_rect,
            CornerRadius::same(2),
            Stroke::new(1.2, theme::CAT_SCRIPT),
            egui::StrokeKind::Inside,
        );
        if ui.input(|i| i.pointer.any_released()) {
            if let Some(uri) = dragged_asset_uri {
                actions.attach_script_uri = Some((id, uri.to_string()));
            }
        }
    }

    // Interactive child widgets overlaid inside row_rect
    let mut child_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(row_rect)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    child_ui.spacing_mut().item_spacing.x = 4.0;
    child_ui.add_space(6.0 + (row.depth as f32) * 14.0);

    // Expand/collapse chevron
    if row.has_children {
        let ch = if is_collapsed { "▸" } else { "▾" };
        if child_ui
            .add(
                egui::Button::new(egui::RichText::new(ch).size(11.0).color(theme::TEXT_SECONDARY))
                    .frame(false)
                    .min_size(Vec2::splat(14.0)),
            )
            .clicked()
        {
            if is_collapsed {
                collapsed_nodes.remove(&id);
            } else {
                collapsed_nodes.insert(id);
            }
            state.force_rebuild = true;
        }
    } else {
        child_ui.add_space(14.0);
    }

    // Type vector icon
    let icon_color = if ent_active_in_hierarchy {
        accent
    } else {
        theme::TEXT_MUTED
    };
    draw_inline_icon(&mut child_ui, 13.0, icon, icon_color);

    // Inline F2 rename or display label
    let is_renaming = state.renaming.as_ref().map(|(eid, _)| *eid == id).unwrap_or(false);
    if is_renaming {
        if let Some((_, ref mut draft)) = state.renaming {
            let te = child_ui.add(
                egui::TextEdit::singleline(draft)
                    .desired_width((avail_w - 110.0).max(60.0)),
            );
            te.request_focus();
            let enter = child_ui.input(|i| i.key_pressed(egui::Key::Enter));
            let esc = child_ui.input(|i| i.key_pressed(egui::Key::Escape));
            if esc {
                state.renaming = None;
            } else if enter || te.lost_focus() {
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
        let label_resp = child_ui.add(
            egui::Label::new(egui::RichText::new(&ent_name).color(name_col).size(12.5))
                .truncate()
                .sense(Sense::click()),
        );
        if label_resp.clicked() || row_resp.clicked() {
            let multi_mod = child_ui.input(|i| i.modifiers.ctrl || i.modifiers.command || i.modifiers.shift);
            if multi_mod {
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
        if label_resp.double_clicked() && !is_playing {
            state.renaming = Some((id, ent_name.clone()));
        }
    }

    // Right side: compact Type badge + Eye visibility toggle
    child_ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.add_space(4.0);
        let eye_kind = if ent_active {
            IconKind::Eye
        } else {
            IconKind::EyeOff
        };
        let eye_col = if !ent_active {
            theme::ERROR_RED
        } else if row_resp.hovered() || is_selected {
            theme::TEXT_SECONDARY
        } else {
            Color32::from_rgba_unmultiplied(140, 150, 165, 90)
        };
        if !is_playing
            && small_icon_button(ui, eye_kind, eye_col, 18.0)
                .on_hover_text(if ent_active {
                    t("outliner.hide_entity") /* Hide Entity */
                } else {
                    t("outliner.show_entity") /* Show Entity */
                })
                .clicked()
        {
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
        }
        if !badge.is_empty() {
            ui.label(
                egui::RichText::new(badge)
                    .size(9.5)
                    .color(if ent_active_in_hierarchy {
                        accent.gamma_multiply(0.85)
                    } else {
                        theme::TEXT_MUTED
                    }),
            );
        }
    });

    // Right-click UE5 Outliner Context Menu
    row_resp.context_menu(|ui| {
        ui.label(egui::RichText::new(format!("#{} {}", id.0, ent_name)).strong());
        ui.separator();
        if ui
            .button(t("outliner.focus_in_viewport_f") /* Focus in Viewport (F) */)
            .clicked()
        {
            *selected_entity = Some(id);
            actions.focus_selected = true;
            ui.close_menu();
        }
        ui.add_enabled_ui(!is_playing, |ui| {
            if ui.button(t("outliner.rename_f2") /* Rename (F2) */).clicked() {
                state.renaming = Some((id, ent_name.clone()));
                ui.close_menu();
            }
            if ui
                .button(t("outliner.duplicate_ctrl_d") /* Duplicate (Ctrl+D) */)
                .clicked()
            {
                if let Some(mut bp) = host.state.world.export_blueprint(id) {
                    bp.id = None;
                    bp.name = format!("{}_Copy", bp.name);
                    bp.transform.pos[0] += 0.6;
                    commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                }
                ui.close_menu();
            }
            if ui
                .button(t("outliner.create_child_empty") /* Create Child Empty */)
                .clicked()
            {
                commands_out.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: format!("{}_Child", ent_name),
                            parent: Some(id),
                            ..Default::default()
                        },
                    },
                    None,
                ));
                ui.close_menu();
            }
            if ent_parent.is_some()
                && ui
                    .button(t("outliner.unparent_to_root") /* Unparent to Root */)
                    .clicked()
            {
                commands_out.push((
                    EngineCommand::PatchEntity {
                        id,
                        patch: EntityPatch {
                            parent: Some(None),
                            ..Default::default()
                        },
                    },
                    None,
                ));
                state.force_rebuild = true;
                ui.close_menu();
            }
            if ui
                .button(t("outliner.freeze_spxg2_asset") /* ❄ Freeze to .spxg2 Asset */)
                .on_hover_text(t("outliner.bake_this_procedural_csg_entity_into") /* Bake this procedural/CSG entity into a lightweight streaming .spxg2 asset */)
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
            ui.separator();
            if ui
                .button(
                    egui::RichText::new(t("outliner.delete_del") /* Delete (Del) */)
                        .color(theme::ERROR_RED),
                )
                .clicked()
            {
                commands_out.push((EngineCommand::DeleteEntity { id }, None));
                if *selected_entity == Some(id) {
                    *selected_entity = None;
                }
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

    let needle = search.trim().to_lowercase();
    egui::ScrollArea::vertical()
        .max_height(360.0)
        .show(ui, |ui| {
            let catalog = actor_catalog();
            if !needle.is_empty() {
                let mut hits = 0usize;
                for tmpl in catalog {
                    if tmpl.matches_query(&needle) {
                        hits += 1;
                        if draw_actor_menu_row(
                            ui,
                            tmpl.icon,
                            tmpl.category.color(),
                            tmpl.display_label(),
                            tmpl.display_description(),
                        ) {
                            let bp = (tmpl.build)(entity_count, selected_entity);
                            commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                            search.clear();
                            ui.close_menu();
                        }
                    }
                }
                if hits == 0 {
                    ui.weak(t("place_actors.no_matching") /* No matching actors. */);
                }
            } else {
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
                                let bp = (tmpl.build)(entity_count, selected_entity);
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
