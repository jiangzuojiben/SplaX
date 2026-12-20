//! UE5-style Tab Registry, Workspace Layout Presets, Window Menu Toggle & `.splax/studio_layout.ron` Persistence.

use crate::i18n::{t, tf};
use egui_dock::{DockState, NodeIndex, Split};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const STUDIO_LAYOUT_REL_PATH: &str = ".splax/studio_layout.ron";
const STUDIO_LAYOUT_SCHEMA_VERSION: u32 = 2;
pub const STUDIO_LAYOUTS_DIR_REL: &str = ".splax/layouts";

/// Dockable Studio tabs (serializable for `.splax/studio_layout.ron` persistence).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EditorTab {
    Viewport,
    #[serde(alias = "Game")]
    Runtime,
    #[serde(alias = "Outliner")]
    Hierarchy,
    SceneList,
    #[serde(alias = "Details")]
    Inspector,
    PlaceActors,
    StyleAndPalette,
    GraphicsSettings,
    WorldSettings,
    #[serde(alias = "EnvLightMixer", alias = "Environment")]
    EnvironmentLighting,
    PostProcess,
    ConsoleAndHistory,
    Profiler,
    RenderDebugger,
    #[doc(hidden)]
    AgentPipeline,
    Timeline,
    Sequencer,
    AudioMixer,
    InputDebugger,
    Character3CTool,
    ContentBrowser,
    AssetViewer,
}

impl EditorTab {
    pub const ALL: &'static [EditorTab] = &[
        EditorTab::Viewport,
        EditorTab::Runtime,
        EditorTab::AssetViewer,
        EditorTab::Hierarchy,
        EditorTab::SceneList,
        EditorTab::Inspector,
        EditorTab::PlaceActors,
        EditorTab::ContentBrowser,
        EditorTab::WorldSettings,
        EditorTab::EnvironmentLighting,
        EditorTab::PostProcess,
        EditorTab::StyleAndPalette,
        EditorTab::GraphicsSettings,
        EditorTab::ConsoleAndHistory,
        EditorTab::Profiler,
        EditorTab::RenderDebugger,
        EditorTab::Timeline,
        EditorTab::Sequencer,
        EditorTab::AudioMixer,
        EditorTab::InputDebugger,
        EditorTab::Character3CTool,
    ];

    pub const MENU_GROUPS: &'static [&'static str] = &[
        "Core Level Editor",
        "Scene & Lookdev",
        "Cinematics & Animation",
        "Audio & Input",
        "Developer & Diagnostics",
    ];

    /// Localized display label for a `MENU_GROUPS` stable ASCII group identifier.
    pub fn menu_group_label(group: &'static str) -> &'static str {
        match group {
            "Core Level Editor" => t("layout.group.core_level_editor") /* Core Level Editor */,
            "Scene & Lookdev" => t("layout.group.scene_lookdev") /* Scene & Lookdev */,
            "Cinematics & Animation" => {
                t("layout.group.cinematics_animation") /* Cinematics & Animation */
            }
            "Audio & Input" => t("layout.group.audio_input") /* Audio & Input */,
            "Developer & Diagnostics" => {
                t("layout.group.developer_diagnostics") /* Developer & Diagnostics */
            }
            other => other,
        }
    }

    /// Clean, emoji-free UE5 tab title (icons are drawn as crisp vectors in the tab bar / window menu).
    pub fn title(self) -> &'static str {
        match self {
            EditorTab::Viewport => t("layout.tab.viewport") /* Viewport */,
            EditorTab::Runtime => t("layout.tab.runtime") /* RunTime */,
            EditorTab::AssetViewer => t("layout.tab.asset_viewer") /* Asset Viewer */,
            EditorTab::Hierarchy => t("layout.tab.outliner") /* Outliner */,
            EditorTab::SceneList => t("layout.tab.scene_list") /* Scene List */,
            EditorTab::Inspector => t("layout.tab.details") /* Details */,
            EditorTab::PlaceActors => t("layout.tab.place_actors") /* Place Actors */,
            EditorTab::StyleAndPalette => t("layout.tab.style_palette") /* Style & Palette */,
            EditorTab::GraphicsSettings => {
                t("layout.tab.graphics_settings") /* Graphics Settings */
            }
            EditorTab::WorldSettings => t("layout.tab.world_settings") /* World Settings */,
            EditorTab::EnvironmentLighting => t("layout.tab.env_light") /* Env & Light */,
            EditorTab::PostProcess => t("layout.tab.post_process") /* Post Process */,
            EditorTab::ConsoleAndHistory => t("layout.tab.output_log") /* Output Log */,
            EditorTab::Profiler => t("layout.tab.profiler") /* Profiler */,
            EditorTab::RenderDebugger => t("layout.tab.render_debugger") /* Render Debugger */,
            EditorTab::AgentPipeline => t("layout.tab.agent_harness") /* Agent Harness */,
            EditorTab::Timeline => t("layout.tab.anim_timeline") /* Anim Timeline */,
            EditorTab::Sequencer => t("layout.tab.sequencer") /* Sequencer */,
            EditorTab::AudioMixer => t("layout.tab.audio_mixer") /* Audio Mixer */,
            EditorTab::InputDebugger => t("layout.tab.enhanced_input") /* Enhanced Input */,
            EditorTab::Character3CTool => {
                t("layout.tab.character_3c_tool") /* Character 3C Tool */
            }
            EditorTab::ContentBrowser => t("layout.tab.content_browser") /* Content Browser */,
        }
    }

    pub fn closeable(self) -> bool {
        self != EditorTab::Viewport
    }

    pub fn menu_group(self) -> &'static str {
        match self {
            EditorTab::Viewport
            | EditorTab::Runtime
            | EditorTab::AssetViewer
            | EditorTab::Hierarchy
            | EditorTab::SceneList
            | EditorTab::Inspector
            | EditorTab::PlaceActors
            | EditorTab::ContentBrowser => "Core Level Editor",
            EditorTab::WorldSettings
            | EditorTab::EnvironmentLighting
            | EditorTab::PostProcess
            | EditorTab::StyleAndPalette
            | EditorTab::GraphicsSettings => "Scene & Lookdev",
            EditorTab::Sequencer | EditorTab::Timeline => "Cinematics & Animation",
            EditorTab::AudioMixer | EditorTab::InputDebugger => "Audio & Input",
            EditorTab::ConsoleAndHistory
            | EditorTab::Profiler
            | EditorTab::RenderDebugger
            | EditorTab::Character3CTool
            | EditorTab::AgentPipeline => {
                "Developer & Diagnostics"
            }
        }
    }
}

/// Built-in UE5-inspired Studio workspace layout presets.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorkspacePreset {
    /// Default UE5 Level Editor: full-height Viewport (~73%) + Top-Right Outliner + Bottom-Right Details/World/Style.
    /// Content Browser & Output Log open smoothly via Status Bar drawers (or `Ctrl+Space`).
    DefaultUe5,
    /// Classic 3-column layout: Left Outliner + Center Viewport + Right Details + Bottom Content/Output Log.
    ClassicThreeColumn,
    /// Cinematics & VFX layout: Viewport + Bottom Sequencer & Anim Timeline + Right Outliner & Details.
    CinematicsAndVfx,
    /// Painting, Lookdev & Terrain layout: Left Place Actors + Center Viewport + Right Style & Palette / Details.
    PaintingAndTerrain,
    /// Scripting & Debug layout: Viewport + Bottom Output Log / Profiler / Enhanced Input / Content Browser.
    ScriptingAndDebug,
    /// Audio & Mixing layout: Viewport + Bottom Audio Mixer & Output Log + Right Outliner & Details.
    AudioAndMixing,
}

impl WorkspacePreset {
    pub const ALL: &'static [WorkspacePreset] = &[
        WorkspacePreset::DefaultUe5,
        WorkspacePreset::ClassicThreeColumn,
        WorkspacePreset::CinematicsAndVfx,
        WorkspacePreset::PaintingAndTerrain,
        WorkspacePreset::ScriptingAndDebug,
        WorkspacePreset::AudioAndMixing,
    ];

    pub fn label(self) -> &'static str {
        match self {
            WorkspacePreset::DefaultUe5 => {
                t("layout.workspace.ue5_default_level_edit") /* UE5 Default (Level Edit) */
            }
            WorkspacePreset::ClassicThreeColumn => {
                t("layout.workspace.classic_3_column") /* Classic 3-Column */
            }
            WorkspacePreset::CinematicsAndVfx => {
                t("layout.workspace.cinematics_vfx") /* Cinematics & VFX */
            }
            WorkspacePreset::PaintingAndTerrain => {
                t("layout.workspace.painting_terrain") /* Painting & Terrain */
            }
            WorkspacePreset::ScriptingAndDebug => {
                t("layout.workspace.scripting_debug") /* Scripting & Debug */
            }
            WorkspacePreset::AudioAndMixing => {
                t("layout.workspace.audio_mixing") /* Audio & Mixing */
            }
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            WorkspacePreset::DefaultUe5 => t("layout.workspace_desc.maximized_viewport_top_right_outliner") /* Maximized Viewport + Top-Right Outliner + Bottom-Right Details (Drawers for Content & Log) */,
            WorkspacePreset::ClassicThreeColumn => t("layout.workspace_desc.left_outliner_center_viewport_right") /* Left Outliner + Center Viewport + Right Details + Bottom Output Log & Content */,
            WorkspacePreset::CinematicsAndVfx => t("layout.workspace_desc.viewport_bottom_sequencer_timeline_right") /* Viewport + Bottom Sequencer & Timeline + Right Outliner & Details */,
            WorkspacePreset::PaintingAndTerrain => t("layout.workspace_desc.viewport_right_style_palette_details") /* Viewport + Right Style & Palette / Details / World Settings + Left Place Actors */,
            WorkspacePreset::ScriptingAndDebug => t("layout.workspace_desc.viewport_right_outliner_details_bottom") /* Viewport + Right Outliner & Details + Bottom Output Log, Profiler & Input */,
            WorkspacePreset::AudioAndMixing => t("layout.workspace_desc.viewport_bottom_audio_mixer_output") /* Viewport + Bottom Audio Mixer & Output Log + Right Outliner & Details */,
        }
    }
}

/// Construct a clean `DockState<EditorTab>` for the requested `WorkspacePreset`.
pub fn build_preset_dock(preset: WorkspacePreset) -> DockState<EditorTab> {
    let mut dock = DockState::new(vec![EditorTab::Viewport, EditorTab::Runtime]);
    let s = dock.main_surface_mut();
    match preset {
        WorkspacePreset::DefaultUe5 => {
            // Pure UE5 1A+2A: 73% Viewport, Right column split 38% Outliner+SceneList / 62% Details+World+Style
            let [_vp, right] = s.split_right(
                NodeIndex::root(),
                0.73,
                vec![EditorTab::Hierarchy, EditorTab::SceneList],
            );
            let [_, _details] = s.split_below(
                right,
                0.38,
                vec![
                    EditorTab::Inspector,
                    EditorTab::WorldSettings,
                    EditorTab::EnvironmentLighting,
                    EditorTab::PostProcess,
                    EditorTab::StyleAndPalette,
                    EditorTab::GraphicsSettings,
                ],
            );
        }
        WorkspacePreset::ClassicThreeColumn => {
            let [_center, _right] = s.split_right(
                NodeIndex::root(),
                0.76,
                vec![
                    EditorTab::Inspector,
                    EditorTab::WorldSettings,
                    EditorTab::EnvironmentLighting,
                    EditorTab::PostProcess,
                    EditorTab::StyleAndPalette,
                    EditorTab::GraphicsSettings,
                ],
            );
            let [center_left, _left] = s.split_left(
                NodeIndex::root(),
                0.21,
                vec![EditorTab::Hierarchy, EditorTab::SceneList],
            );
            let [_, _bottom] = s.split_below(
                center_left,
                0.74,
                vec![EditorTab::ContentBrowser, EditorTab::ConsoleAndHistory],
            );
        }
        WorkspacePreset::CinematicsAndVfx => {
            let [vp, right] = s.split_right(NodeIndex::root(), 0.74, vec![EditorTab::Hierarchy]);
            let [_, _details] = s.split_below(
                right,
                0.38,
                vec![
                    EditorTab::Inspector,
                    EditorTab::WorldSettings,
                    EditorTab::EnvironmentLighting,
                    EditorTab::PostProcess,
                ],
            );
            let [_, _bottom] = s.split_below(
                vp,
                0.66,
                vec![
                    EditorTab::Sequencer,
                    EditorTab::Timeline,
                    EditorTab::ConsoleAndHistory,
                ],
            );
        }
        WorkspacePreset::PaintingAndTerrain => {
            let [center, right] = s.split_right(
                NodeIndex::root(),
                0.74,
                vec![
                    EditorTab::StyleAndPalette,
                    EditorTab::EnvironmentLighting,
                    EditorTab::PostProcess,
                    EditorTab::Inspector,
                    EditorTab::WorldSettings,
                ],
            );
            let [_, _out] = s.split_above(right, 0.36, vec![EditorTab::Hierarchy]);
            let [_, _left] = s.split_left(center, 0.20, vec![EditorTab::PlaceActors]);
        }
        WorkspacePreset::ScriptingAndDebug => {
            let [vp, right] = s.split_right(NodeIndex::root(), 0.75, vec![EditorTab::Hierarchy]);
            let [_, _details] = s.split_below(
                right,
                0.36,
                vec![EditorTab::Inspector, EditorTab::RenderDebugger],
            );
            let [_, _bottom] = s.split_below(
                vp,
                0.66,
                vec![
                    EditorTab::ConsoleAndHistory,
                    EditorTab::Profiler,
                    EditorTab::InputDebugger,
                    EditorTab::Character3CTool,
                    EditorTab::ContentBrowser,
                ],
            );
        }
        WorkspacePreset::AudioAndMixing => {
            let [vp, right] = s.split_right(NodeIndex::root(), 0.75, vec![EditorTab::Hierarchy]);
            let [_, _details] = s.split_below(right, 0.36, vec![EditorTab::Inspector]);
            let [_, _bottom] = s.split_below(
                vp,
                0.64,
                vec![EditorTab::AudioMixer, EditorTab::ConsoleAndHistory],
            );
        }
    }
    dock
}

pub fn is_tab_open(dock: &DockState<EditorTab>, tab: EditorTab) -> bool {
    dock.find_tab(&tab).is_some()
}

/// Focus an existing tab or smartly dock it into its canonical UE5 region if currently closed.
pub fn focus_or_open_tab(dock: &mut DockState<EditorTab>, tab: EditorTab) {
    if let Some(loc) = dock.find_tab(&tab) {
        dock.set_active_tab(loc);
        return;
    }

    // Prefer grouping into a sibling tab's existing leaf node when available
    let preferred_siblings: &[EditorTab] = match tab {
        EditorTab::Inspector
        | EditorTab::WorldSettings
        | EditorTab::EnvironmentLighting
        | EditorTab::PostProcess
        | EditorTab::StyleAndPalette
        | EditorTab::GraphicsSettings
        | EditorTab::RenderDebugger
        | EditorTab::Character3CTool
        | EditorTab::AgentPipeline => &[
            EditorTab::Inspector,
            EditorTab::WorldSettings,
            EditorTab::EnvironmentLighting,
            EditorTab::PostProcess,
            EditorTab::StyleAndPalette,
            EditorTab::GraphicsSettings,
            EditorTab::RenderDebugger,
            EditorTab::Character3CTool,
            EditorTab::AgentPipeline,
        ],
        EditorTab::Hierarchy => &[EditorTab::SceneList, EditorTab::PlaceActors],
        EditorTab::SceneList => &[EditorTab::Hierarchy, EditorTab::PlaceActors],
        EditorTab::PlaceActors => &[EditorTab::Hierarchy, EditorTab::SceneList],
        EditorTab::ContentBrowser
        | EditorTab::ConsoleAndHistory
        | EditorTab::Profiler
        | EditorTab::Timeline
        | EditorTab::Sequencer
        | EditorTab::AudioMixer
        | EditorTab::InputDebugger => &[
            EditorTab::ConsoleAndHistory,
            EditorTab::ContentBrowser,
            EditorTab::Sequencer,
            EditorTab::Timeline,
            EditorTab::Profiler,
            EditorTab::AudioMixer,
            EditorTab::InputDebugger,
        ],
        EditorTab::AssetViewer | EditorTab::Runtime => &[EditorTab::Viewport],
        EditorTab::Viewport => &[],
    };

    for &sib in preferred_siblings {
        if let Some((surf, node, _)) = dock.find_tab(&sib) {
            dock.set_focused_node_and_surface((surf, node));
            dock.push_to_focused_leaf(tab);
            return;
        }
    }

    // Otherwise split cleanly from Viewport (or root)
    let anchor = dock
        .find_tab(&EditorTab::Viewport)
        .map(|(_, node, _)| node)
        .unwrap_or(NodeIndex::root());

    let surface = dock.main_surface_mut();
    match tab {
        EditorTab::PlaceActors => {
            surface.split_left(anchor, 0.22, vec![tab]);
        }
        EditorTab::Hierarchy
        | EditorTab::SceneList
        | EditorTab::Inspector
        | EditorTab::WorldSettings
        | EditorTab::EnvironmentLighting
        | EditorTab::PostProcess
        | EditorTab::StyleAndPalette
        | EditorTab::GraphicsSettings
        | EditorTab::RenderDebugger
        | EditorTab::Character3CTool
        | EditorTab::AgentPipeline => {
            surface.split_right(anchor, 0.74, vec![tab]);
        }
        EditorTab::Viewport => {
            surface.push_to_first_leaf(tab);
        }
        _ => {
            let _ = surface.split(anchor, Split::Below, 0.70, egui_dock::Node::leaf(tab));
        }
    }
    if let Some(loc) = dock.find_tab(&tab) {
        dock.set_active_tab(loc);
    }
}

/// Toggle a non-Viewport tab open or closed from the `Window` menu.
pub fn toggle_tab(dock: &mut DockState<EditorTab>, tab: EditorTab) {
    if tab == EditorTab::Viewport {
        focus_or_open_tab(dock, tab);
        return;
    }
    if let Some(loc) = dock.find_tab(&tab) {
        dock.remove_tab(loc);
    } else {
        focus_or_open_tab(dock, tab);
    }
}

#[derive(Serialize, Deserialize)]
struct PersistedLayout {
    schema_version: u32,
    dock_state: DockState<EditorTab>,
}

fn fallback_splax_home() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(|h| PathBuf::from(h).join(".splax"))
}

pub fn layout_file_path(project_root: Option<&Path>) -> Option<PathBuf> {
    project_root
        .map(|r| r.join(STUDIO_LAYOUT_REL_PATH))
        .or_else(|| fallback_splax_home().map(|h| h.join("studio_layout.ron")))
}

pub fn named_layouts_dir(project_root: Option<&Path>) -> Option<PathBuf> {
    project_root
        .map(|r| r.join(STUDIO_LAYOUTS_DIR_REL))
        .or_else(|| fallback_splax_home().map(|h| h.join("layouts")))
}

fn is_windows_reserved_device_name(stem: &str) -> bool {
    let base = stem.split('.').next().unwrap_or(stem);
    matches!(
        base.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

/// Sanitize a user-entered layout name into a safe cross-platform filename stem (preserving Unicode/CJK).
pub fn sanitize_layout_name(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|&c| {
            !matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
                && !c.is_control()
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.').trim();
    if trimmed.is_empty() {
        return None;
    }
    let truncated: String = trimmed.chars().take(48).collect();
    let final_name = truncated.trim().trim_matches('.').trim();
    if final_name.is_empty() || is_windows_reserved_device_name(final_name) {
        None
    } else {
        Some(final_name.to_string())
    }
}

fn resolve_named_layout_path(dir: &Path, safe_name: &str) -> Result<PathBuf, String> {
    let file_name = format!("{safe_name}.ron");
    let rel = Path::new(&file_name);
    let mut comps = rel.components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => {}
        _ => return Err(format!("Unsafe layout filename '{file_name}'")),
    }
    let path = dir.join(rel);
    if path.parent() != Some(dir) {
        return Err(format!("Resolved layout path escapes '{}'", dir.display()));
    }
    Ok(path)
}

/// List all saved named layout stems inside `.splax/layouts/` (sorted alphabetically).
pub fn list_named_layouts(project_root: Option<&Path>) -> Vec<String> {
    let Some(dir) = named_layouts_dir(project_root) else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("ron"))
        {
            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                if sanitize_layout_name(stem).as_deref() == Some(stem) {
                    names.push(stem.to_string());
                }
            }
        }
    }
    names.sort();
    names
}

pub fn save_named_layout(
    dock: &DockState<EditorTab>,
    project_root: Option<&Path>,
    raw_name: &str,
) -> Result<(String, PathBuf), String> {
    let name = sanitize_layout_name(raw_name).ok_or_else(|| {
        (t("layout.err.invalid_name") /* Layout name cannot be empty, reserved, or contain invalid filename characters */).to_string()
    })?;
    let dir = named_layouts_dir(project_root)
        .ok_or_else(|| (t("layout.err.no_storage_dir") /* No layout storage directory available */).to_string())?;
    let path = resolve_named_layout_path(&dir, &name)?;
    save_layout_ron(dock, &path)?;
    // Also persist as active default layout so reopening Studio restores it automatically
    if let Some(active_path) = layout_file_path(project_root) {
        let _ = save_layout_ron(dock, &active_path);
    }
    Ok((name, path))
}

pub fn load_named_layout(
    project_root: Option<&Path>,
    name: &str,
) -> Result<DockState<EditorTab>, String> {
    let safe = sanitize_layout_name(name)
        .filter(|s| s == name)
        .ok_or_else(|| tf("layout.err.invalid_layout_name", &[("name", &name)]) /* Invalid layout name '{name}' */)?;
    let dir = named_layouts_dir(project_root)
        .ok_or_else(|| (t("layout.err.no_storage_dir") /* No layout storage directory available */).to_string())?;
    let path = resolve_named_layout_path(&dir, &safe)?;
    let dock = load_layout_ron(&path).ok_or_else(|| {
        tf("layout.err.load_failed", &[("path", &path.display())]) /* Failed loading layout from '{path}' */
    })?;
    if let Some(active_path) = layout_file_path(project_root) {
        let _ = save_layout_ron(&dock, &active_path);
    }
    Ok(dock)
}

pub fn delete_named_layout(project_root: Option<&Path>, name: &str) -> Result<(), String> {
    let safe = sanitize_layout_name(name)
        .filter(|s| s == name)
        .ok_or_else(|| tf("layout.err.invalid_layout_name", &[("name", &name)]) /* Invalid layout name '{name}' */)?;
    let dir = named_layouts_dir(project_root)
        .ok_or_else(|| (t("layout.err.no_storage_dir") /* No layout storage directory available */).to_string())?;
    let path = resolve_named_layout_path(&dir, &safe)?;
    if path.exists() {
        std::fs::remove_file(&path).map_err(|e| {
            tf("layout.err.delete_failed", &[("path", &path.display()), ("e", &e)]) /* Failed deleting layout '{path}': {e} */
        })?;
    }
    Ok(())
}

pub fn save_layout_ron(dock: &DockState<EditorTab>, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating layout dir '{}': {e}", parent.display()))?;
        }
    }
    let payload = PersistedLayout {
        schema_version: STUDIO_LAYOUT_SCHEMA_VERSION,
        dock_state: dock.clone(),
    };
    let text = ron::ser::to_string_pretty(&payload, ron::ser::PrettyConfig::default())
        .map_err(|e| format!("Failed serializing studio layout: {e}"))?;
    std::fs::write(path, text)
        .map_err(|e| format!("Failed writing studio layout '{}': {e}", path.display()))
}

pub fn load_layout_ron(path: &Path) -> Option<DockState<EditorTab>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut parsed: PersistedLayout = ron::from_str(&text).ok()?;
    // Strip legacy embedded `AgentPipeline` tabs now that Agent Harness runs as an external window.
    while let Some(loc) = parsed.dock_state.find_tab(&EditorTab::AgentPipeline) {
        parsed.dock_state.remove_tab(loc);
    }
    if parsed.dock_state.find_tab(&EditorTab::Viewport).is_none() {
        return None;
    }
    // One-time schema v1 -> v2 migration: inject `RunTime` beside `Viewport` without hijacking focus.
    // Layouts saved at schema_version >= 2 respect an intentionally closed `RunTime` tab!
    if parsed.schema_version < STUDIO_LAYOUT_SCHEMA_VERSION
        && parsed.dock_state.find_tab(&EditorTab::Runtime).is_none()
    {
        if let Some((surf, node, vp_tab_idx)) = parsed.dock_state.find_tab(&EditorTab::Viewport) {
            parsed.dock_state.set_focused_node_and_surface((surf, node));
            parsed.dock_state.push_to_focused_leaf(EditorTab::Runtime);
            parsed.dock_state.set_active_tab((surf, node, vp_tab_idx));
        }
    }
    // Auto-inject `SceneList` next to `Hierarchy` for legacy `.splax/studio_layout.ron` files
    // while preserving `Hierarchy` as the active tab so the user's current view does not jump.
    if parsed.dock_state.find_tab(&EditorTab::SceneList).is_none() {
        if let Some((surf, node, hier_idx)) = parsed.dock_state.find_tab(&EditorTab::Hierarchy) {
            parsed.dock_state.set_focused_node_and_surface((surf, node));
            parsed.dock_state.push_to_focused_leaf(EditorTab::SceneList);
            parsed.dock_state.set_active_tab((surf, node, hier_idx));
        }
    }
    Some(parsed.dock_state)
}

/// Cached UI state for the top-right Window Layout Save/Load menu.
#[derive(Clone, Debug)]
pub struct LayoutMenuState {
    pub save_name_draft: String,
    pub active_layout_name: Option<String>,
    pub saved_layouts_cache: Vec<String>,
    pub dirty_rescan: bool,
}

impl Default for LayoutMenuState {
    fn default() -> Self {
        Self {
            save_name_draft: String::new(),
            active_layout_name: None,
            saved_layouts_cache: Vec::new(),
            dirty_rescan: true,
        }
    }
}

impl LayoutMenuState {
    pub fn ensure_scanned(&mut self, project_root: Option<&Path>) {
        if self.dirty_rescan {
            self.saved_layouts_cache = list_named_layouts(project_root);
            self.dirty_rescan = false;
        }
    }

    pub fn invalidate_for_project_switch(&mut self) {
        self.active_layout_name = None;
        self.save_name_draft.clear();
        self.saved_layouts_cache.clear();
        self.dirty_rescan = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_workspace_presets_contain_viewport_and_roundtrip_ron() {
        let tmp = std::env::temp_dir().join(format!("splax_layout_test_{}.ron", std::process::id()));
        for &preset in WorkspacePreset::ALL {
            let mut dock = build_preset_dock(preset);
            assert!(
                is_tab_open(&dock, EditorTab::Viewport),
                "Preset {preset:?} must include Viewport"
            );
            assert!(
                is_tab_open(&dock, EditorTab::Runtime),
                "Preset {preset:?} must include RunTime"
            );
            // Toggle Runtime closed & re-open cleanly
            toggle_tab(&mut dock, EditorTab::Runtime);
            assert!(!is_tab_open(&dock, EditorTab::Runtime));
            toggle_tab(&mut dock, EditorTab::Runtime);
            assert!(is_tab_open(&dock, EditorTab::Runtime));
            // Toggle Sequencer open & closed cleanly
            let was_open = is_tab_open(&dock, EditorTab::Sequencer);
            toggle_tab(&mut dock, EditorTab::Sequencer);
            assert_eq!(is_tab_open(&dock, EditorTab::Sequencer), !was_open);
            focus_or_open_tab(&mut dock, EditorTab::ContentBrowser);
            assert!(is_tab_open(&dock, EditorTab::ContentBrowser));
        }

        let default_dock = build_preset_dock(WorkspacePreset::DefaultUe5);
        assert!(is_tab_open(&default_dock, EditorTab::Runtime));
        assert!(is_tab_open(&default_dock, EditorTab::Hierarchy));
        assert!(is_tab_open(&default_dock, EditorTab::Inspector));
        assert!(is_tab_open(&default_dock, EditorTab::WorldSettings));
        assert!(is_tab_open(&default_dock, EditorTab::EnvironmentLighting));
        assert!(is_tab_open(&default_dock, EditorTab::PostProcess));
        assert!(is_tab_open(&default_dock, EditorTab::StyleAndPalette));
        assert!(is_tab_open(&default_dock, EditorTab::GraphicsSettings));
        assert!(!is_tab_open(&default_dock, EditorTab::ContentBrowser));
        save_layout_ron(&default_dock, &tmp).expect("save_layout_ron");
        let loaded = load_layout_ron(&tmp).expect("load_layout_ron");
        assert!(is_tab_open(&loaded, EditorTab::Viewport));
        assert!(is_tab_open(&loaded, EditorTab::Runtime));
        assert!(is_tab_open(&loaded, EditorTab::Hierarchy));
        assert!(is_tab_open(&loaded, EditorTab::EnvironmentLighting));
        assert!(is_tab_open(&loaded, EditorTab::PostProcess));
        assert!(is_tab_open(&loaded, EditorTab::GraphicsSettings));
        assert!(!EditorTab::ALL.contains(&EditorTab::AgentPipeline));
        assert!(EditorTab::ALL.contains(&EditorTab::Character3CTool));

        // Character 3C Tool tab docks cleanly and round-trips through studio_layout.ron
        let mut c3_dock = build_preset_dock(WorkspacePreset::ScriptingAndDebug);
        assert!(is_tab_open(&c3_dock, EditorTab::Character3CTool));
        toggle_tab(&mut c3_dock, EditorTab::Character3CTool);
        assert!(!is_tab_open(&c3_dock, EditorTab::Character3CTool));
        focus_or_open_tab(&mut c3_dock, EditorTab::Character3CTool);
        assert!(is_tab_open(&c3_dock, EditorTab::Character3CTool));
        save_layout_ron(&c3_dock, &tmp).expect("save c3 layout");
        let loaded_c3 = load_layout_ron(&tmp).expect("load c3 layout");
        assert!(is_tab_open(&loaded_c3, EditorTab::Character3CTool));

        // Legacy layout containing embedded `AgentPipeline` and missing `SceneList` must load
        // cleanly, strip `AgentPipeline`, and auto-inject `SceneList` next to `Hierarchy`.
        let mut legacy_dock = build_preset_dock(WorkspacePreset::DefaultUe5);
        if let Some(sl_loc) = legacy_dock.find_tab(&EditorTab::SceneList) {
            legacy_dock.remove_tab(sl_loc);
        }
        assert!(!is_tab_open(&legacy_dock, EditorTab::SceneList));
        focus_or_open_tab(&mut legacy_dock, EditorTab::AgentPipeline);
        assert!(is_tab_open(&legacy_dock, EditorTab::AgentPipeline));
        save_layout_ron(&legacy_dock, &tmp).expect("save legacy");
        let stripped = load_layout_ron(&tmp).expect("load legacy stripped");
        assert!(is_tab_open(&stripped, EditorTab::Viewport));
        assert!(is_tab_open(&stripped, EditorTab::SceneList));
        assert!(!is_tab_open(&stripped, EditorTab::AgentPipeline));

        // Schema v2 layout with RunTime intentionally closed must keep it closed on reload!
        let mut closed_rt_dock = build_preset_dock(WorkspacePreset::DefaultUe5);
        toggle_tab(&mut closed_rt_dock, EditorTab::Runtime);
        assert!(!is_tab_open(&closed_rt_dock, EditorTab::Runtime));
        save_layout_ron(&closed_rt_dock, &tmp).expect("save v2 closed runtime");
        let reloaded_v2 = load_layout_ron(&tmp).expect("load v2 closed runtime");
        assert!(
            !is_tab_open(&reloaded_v2, EditorTab::Runtime),
            "v2 layout must respect intentionally closed RunTime tab"
        );

        // Legacy schema v1 layout missing RunTime must auto-inject RunTime once!
        let legacy_v1 = PersistedLayout {
            schema_version: 1,
            dock_state: closed_rt_dock,
        };
        let legacy_v1_ron =
            ron::ser::to_string_pretty(&legacy_v1, ron::ser::PrettyConfig::default()).unwrap();
        std::fs::write(&tmp, legacy_v1_ron).unwrap();
        let migrated = load_layout_ron(&tmp).expect("load legacy v1 layout");
        assert!(
            is_tab_open(&migrated, EditorTab::Runtime),
            "Legacy v1 layout migration must auto-inject RunTime tab"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn named_layouts_save_list_load_delete_and_sanitize() {
        assert_eq!(
            sanitize_layout_name("  渲染调试布局  ").as_deref(),
            Some("渲染调试布局")
        );
        assert_eq!(sanitize_layout_name("../bad:name*?"), Some("badname".into()));
        assert_eq!(sanitize_layout_name("   ...   "), None);
        assert_eq!(sanitize_layout_name("CON"), None);
        assert_eq!(sanitize_layout_name("nul.layout"), None);
        assert_eq!(sanitize_layout_name("com1"), None);
        assert_eq!(sanitize_layout_name("LPT9"), None);
        assert_eq!(sanitize_layout_name("a\x00\nb"), Some("ab".into()));

        // Truncation at 48 chars followed by trailing dot/space trimming
        let long_with_dot = format!("{}.trailing", "a".repeat(47));
        assert_eq!(
            sanitize_layout_name(&long_with_dot).as_deref(),
            Some("a".repeat(47).as_str())
        );

        let root = std::env::temp_dir().join(format!(
            "splax_named_layouts_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let mut dock = build_preset_dock(WorkspacePreset::DefaultUe5);
        focus_or_open_tab(&mut dock, EditorTab::RenderDebugger);

        let (saved_name, _) =
            save_named_layout(&dock, Some(&root), "渲染调试").expect("save_named_layout");
        assert_eq!(saved_name, "渲染调试");

        let list = list_named_layouts(Some(&root));
        assert_eq!(list, vec!["渲染调试".to_string()]);

        // Traversal-like raw input must NOT load or delete an existing sanitized layout
        assert!(load_named_layout(Some(&root), "../渲染调试").is_err());
        assert!(delete_named_layout(Some(&root), "../渲染调试").is_err());
        assert_eq!(list_named_layouts(Some(&root)), vec!["渲染调试".to_string()]);

        let loaded = load_named_layout(Some(&root), "渲染调试").expect("load_named_layout");
        assert!(is_tab_open(&loaded, EditorTab::RenderDebugger));
        assert!(is_tab_open(&loaded, EditorTab::Viewport));

        // Active studio_layout.ron should also be updated automatically
        let active_path = layout_file_path(Some(&root)).expect("active path");
        let active = load_layout_ron(&active_path).expect("active studio_layout.ron");
        assert!(is_tab_open(&active, EditorTab::RenderDebugger));

        delete_named_layout(Some(&root), "渲染调试").expect("delete_named_layout");
        assert!(list_named_layouts(Some(&root)).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_layout_ron_rejects_unknown_tab_variants_without_panicking() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_layout_unknown_variant_{}.ron",
            std::process::id()
        ));
        let bogus = r#"(schema_version: 1, dock_state: (main_surface: [Leaf(rect: (min: (x: 0.0, y: 0.0), max: (x: 100.0, y: 100.0)), viewport: (min: (x: 0.0, y: 0.0), max: (x: 100.0, y: 100.0)), tabs: [Viewport, UnknownLegacyTab], active: 0, scroll: 0.0)]))"#;
        std::fs::write(&tmp, bogus).unwrap();
        assert!(load_layout_ron(&tmp).is_none());
        let _ = std::fs::remove_file(&tmp);
    }
}
