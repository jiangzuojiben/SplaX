//! UE5-style Tab Registry, Workspace Layout Presets, Window Menu Toggle & `.splax/studio_layout.ron` Persistence.

use crate::i18n::{UiLanguage, t, t_lang};
use egui_dock::{DockState, NodeIndex, Split};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const STUDIO_LAYOUT_REL_PATH: &str = ".splax/studio_layout.ron";
pub const STUDIO_LAYOUTS_DIR_REL: &str = ".splax/layouts";

/// Dockable Studio tabs (serializable for `.splax/studio_layout.ron` persistence).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EditorTab {
    Viewport,
    #[serde(alias = "Game")]
    Runtime,
    #[serde(alias = "Outliner")]
    Hierarchy,
    #[serde(alias = "Details")]
    Inspector,
    SceneList,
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
    ElementDebugger,
    Character3CTool,
    PhysicsWorkbench,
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
        EditorTab::ElementDebugger,
        EditorTab::Character3CTool,
        EditorTab::PhysicsWorkbench,
    ];

    pub const MENU_GROUPS: &'static [&'static str] = &[
        "Core Level Editor",
        "Scene & Lookdev",
        "Cinematics & Animation",
        "Audio & Input",
        "Developer & Diagnostics",
    ];

    /// Clean, emoji-free UE5 tab title (localized; icons are drawn as crisp vectors in the tab bar / window menu).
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
            EditorTab::GraphicsSettings => t("layout.tab.graphics_settings") /* Graphics Settings */,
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
            EditorTab::ElementDebugger => t("layout.tab.element_debugger") /* Element Debugger */,
            EditorTab::Character3CTool => t("layout.tab.character_3c_tool") /* Character 3C Tool */,
            EditorTab::PhysicsWorkbench => t("layout.tab.physics_workbench") /* Physics Workbench */,
            EditorTab::ContentBrowser => t("layout.tab.content_browser") /* Content Browser */,
        }
    }

    /// Stable English title used for bilingual Command Palette keyword search.
    pub fn title_en(self) -> &'static str {
        match self {
            EditorTab::Viewport => t_lang(UiLanguage::EnUs, "layout.tab.viewport") /* Viewport */,
            EditorTab::Runtime => t_lang(UiLanguage::EnUs, "layout.tab.runtime") /* RunTime */,
            EditorTab::AssetViewer => t_lang(UiLanguage::EnUs, "layout.tab.asset_viewer") /* Asset Viewer */,
            EditorTab::Hierarchy => t_lang(UiLanguage::EnUs, "layout.tab.outliner") /* Outliner */,
            EditorTab::SceneList => t_lang(UiLanguage::EnUs, "layout.tab.scene_list") /* Scene List */,
            EditorTab::Inspector => t_lang(UiLanguage::EnUs, "layout.tab.details") /* Details */,
            EditorTab::PlaceActors => t_lang(UiLanguage::EnUs, "layout.tab.place_actors") /* Place Actors */,
            EditorTab::StyleAndPalette => t_lang(UiLanguage::EnUs, "layout.tab.style_palette") /* Style & Palette */,
            EditorTab::GraphicsSettings => t_lang(UiLanguage::EnUs, "layout.tab.graphics_settings") /* Graphics Settings */,
            EditorTab::WorldSettings => t_lang(UiLanguage::EnUs, "layout.tab.world_settings") /* World Settings */,
            EditorTab::EnvironmentLighting => t_lang(UiLanguage::EnUs, "layout.tab.env_light") /* Env & Light */,
            EditorTab::PostProcess => t_lang(UiLanguage::EnUs, "layout.tab.post_process") /* Post Process */,
            EditorTab::ConsoleAndHistory => t_lang(UiLanguage::EnUs, "layout.tab.output_log") /* Output Log */,
            EditorTab::Profiler => t_lang(UiLanguage::EnUs, "layout.tab.profiler") /* Profiler */,
            EditorTab::RenderDebugger => t_lang(UiLanguage::EnUs, "layout.tab.render_debugger") /* Render Debugger */,
            EditorTab::AgentPipeline => t_lang(UiLanguage::EnUs, "layout.tab.agent_harness") /* Agent Harness */,
            EditorTab::Timeline => t_lang(UiLanguage::EnUs, "layout.tab.anim_timeline") /* Anim Timeline */,
            EditorTab::Sequencer => t_lang(UiLanguage::EnUs, "layout.tab.sequencer") /* Sequencer */,
            EditorTab::AudioMixer => t_lang(UiLanguage::EnUs, "layout.tab.audio_mixer") /* Audio Mixer */,
            EditorTab::InputDebugger => t_lang(UiLanguage::EnUs, "layout.tab.enhanced_input") /* Enhanced Input */,
            EditorTab::ElementDebugger => t_lang(UiLanguage::EnUs, "layout.tab.element_debugger") /* Element Debugger */,
            EditorTab::Character3CTool => t_lang(UiLanguage::EnUs, "layout.tab.character_3c_tool") /* Character 3C Tool */,
            EditorTab::PhysicsWorkbench => t_lang(UiLanguage::EnUs, "layout.tab.physics_workbench") /* Physics Workbench */,
            EditorTab::ContentBrowser => t_lang(UiLanguage::EnUs, "layout.tab.content_browser") /* Content Browser */,
        }
    }

    /// Localized display heading for a `MENU_GROUPS` key.
    pub fn menu_group_label(group: &'static str) -> &'static str {
        match group {
            "Core Level Editor" => t("layout.tab_group.core_level_editor") /* Core Level Editor */,
            "Scene & Lookdev" => t("layout.tab_group.scene_lookdev") /* Scene & Lookdev */,
            "Cinematics & Animation" => t("layout.tab_group.cinematics_animation") /* Cinematics & Animation */,
            "Audio & Input" => t("layout.tab_group.audio_input") /* Audio & Input */,
            "Developer & Diagnostics" => t("layout.tab_group.developer_diagnostics") /* Developer & Diagnostics */,
            other => other,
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
            | EditorTab::ElementDebugger
            | EditorTab::Character3CTool
            | EditorTab::PhysicsWorkbench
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
            WorkspacePreset::DefaultUe5 => t("layout.workspace.ue5_default_level_edit") /* UE5 Default (Level Edit) */,
            WorkspacePreset::ClassicThreeColumn => t("layout.workspace.classic_3_column") /* Classic 3-Column */,
            WorkspacePreset::CinematicsAndVfx => t("layout.workspace.cinematics_vfx") /* Cinematics & VFX */,
            WorkspacePreset::PaintingAndTerrain => t("layout.workspace.painting_terrain") /* Painting & Terrain */,
            WorkspacePreset::ScriptingAndDebug => t("layout.workspace.scripting_debug") /* Scripting & Debug */,
            WorkspacePreset::AudioAndMixing => t("layout.workspace.audio_mixing") /* Audio & Mixing */,
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            WorkspacePreset::DefaultUe5 => t_lang(UiLanguage::EnUs, "layout.workspace.ue5_default_level_edit") /* UE5 Default (Level Edit) */,
            WorkspacePreset::ClassicThreeColumn => t_lang(UiLanguage::EnUs, "layout.workspace.classic_3_column") /* Classic 3-Column */,
            WorkspacePreset::CinematicsAndVfx => t_lang(UiLanguage::EnUs, "layout.workspace.cinematics_vfx") /* Cinematics & VFX */,
            WorkspacePreset::PaintingAndTerrain => t_lang(UiLanguage::EnUs, "layout.workspace.painting_terrain") /* Painting & Terrain */,
            WorkspacePreset::ScriptingAndDebug => t_lang(UiLanguage::EnUs, "layout.workspace.scripting_debug") /* Scripting & Debug */,
            WorkspacePreset::AudioAndMixing => t_lang(UiLanguage::EnUs, "layout.workspace.audio_mixing") /* Audio & Mixing */,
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
            // Pure UE5 1A+2A: 73% Viewport, Right column split 38% Outliner/SceneList/PlaceActors / 62% Details+World+Style
            let [_vp, right] = s.split_right(
                NodeIndex::root(),
                0.73,
                vec![
                    EditorTab::Hierarchy,
                    EditorTab::SceneList,
                    EditorTab::PlaceActors,
                ],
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
                vec![
                    EditorTab::Hierarchy,
                    EditorTab::SceneList,
                    EditorTab::PlaceActors,
                ],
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
                    EditorTab::ElementDebugger,
                    EditorTab::Character3CTool,
                    EditorTab::PhysicsWorkbench,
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
        | EditorTab::ElementDebugger
        | EditorTab::Character3CTool
        | EditorTab::PhysicsWorkbench
        | EditorTab::AgentPipeline => &[
            EditorTab::Inspector,
            EditorTab::WorldSettings,
            EditorTab::EnvironmentLighting,
            EditorTab::PostProcess,
            EditorTab::StyleAndPalette,
            EditorTab::GraphicsSettings,
            EditorTab::RenderDebugger,
            EditorTab::ElementDebugger,
            EditorTab::Character3CTool,
            EditorTab::PhysicsWorkbench,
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
        | EditorTab::ElementDebugger
        | EditorTab::Character3CTool
        | EditorTab::PhysicsWorkbench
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
        None
    } else {
        Some(trimmed.chars().take(48).collect())
    }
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
                if !stem.trim().is_empty() {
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
    let name = sanitize_layout_name(raw_name)
        .ok_or_else(|| "Layout name cannot be empty or contain invalid filename characters".to_string())?;
    let dir = named_layouts_dir(project_root)
        .ok_or_else(|| "No layout storage directory available".to_string())?;
    let path = dir.join(format!("{name}.ron"));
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
        .ok_or_else(|| format!("Invalid layout name '{name}'"))?;
    let dir = named_layouts_dir(project_root)
        .ok_or_else(|| "No layout storage directory available".to_string())?;
    let path = dir.join(format!("{safe}.ron"));
    let dock = load_layout_ron(&path)
        .ok_or_else(|| format!("Failed loading layout from '{}'", path.display()))?;
    if let Some(active_path) = layout_file_path(project_root) {
        let _ = save_layout_ron(&dock, &active_path);
    }
    Ok(dock)
}

pub fn delete_named_layout(project_root: Option<&Path>, name: &str) -> Result<(), String> {
    let safe = sanitize_layout_name(name)
        .ok_or_else(|| format!("Invalid layout name '{name}'"))?;
    let dir = named_layouts_dir(project_root)
        .ok_or_else(|| "No layout storage directory available".to_string())?;
    let path = dir.join(format!("{safe}.ron"));
    if path.exists() {
        std::fs::remove_file(&path)
            .map_err(|e| format!("Failed deleting layout '{}': {e}", path.display()))?;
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
        schema_version: 1,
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
    // Auto-inject Unity-style `RunTime` tab beside `Viewport` when loading older saved layouts.
    if parsed.dock_state.find_tab(&EditorTab::Runtime).is_none() {
        if let Some((surf, node, vp_idx)) = parsed.dock_state.find_tab(&EditorTab::Viewport) {
            parsed.dock_state.set_focused_node_and_surface((surf, node));
            parsed.dock_state.push_to_focused_leaf(EditorTab::Runtime);
            parsed.dock_state.set_active_tab((surf, node, vp_idx));
        }
    }
    // Auto-inject `SceneList` tab beside `Hierarchy` when loading older saved layouts.
    if parsed.dock_state.find_tab(&EditorTab::SceneList).is_none() {
        if let Some((surf, node, h_idx)) = parsed.dock_state.find_tab(&EditorTab::Hierarchy) {
            parsed.dock_state.set_focused_node_and_surface((surf, node));
            parsed.dock_state.push_to_focused_leaf(EditorTab::SceneList);
            parsed.dock_state.set_active_tab((surf, node, h_idx));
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
                "Preset {preset:?} must include RunTime tab"
            );
            // Toggle Sequencer open & closed cleanly
            let was_open = is_tab_open(&dock, EditorTab::Sequencer);
            toggle_tab(&mut dock, EditorTab::Sequencer);
            assert_eq!(is_tab_open(&dock, EditorTab::Sequencer), !was_open);
            focus_or_open_tab(&mut dock, EditorTab::ContentBrowser);
            assert!(is_tab_open(&dock, EditorTab::ContentBrowser));
        }

        let default_dock = build_preset_dock(WorkspacePreset::DefaultUe5);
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
        assert!(is_tab_open(&loaded, EditorTab::Hierarchy));
        assert!(is_tab_open(&loaded, EditorTab::EnvironmentLighting));
        assert!(is_tab_open(&loaded, EditorTab::PostProcess));
        assert!(is_tab_open(&loaded, EditorTab::GraphicsSettings));
        assert!(!EditorTab::ALL.contains(&EditorTab::AgentPipeline));

        // Legacy layout containing embedded `AgentPipeline` must load cleanly and strip it
        let mut legacy_dock = build_preset_dock(WorkspacePreset::DefaultUe5);
        focus_or_open_tab(&mut legacy_dock, EditorTab::AgentPipeline);
        assert!(is_tab_open(&legacy_dock, EditorTab::AgentPipeline));
        save_layout_ron(&legacy_dock, &tmp).expect("save legacy");
        let stripped = load_layout_ron(&tmp).expect("load legacy stripped");
        assert!(is_tab_open(&stripped, EditorTab::Viewport));
        assert!(!is_tab_open(&stripped, EditorTab::AgentPipeline));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn named_layouts_save_list_load_delete_and_sanitize() {
        assert_eq!(
            sanitize_layout_name("  元素调试布局  ").as_deref(),
            Some("元素调试布局")
        );
        assert_eq!(sanitize_layout_name("../bad:name*?"), Some("badname".into()));
        assert_eq!(sanitize_layout_name("   ...   "), None);

        let root = std::env::temp_dir().join(format!("splax_named_layouts_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let mut dock = build_preset_dock(WorkspacePreset::DefaultUe5);
        focus_or_open_tab(&mut dock, EditorTab::ElementDebugger);

        let (saved_name, _) =
            save_named_layout(&dock, Some(&root), "元素调试").expect("save_named_layout");
        assert_eq!(saved_name, "元素调试");

        let list = list_named_layouts(Some(&root));
        assert_eq!(list, vec!["元素调试".to_string()]);

        let loaded = load_named_layout(Some(&root), "元素调试").expect("load_named_layout");
        assert!(is_tab_open(&loaded, EditorTab::ElementDebugger));
        assert!(is_tab_open(&loaded, EditorTab::Viewport));

        delete_named_layout(Some(&root), "元素调试").expect("delete_named_layout");
        assert!(list_named_layouts(Some(&root)).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
