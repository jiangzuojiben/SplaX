//! Modular Harness Tools Suite (`apps/harness/src/tools/`).
//!
//! Single modular implementation shared across three surfaces:
//! 1. **Declarative Canvas Node Bindings** (`WorkflowNodeDef::canvas_tools` in `.workflow.json`)
//! 2. **Draggable Standalone Canvas `ToolCard`s** (`+ Add Tool Card` on the 2D Unreal Canvas)
//! 3. **Top-level `Harness Tools` Tab** (standalone utility dock usable even without an active Workflow Run)

pub mod lookdev_tool;
pub mod looks_tool;
pub mod scopes_tool;

use crate::canvas_view::ImageTextureCache;
use engine_core::i18n::t;
use engine_pipeline::{MasterLightRigPreset, ShowLookPreset, WorkflowNodeDef};
use std::path::{Path, PathBuf};

/// Declarative metadata for a modular Canvas / Harness Tool.
#[derive(Copy, Clone, Debug)]
pub struct CanvasToolSpec {
    pub id: &'static str,
    title_fn: fn() -> &'static str,
    subtitle_fn: fn() -> &'static str,
    category_fn: fn() -> &'static str,
}

impl CanvasToolSpec {
    pub fn title(&self) -> &'static str {
        (self.title_fn)()
    }

    pub fn subtitle(&self) -> &'static str {
        (self.subtitle_fn)()
    }

    pub fn category(&self) -> &'static str {
        (self.category_fn)()
    }
}

/// Built-in registry of declarative Canvas Tool IDs usable in `.workflow.json` (`canvas_tools`)
/// and via the Canvas toolbar `+ Add Tool Card` menu.
pub const BUILTIN_CANVAS_TOOLS: &[CanvasToolSpec] = &[
    CanvasToolSpec {
        id: "color_scopes",
        title_fn: || t("harness.tools.color_scopes.title") /* Tool · 4-Panel Video Scopes */,
        subtitle_fn: || {
            t("harness.tools.color_scopes.subtitle") /* Luma Waveform / RGB Parade / Vectorscope + Skin I-Line / Histogram */
        },
        category_fn: || t("harness.tools.cat.color_grading") /* Color Grading */,
    },
    CanvasToolSpec {
        id: "cube_lut_io",
        title_fn: || t("harness.tools.cube_lut_io.title") /* Tool · .cube 3D LUT Deck */,
        subtitle_fn: || {
            t("harness.tools.cube_lut_io.subtitle") /* Import .cube directly into GPU 32^3 LUT / Export 33^3 .cube */
        },
        category_fn: || t("harness.tools.cat.color_grading") /* Color Grading */,
    },
    CanvasToolSpec {
        id: "grading_baseline",
        title_fn: || t("harness.tools.grading_baseline.title") /* Tool · DI Pipeline Baseline */,
        subtitle_fn: || {
            t("harness.tools.grading_baseline.subtitle") /* Lock ACEScg + Manual EV100 + Capture Ungraded Before & Scopes */
        },
        category_fn: || t("harness.tools.cat.color_grading") /* Color Grading */,
    },
    CanvasToolSpec {
        id: "grading_qc",
        title_fn: || t("harness.tools.grading_qc.title") /* Tool · DI Grading QC Audit */,
        subtitle_fn: || {
            t("harness.tools.grading_qc.subtitle") /* Zero NaN, single-channel gamut clipping, dynamic range & Ref drift */
        },
        category_fn: || t("harness.tools.cat.color_grading") /* Color Grading */,
    },
    CanvasToolSpec {
        id: "show_look_preset",
        title_fn: || t("harness.tools.show_look_preset.title") /* Tool · Show Look Presets */,
        subtitle_fn: || {
            t("harness.tools.show_look_preset.subtitle") /* Save / apply cross-shot Show Look (.look.json) presets */
        },
        category_fn: || t("harness.tools.cat.presets") /* Presets */,
    },
    CanvasToolSpec {
        id: "lighting_baseline",
        title_fn: || t("harness.tools.lighting_baseline.title") /* Tool · Lighting Baseline */,
        subtitle_fn: || {
            t("harness.tools.lighting_baseline.subtitle") /* Lock Manual EV100 / ACES + Capture Before Baseline */
        },
        category_fn: || t("harness.tools.cat.lighting") /* Lighting */,
    },
    CanvasToolSpec {
        id: "lookdev_balls",
        title_fn: || t("harness.tools.lookdev_balls.title") /* Tool · Lookdev 18% Grey & Chrome */,
        subtitle_fn: || {
            t("harness.tools.lookdev_balls.subtitle") /* Spawn / remove calibrated 18% Matte Grey & Mirror Chrome spheres */
        },
        category_fn: || t("harness.tools.cat.lighting") /* Lighting */,
    },
    CanvasToolSpec {
        id: "clay_pass",
        title_fn: || t("harness.tools.clay_pass.title") /* Tool · Clay (LightingOnly) Pass */,
        subtitle_fn: || {
            t("harness.tools.clay_pass.subtitle") /* Capture diffuse white-clay lighting-only form study */
        },
        category_fn: || t("harness.tools.cat.lighting") /* Lighting */,
    },
    CanvasToolSpec {
        id: "lighting_aov",
        title_fn: || t("harness.tools.lighting_aov.title") /* Tool · 3x3 Lighting AOV Sheet */,
        subtitle_fn: || {
            t("harness.tools.lighting_aov.subtitle") /* Capture 3x3 Lighting / GI / Material AOV contact sheet */
        },
        category_fn: || t("harness.tools.cat.lighting") /* Lighting */,
    },
    CanvasToolSpec {
        id: "lighting_qc",
        title_fn: || t("harness.tools.lighting_qc.title") /* Tool · Lighting QC Audit */,
        subtitle_fn: || {
            t("harness.tools.lighting_qc.subtitle") /* Style-agnostic Grey Ball / Hero readability / light budget audit */
        },
        category_fn: || t("harness.tools.cat.lighting") /* Lighting */,
    },
    CanvasToolSpec {
        id: "light_rig_preset",
        title_fn: || t("harness.tools.light_rig_preset.title") /* Tool · Master Light Rig Presets */,
        subtitle_fn: || {
            t("harness.tools.light_rig_preset.subtitle") /* Save / apply portable Master Light Rig (.lightrig.json) presets */
        },
        category_fn: || t("harness.tools.cat.presets") /* Presets */,
    },
];

/// Active sub-module selected inside the standalone `Harness Tools` top-level tab.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolModuleTab {
    #[default]
    ScopesAndLut,
    LookdevAndLighting,
    LooksAndRigs,
}

/// Persistent UI state shared across all modular Harness Tools.
pub struct HarnessToolsState {
    pub active_module: ToolModuleTab,
    // Scopes & .cube LUT state
    pub last_scopes_png: Option<PathBuf>,
    pub last_scopes_telemetry: Option<serde_json::Value>,
    pub last_grading_qc: Option<serde_json::Value>,
    pub lut_path_input: String,
    pub lut_intensity: f32,
    pub lut_domain: String,
    pub lut_export_title: String,
    // Lookdev & Lighting state
    pub last_lighting_qc: Option<serde_json::Value>,
    pub last_aov_png: Option<PathBuf>,
    pub aov_preset: String,
    // Looks & Light Rigs state
    pub look_save_id: String,
    pub look_save_name: String,
    pub look_include_optical: bool,
    pub rig_save_id: String,
    pub rig_save_name: String,
}

impl Default for HarnessToolsState {
    fn default() -> Self {
        Self {
            active_module: ToolModuleTab::ScopesAndLut,
            last_scopes_png: None,
            last_scopes_telemetry: None,
            last_grading_qc: None,
            lut_path_input: String::new(),
            lut_intensity: 1.0,
            lut_domain: "srgb_display".to_string(),
            lut_export_title: "ShowMasterGrade".to_string(),
            last_lighting_qc: None,
            last_aov_png: None,
            aov_preset: "lighting".to_string(),
            look_save_id: "show_master_look".to_string(),
            look_save_name: "Show Master Look".to_string(),
            look_include_optical: true,
            rig_save_id: "master_light_rig".to_string(),
            rig_save_name: "Master Light Rig".to_string(),
        }
    }
}

/// Unified side-effect actions emitted by any Harness Tool (from Canvas Cards, Inspector, or Tools Tab).
#[derive(Clone, Debug)]
pub enum HarnessToolAction {
    InitGradingBaseline {
        node_id: String,
    },
    CaptureColorScopes {
        attach_to_node: Option<String>,
    },
    RunGradingAudit,
    ImportCubeLut {
        path: String,
        intensity: f32,
        domain: String,
    },
    ClearCubeLut,
    ExportCubeLut {
        path: String,
        title: String,
    },
    SaveColorLook {
        id: String,
        name: String,
        include_optical: bool,
    },
    ApplyColorLook {
        id: String,
    },
    LockLightingBaseline {
        node_id: String,
    },
    LookdevRig {
        action: &'static str,
    },
    CapturePassArtifact {
        node_id: Option<String>,
        kind: &'static str,
        title: &'static str,
        pass: &'static str,
    },
    RunLightingAudit,
    SaveLightRig {
        id: String,
        name: String,
    },
    ApplyLightRig {
        id: String,
    },
    OpenLightbox {
        title: String,
        path: PathBuf,
    },
    RefreshPresets,
}

/// Render compact inline action controls directly on a 2D Canvas card (stage or `ToolCard`),
/// driven purely by `node_def.canvas_tools` (zero hardcoded node IDs!).
pub fn draw_inline_canvas_tools(
    ui: &mut egui::Ui,
    node_def: &WorkflowNodeDef,
    connected: bool,
    goal_hint: &str,
    state: &mut HarnessToolsState,
    out_actions: &mut Vec<HarnessToolAction>,
) {
    if node_def.canvas_tools.is_empty() {
        return;
    }
    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        for tool_id in &node_def.canvas_tools {
            match tool_id.as_str() {
                "grading_baseline" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.lock_acescg_before") /* Lock ACEScg + Before */)
                                .small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::InitGradingBaseline {
                            node_id: node_def.id.clone(),
                        });
                    }
                }
                "color_scopes" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.n_4_panel_scopes") /* 4-Panel Scopes */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::CaptureColorScopes {
                            attach_to_node: Some(node_def.id.clone()),
                        });
                    }
                }
                "cube_lut_io" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.import_cube") /* Import .cube... */).small(),
                        )
                        .clicked()
                    {
                        if let Some(p) = rfd::FileDialog::new()
                            .set_title(t("harness.tools.import_iridas_davinci_cube_3d") /* Import Iridas / DaVinci .cube 3D LUT */)
                            .add_filter(t("harness.tools.n_3d_lut_cube") /* 3D LUT (.cube) */, &["cube"])
                            .pick_file()
                        {
                            let s = p.display().to_string();
                            state.lut_path_input = s.clone();
                            out_actions.push(HarnessToolAction::ImportCubeLut {
                                path: s,
                                intensity: state.lut_intensity,
                                domain: state.lut_domain.clone(),
                            });
                        }
                    }
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.export_33_cube") /* Export 33³ .cube */).small(),
                        )
                        .clicked()
                    {
                        if let Some(p) = rfd::FileDialog::new()
                            .set_title(t("harness.tools.export_33_3_cube_3d") /* Export 33^3 .cube 3D LUT */)
                            .set_file_name("show_grade_33.cube")
                            .add_filter(t("harness.tools.n_3d_lut_cube") /* 3D LUT (.cube) */, &["cube"])
                            .save_file()
                        {
                            out_actions.push(HarnessToolAction::ExportCubeLut {
                                path: p.display().to_string(),
                                title: state.lut_export_title.clone(),
                            });
                        }
                    }
                }
                "grading_qc" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.grading_audit") /* Grading Audit */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::RunGradingAudit);
                    }
                }
                "show_look_preset" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.save_show_look") /* Save Show Look */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::SaveColorLook {
                            id: state.look_save_id.clone(),
                            name: if state.look_save_name.trim().is_empty() {
                                goal_hint.to_string()
                            } else {
                                state.look_save_name.clone()
                            },
                            include_optical: state.look_include_optical,
                        });
                    }
                }
                "lighting_baseline" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.lock_ev100_aces_before") /* Lock EV100/ACES + Before */)
                            .small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::LockLightingBaseline {
                            node_id: node_def.id.clone(),
                        });
                    }
                }
                "lookdev_balls" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.lookdev_balls") /* + Lookdev Balls */).small(),
                        )
                        .on_hover_text(t("harness.tools.spawn_calibrated_18_matte_grey") /* Spawn calibrated 18% Matte Grey & Mirror Chrome spheres */)
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::LookdevRig { action: "spawn" });
                    }
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.remove_balls") /* - Remove Balls */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::LookdevRig { action: "remove" });
                    }
                }
                "clay_pass" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.capture_clay") /* Capture Clay */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::CapturePassArtifact {
                            node_id: Some(node_def.id.clone()),
                            kind: "clay_pass",
                            title: t("harness.tools.clay_lightingonly") /* Clay (LightingOnly) */,
                            pass: "lighting_only",
                        });
                    }
                }
                "lighting_aov" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("common.n_3x3_lighting_aov") /* 3x3 Lighting AOV */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::CapturePassArtifact {
                            node_id: Some(node_def.id.clone()),
                            kind: "lighting_aov_sheet",
                            title: t("common.n_3x3_lighting_aov") /* 3x3 Lighting AOV */,
                            pass: "lighting_aov_sheet",
                        });
                    }
                }
                "lighting_qc" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.lighting_audit") /* Lighting Audit */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::RunLightingAudit);
                    }
                }
                "light_rig_preset" => {
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.tools.save_master_rig") /* Save Master Rig */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::SaveLightRig {
                            id: state.rig_save_id.clone(),
                            name: goal_hint.to_string(),
                        });
                    }
                }
                _ => {}
            }
        }
    });
}

/// Render contextual modular tool controls & telemetry inside the Canvas Right Inspector Drawer,
/// driven purely by `node_def.canvas_tools` and `node_def.exit_gate`.
#[allow(clippy::too_many_arguments)]
pub fn draw_inspector_canvas_tools(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    node_def: &WorkflowNodeDef,
    connected: bool,
    goal_hint: &str,
    color_looks: &[ShowLookPreset],
    light_rigs: &[MasterLightRigPreset],
    textures: &mut ImageTextureCache,
    state: &mut HarnessToolsState,
    out_actions: &mut Vec<HarnessToolAction>,
) {
    let has = |id: &str| node_def.canvas_tools.iter().any(|t| t == id);

    if has("color_scopes") || has("grading_qc") || node_def.exit_gate.require_grading_qc {
        scopes_tool::draw_scopes_inspector_section(
            ctx,
            ui,
            Some(&node_def.id),
            connected,
            textures,
            state,
            out_actions,
        );
        ui.separator();
    }
    if has("cube_lut_io") {
        scopes_tool::draw_cube_lut_controls(ui, connected, state, out_actions);
        ui.separator();
    }
    if has("show_look_preset") {
        looks_tool::draw_color_looks_compact(
            ui,
            connected,
            goal_hint,
            color_looks,
            state,
            out_actions,
        );
        ui.separator();
    }
    if has("lighting_qc")
        || has("lookdev_balls")
        || has("lighting_aov")
        || node_def.exit_gate.require_lighting_qc
    {
        lookdev_tool::draw_lighting_qc_telemetry(ui, state);
        ui.separator();
    }
    if has("light_rig_preset") {
        looks_tool::draw_light_rigs_compact(
            ui,
            connected,
            goal_hint,
            light_rigs,
            state,
            out_actions,
        );
        ui.separator();
    }
}

/// Render the standalone top-level `Harness Tools` workspace tab (usable with or without an active Workflow).
#[allow(clippy::too_many_arguments)]
pub fn draw_tools_workspace(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    workspace_root: &Path,
    connected: bool,
    color_looks: &[ShowLookPreset],
    light_rigs: &[MasterLightRigPreset],
    textures: &mut ImageTextureCache,
    state: &mut HarnessToolsState,
) -> Vec<HarnessToolAction> {
    let mut actions = Vec::new();

    ui.horizontal(|ui| {
        ui.heading(t("harness.tools.modular_harness_tools") /* Modular Harness Tools */);
        ui.separator();
        ui.selectable_value(
            &mut state.active_module,
            ToolModuleTab::ScopesAndLut,
            t("harness.tools.video_scopes_cube_lut") /* Video Scopes & .cube LUT */,
        );
        ui.selectable_value(
            &mut state.active_module,
            ToolModuleTab::LookdevAndLighting,
            t("harness.tools.lookdev_lighting_qc") /* Lookdev & Lighting QC */,
        );
        ui.selectable_value(
            &mut state.active_module,
            ToolModuleTab::LooksAndRigs,
            t("harness.tools.show_looks_light_rigs") /* Show Looks & Light Rigs */,
        );
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt("harness_tools_workspace_scroll")
        .show(ui, |ui| match state.active_module {
            ToolModuleTab::ScopesAndLut => {
                scopes_tool::draw_scopes_and_lut_panel(
                    ctx,
                    ui,
                    connected,
                    textures,
                    state,
                    &mut actions,
                );
            }
            ToolModuleTab::LookdevAndLighting => {
                lookdev_tool::draw_lookdev_and_lighting_panel(
                    ctx,
                    ui,
                    connected,
                    textures,
                    state,
                    &mut actions,
                );
            }
            ToolModuleTab::LooksAndRigs => {
                looks_tool::draw_looks_and_rigs_panel(
                    ui,
                    workspace_root,
                    connected,
                    color_looks,
                    light_rigs,
                    state,
                    &mut actions,
                );
            }
        });

    actions
}
