//! Unreal-Canvas-Inspired Infinite 2D Workflow Workspace for `splax-harness`.
//!
//! Features:
//! - Infinite dot-grid 2D canvas with pan (middle/right drag) & zoom (scroll wheel) + Fit All
//! - Draggable Tool / Action / Gate / Utility cards with persistent `[x, y]` coordinates
//! - Typed Cubic Bezier edges: `Sequence` (slate/blue), `OnPass` (emerald), `OnFailRework`
//!   (looping crimson/amber feedback wire underneath cards), `ArtifactFlow` (dashed cyan)
//! - Real decoded PNG/JPG/WebP thumbnail cache (`egui::TextureHandle`) for Reference Images,
//!   Studio Viewport Captures, and 2x2 Entity Sheets directly on the Canvas cards + Lightbox
//! - Strict Gate controls: Approve Reference, Run Deterministic Verify (with auto-rework),
//!   Manual Rework back to Reference/Design, and Audited Admin Override with required reason!

use crate::tools::{
    BUILTIN_CANVAS_TOOLS, HarnessToolAction, HarnessToolsState, draw_inline_canvas_tools,
    draw_inspector_canvas_tools,
};
use crate::{
    artifact_kind_label, audit_kind_label, node_kind_label, node_status_label, scope_label,
};
use engine_command::CapabilityScope;
use engine_core::i18n::{t, tf};
use engine_pipeline::{
    HarnessProvidersFile, HarnessSession, MasterLightRigPreset, NodeGateRule, NodeStatus,
    ShowLookPreset, WorkflowEdgeKind, WorkflowNodeDef, WorkflowNodeKind,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub struct CachedTexture {
    pub handle: egui::TextureHandle,
    pub size: [usize; 2],
    pub mtime: Option<SystemTime>,
}

#[derive(Default)]
pub struct ImageTextureCache {
    textures: HashMap<PathBuf, CachedTexture>,
}

impl ImageTextureCache {
    pub fn get_or_load(&mut self, ctx: &egui::Context, path: &Path) -> Option<&CachedTexture> {
        let mtime = std::fs::metadata(path).ok().and_then(|m| m.modified().ok());
        let needs_load = match self.textures.get(path) {
            Some(existing) => existing.mtime != mtime,
            None => true,
        };
        if needs_load {
            let img = image::open(path).ok()?.to_rgba8();
            let (w, h) = img.dimensions();
            // Downscale very large images cleanly for crisp thumbnail memory footprint
            let (cw, ch, pixels) = if w > 1024 || h > 1024 {
                let resized = image::imageops::resize(
                    &img,
                    w.min(1024),
                    ((h as f32) * (w.min(1024) as f32 / w.max(1) as f32)).max(1.0) as u32,
                    image::imageops::FilterType::Triangle,
                );
                let (rw, rh) = resized.dimensions();
                (rw as usize, rh as usize, resized.into_raw())
            } else {
                (w as usize, h as usize, img.into_raw())
            };
            let color_img = egui::ColorImage::from_rgba_unmultiplied([cw, ch], &pixels);
            let handle = ctx.load_texture(
                format!("harness_img_{}", path.display()),
                color_img,
                egui::TextureOptions::LINEAR,
            );
            self.textures.insert(
                path.to_path_buf(),
                CachedTexture {
                    handle,
                    size: [cw, ch],
                    mtime,
                },
            );
        }
        self.textures.get(path)
    }
}

pub struct CanvasViewState {
    pub pan: egui::Vec2,
    pub zoom: f32,
    pub selected_node_id: Option<String>,
    pub dragging_node_id: Option<String>,
    pub drag_moved: bool,
    pub new_req_input: String,
    pub ref_gen_prompt: String,
    pub selected_provider_idx: usize,
    pub lightbox_image: Option<(String, PathBuf)>,
    // Modal states for Manual Rework & Audited Admin Override
    pub show_rework_modal: bool,
    pub rework_target_node: String,
    pub rework_reason: String,
    pub show_override_modal: bool,
    pub override_target_node: String,
    pub override_reason: String,
    pub textures: ImageTextureCache,
}

impl Default for CanvasViewState {
    fn default() -> Self {
        Self {
            pan: egui::vec2(24.0, 40.0),
            zoom: 0.92,
            selected_node_id: None,
            dragging_node_id: None,
            drag_moved: false,
            new_req_input: String::new(),
            ref_gen_prompt: String::new(),
            selected_provider_idx: 0,
            lightbox_image: None,
            show_rework_modal: false,
            rework_target_node: "reference".to_string(),
            rework_reason: String::new(),
            show_override_modal: false,
            override_target_node: "modeling".to_string(),
            override_reason: String::new(),
            textures: ImageTextureCache::default(),
        }
    }
}

#[derive(Default)]
pub struct CanvasActions {
    pub open_new_workflow_modal: bool,
    pub add_requirement: Option<String>,
    pub import_reference_image: Option<String>,
    pub capture_studio_viewport: Option<String>,
    pub generate_reference_via_provider: Option<(String, usize, String)>,
    pub approve_node: Option<(String, bool)>,
    pub advance_current_node: bool,
    pub skip_optional_current_node: bool,
    pub add_tool_card: Option<(&'static str, &'static str, &'static str, [f32; 2])>,
    pub remove_tool_card: Option<String>,
    pub save_checkpoint: Option<String>,
    pub manual_rework: Option<(String, String)>,
    pub admin_override: Option<(String, String)>,
    pub move_card: Option<(String, [f32; 2])>,
    pub focus_entity_in_studio: Option<u64>,
    pub copy_prompt_feedback: Option<String>,
    pub tool_actions: Vec<HarnessToolAction>,
}

fn node_status_color(st: NodeStatus) -> egui::Color32 {
    match st {
        NodeStatus::Locked => egui::Color32::from_rgb(105, 112, 125),
        NodeStatus::Active => egui::Color32::from_rgb(80, 165, 250),
        NodeStatus::AwaitingApproval => egui::Color32::from_rgb(245, 195, 75),
        NodeStatus::Passed => egui::Color32::from_rgb(85, 215, 130),
        NodeStatus::Skipped => egui::Color32::from_rgb(140, 160, 195),
        NodeStatus::Failed => egui::Color32::from_rgb(245, 95, 95),
        NodeStatus::Reworking => egui::Color32::from_rgb(250, 145, 70),
        NodeStatus::EscalatedToHuman => egui::Color32::from_rgb(255, 65, 115),
    }
}

fn node_kind_accent(kind: WorkflowNodeKind) -> egui::Color32 {
    match kind {
        WorkflowNodeKind::DesignBrief => egui::Color32::from_rgb(95, 165, 245),
        WorkflowNodeKind::ReferenceBoard => egui::Color32::from_rgb(185, 135, 250),
        WorkflowNodeKind::ExecutionStage => egui::Color32::from_rgb(245, 180, 75),
        WorkflowNodeKind::VerificationGate => egui::Color32::from_rgb(85, 215, 160),
        WorkflowNodeKind::FinalizeCurate => egui::Color32::from_rgb(125, 220, 120),
        WorkflowNodeKind::ToolCard => egui::Color32::from_rgb(225, 120, 215),
    }
}

fn scope_badge_color(scope: CapabilityScope) -> egui::Color32 {
    match scope {
        CapabilityScope::ReadOnly => egui::Color32::from_rgb(240, 105, 100),
        CapabilityScope::GradingAuthor => egui::Color32::from_rgb(235, 130, 220),
        CapabilityScope::LightingAuthor => egui::Color32::from_rgb(95, 205, 240),
        CapabilityScope::SceneAuthor => egui::Color32::from_rgb(245, 190, 85),
        CapabilityScope::ScriptAuthor => egui::Color32::from_rgb(185, 145, 250),
        CapabilityScope::FullControl => egui::Color32::from_rgb(90, 215, 135),
    }
}

fn resolve_artifact_path(workspace_root: &Path, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p
    } else {
        workspace_root.join(p)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_canvas_view(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    workspace_root: &Path,
    session: Option<&mut HarnessSession>,
    providers: &HarnessProvidersFile,
    color_looks: &[ShowLookPreset],
    light_rigs: &[MasterLightRigPreset],
    connected: bool,
    state: &mut CanvasViewState,
    tools_state: &mut HarnessToolsState,
) -> CanvasActions {
    let mut actions = CanvasActions::default();

    let Some(sess) = session else {
        ui.vertical_centered(|ui| {
            ui.add_space(90.0);
            ui.heading(t("harness.canvas.splax_agent_harness_unreal_canvas") /* SplaX Agent Harness — Unreal Canvas 2D Workflow */);
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(t("harness.canvas.no_active_workflow_run_this") /* No active Workflow Run in this workspace. Create a new strict Modeling Workflow (Design → Reference → Modeling → Verify/Rework) or select any custom `.splax/workflows/ *.workflow.json` template. */)
                .weak(),
            );
            ui.add_space(16.0);
            if ui
                .button(
                    egui::RichText::new(t("harness.canvas.start_new_workflow_run") /* + Start New Workflow Run */)
                        .strong()
                        .size(15.0),
                )
                .clicked()
            {
                actions.open_new_workflow_modal = true;
            }
        });
        return actions;
    };

    if sess.workflow.is_none() {
        ui.vertical_centered(|ui| {
            ui.add_space(80.0);
            ui.heading(tf("harness.canvas.legacy_session_run_id_no", &[("run_id", &sess.spec.run_id)]) /* Legacy Session '{run_id}' (No Workflow Graph) */);
            ui.label(t("harness.canvas.start_new_workflow_run_enable") /* Start a new Workflow Run to enable the 2D Canvas, Reference Board, and strict Verify/Rework loop. */);
            ui.add_space(12.0);
            if ui
                .button(t("harness.canvas.start_modeling_custom_workflow_run") /* + Start Modeling / Custom Workflow Run */)
                .clicked()
            {
                actions.open_new_workflow_modal = true;
            }
        });
        return actions;
    }

    let wf = sess.workflow.as_mut().unwrap();
    if state.selected_node_id.is_none() {
        state.selected_node_id = Some(wf.current_node_id.clone());
    }

    // ── Canvas Toolbar ──
    ui.horizontal_wrapped(|ui| {
        ui.strong(&wf.template.name);
        ui.label(
            egui::RichText::new(tf("harness.canvas.run_run_id", &[("run_id", &sess.spec.run_id)]) /* Run: {run_id} */)
            .monospace()
            .small()
            .weak(),
        );
        ui.separator();
        let eff = wf.effective_scope();
        let eff_lbl = scope_label(eff);
        let cur_nid = &wf.current_node_id;
        ui.label(
            egui::RichText::new(tf("harness.canvas.stage_cur_nid_scope_eff", &[("cur_nid", &cur_nid), ("eff_lbl", &eff_lbl)]) /* Stage: {cur_nid} · Scope: {eff_lbl} */)
            .small()
            .strong()
            .color(scope_badge_color(eff)),
        );
        if wf.completed {
            ui.label(
                egui::RichText::new(t("harness.canvas.completed") /* COMPLETED */)
                    .small()
                    .strong()
                    .color(egui::Color32::from_rgb(90, 225, 135)),
            );
        }

        let open_tickets = wf.active_rework_tickets().len();
        if open_tickets > 0 {
            ui.label(
                egui::RichText::new(tf("harness.canvas.rework_tickets_open_tickets", &[("open_tickets", &open_tickets)]) /* REWORK TICKETS: {open_tickets} */)
                .small()
                .strong()
                .color(egui::Color32::from_rgb(255, 145, 75)),
            );
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button(t("harness.canvas.reset_100") /* Reset 100% */).clicked() {
                state.zoom = 1.0;
                state.pan = egui::vec2(24.0, 40.0);
            }
            if ui.small_button(t("harness.canvas.fit_canvas") /* Fit Canvas */).clicked() {
                fit_canvas_to_nodes(state, &wf.template.nodes, ui.available_size());
            }
            ui.label(
                egui::RichText::new(format!("{:.0}%", state.zoom * 100.0))
                    .monospace()
                    .small()
                    .weak(),
            );
            ui.separator();
            if ui
                .small_button(t("harness.canvas.admin_override") /* Admin Override... */)
                .on_hover_text(t("harness.canvas.force_advance_another_stage_mandatory") /* Force-advance to another stage with a mandatory audited reason */)
                .clicked()
            {
                state.show_override_modal = true;
                state.override_target_node = wf
                    .template
                    .next_on_pass(&wf.current_node_id)
                    .unwrap_or(&wf.current_node_id)
                    .to_string();
            }
            if ui
                .small_button(t("harness.canvas.manual_rework") /* Manual Rework... */)
                .on_hover_text(t("harness.canvas.explicitly_send_workflow_back_reference") /* Explicitly send workflow back to Reference / Design with feedback */)
                .clicked()
            {
                state.show_rework_modal = true;
                if wf.template.node("reference").is_some() {
                    state.rework_target_node = "reference".to_string();
                } else {
                    state.rework_target_node = wf.template.entry_node.clone();
                }
            }
            ui.menu_button(t("harness.canvas.tool_card") /* + Tool Card */, |ui| {
                for spec in BUILTIN_CANVAS_TOOLS {
                    if ui
                        .button(format!("[{}] {}", spec.category(), spec.title()))
                        .on_hover_text(spec.subtitle())
                        .clicked()
                    {
                        let count = wf
                            .template
                            .nodes
                            .iter()
                            .filter(|n| n.kind == WorkflowNodeKind::ToolCard)
                            .count() as f32;
                        let pos = [120.0 + count * 320.0, 445.0];
                        actions.add_tool_card =
                            Some((spec.id, spec.title(), spec.subtitle(), pos));
                        ui.close_menu();
                    }
                }
            });
        });
    });

    ui.separator();

    // ── Main Split: Left 2D Infinite Canvas + Right Contextual Card Inspector ──
    let total_rect = ui.available_rect_before_wrap();
    let inspector_w = (total_rect.width() * 0.27).clamp(290.0, 410.0);
    let canvas_rect = egui::Rect::from_min_max(
        total_rect.min,
        egui::pos2((total_rect.max.x - inspector_w - 8.0).max(total_rect.min.x + 320.0), total_rect.max.y),
    );
    let inspector_rect = egui::Rect::from_min_max(
        egui::pos2(canvas_rect.max.x + 8.0, total_rect.min.y),
        total_rect.max,
    );

    // Reserve full area
    let _ = ui.allocate_rect(total_rect, egui::Sense::hover());

    // 1. Background Canvas Pan/Zoom Interaction
    let canvas_resp = ui.interact(
        canvas_rect,
        ui.id().with("unreal_canvas_bg"),
        egui::Sense::click_and_drag(),
    );
    if canvas_resp.dragged_by(egui::PointerButton::Middle)
        || canvas_resp.dragged_by(egui::PointerButton::Secondary)
        || (canvas_resp.dragged_by(egui::PointerButton::Primary) && state.dragging_node_id.is_none())
    {
        state.pan += canvas_resp.drag_delta();
    }
    if canvas_resp.hovered() {
        let scroll = ctx.input(|i| i.raw_scroll_delta.y);
        if scroll.abs() > 0.1 {
            let old_zoom = state.zoom;
            let factor = if scroll > 0.0 { 1.09 } else { 1.0 / 1.09 };
            state.zoom = (state.zoom * factor).clamp(0.45, 1.85);
            if let Some(pointer) = ctx.input(|i| i.pointer.hover_pos()) {
                let rel = pointer - canvas_rect.min;
                let world_before = (rel - state.pan) / old_zoom;
                state.pan = rel - world_before * state.zoom;
            }
        }
    }

    // 2. Paint Canvas Background + Dot Grid + Edges
    let painter = ui.painter().with_clip_rect(canvas_rect);
    painter.rect_filled(canvas_rect, 6.0, egui::Color32::from_rgb(16, 18, 23));
    draw_dot_grid(&painter, canvas_rect, state.pan, state.zoom);

    let to_screen = |world: [f32; 2]| -> egui::Pos2 {
        canvas_rect.min + state.pan + egui::vec2(world[0], world[1]) * state.zoom
    };

    // Draw directed edges first (behind cards)
    for edge in &wf.template.edges {
        let (Some(from_n), Some(to_n)) = (wf.template.node(&edge.from), wf.template.node(&edge.to)) else {
            continue;
        };
        let from_rect = egui::Rect::from_min_size(
            to_screen(from_n.canvas_pos),
            egui::vec2(from_n.card_size[0], from_n.card_size[1]) * state.zoom,
        );
        let to_rect = egui::Rect::from_min_size(
            to_screen(to_n.canvas_pos),
            egui::vec2(to_n.card_size[0], to_n.card_size[1]) * state.zoom,
        );
        let rework_active = edge.kind == WorkflowEdgeKind::OnFailRework
            && wf.rework_tickets.iter().any(|t| t.from_node == edge.from && t.to_node == edge.to && !t.resolved);
        draw_workflow_edge(&painter, from_rect, to_rect, edge.kind, &edge.label, state.zoom, rework_active);
    }

    // 3. Draw Interactive Node Cards on the 2D Canvas
    let node_ids: Vec<String> = wf.template.nodes.iter().map(|n| n.id.clone()).collect();
    let current_node_id = wf.current_node_id.clone();
    let active_tickets_all = wf.rework_tickets.clone();

    for nid in &node_ids {
        let Some(node_def) = wf.template.node(nid).cloned() else {
            continue;
        };
        let node_st = wf.node_states.get(nid).cloned().unwrap_or_default();
        let is_current = *nid == current_node_id;
        let is_selected = state.selected_node_id.as_deref() == Some(nid.as_str());

        let screen_min = to_screen(node_def.canvas_pos);
        let screen_size = egui::vec2(node_def.card_size[0], node_def.card_size[1]) * state.zoom;
        let card_rect = egui::Rect::from_min_size(screen_min, screen_size);
        if !card_rect.intersects(canvas_rect) {
            continue;
        }

        // Card header drag handle (top 34px scaled)
        let header_h = (34.0 * state.zoom).max(24.0);
        let header_rect = egui::Rect::from_min_size(card_rect.min, egui::vec2(card_rect.width(), header_h));
        let header_resp = ui.interact(
            header_rect,
            ui.id().with("wf_card_hdr").with(nid),
            egui::Sense::click_and_drag(),
        );
        if header_resp.clicked() {
            state.selected_node_id = Some(nid.clone());
        }
        if header_resp.drag_started() {
            state.dragging_node_id = Some(nid.clone());
            state.selected_node_id = Some(nid.clone());
            state.drag_moved = false;
        }
        if header_resp.dragged() && state.dragging_node_id.as_deref() == Some(nid.as_str()) {
            let delta_world = header_resp.drag_delta() / state.zoom.max(0.1);
            if delta_world.length_sq() > 0.01 {
                if let Some(n_mut) = wf.template.node_mut(nid) {
                    n_mut.canvas_pos[0] += delta_world.x;
                    n_mut.canvas_pos[1] += delta_world.y;
                    state.drag_moved = true;
                }
            }
        }
        if header_resp.drag_stopped() && state.dragging_node_id.as_deref() == Some(nid.as_str()) {
            if state.drag_moved {
                if let Some(n_cur) = wf.template.node(nid) {
                    actions.move_card = Some((nid.clone(), n_cur.canvas_pos));
                }
            }
            state.dragging_node_id = None;
            state.drag_moved = false;
        }

        // Card frame visuals
        let border_col = if is_current {
            node_status_color(node_st.status)
        } else if is_selected {
            egui::Color32::from_rgb(130, 180, 250)
        } else {
            egui::Color32::from_rgb(52, 58, 72)
        };
        let border_w = if is_current { 2.4 } else if is_selected { 1.8 } else { 1.1 };

        // Subtle shadow
        painter.rect_filled(
            card_rect.translate(egui::vec2(3.0, 4.0)),
            8.0 * state.zoom,
            egui::Color32::from_black_alpha(95),
        );
        painter.rect_filled(
            card_rect,
            8.0 * state.zoom,
            egui::Color32::from_rgb(26, 29, 37),
        );
        // Header tint bar
        painter.rect_filled(
            header_rect,
            egui::CornerRadius {
                nw: (8.0 * state.zoom) as u8,
                ne: (8.0 * state.zoom) as u8,
                sw: 0,
                se: 0,
            },
            node_kind_accent(node_def.kind).linear_multiply(0.24),
        );
        painter.rect_stroke(
            card_rect,
            8.0 * state.zoom,
            egui::Stroke::new(border_w, border_col),
            egui::StrokeKind::Inside,
        );

        // Input / output port circles
        let port_r = (4.5 * state.zoom).clamp(3.0, 6.0);
        painter.circle_filled(
            egui::pos2(card_rect.min.x, card_rect.center().y),
            port_r,
            node_kind_accent(node_def.kind),
        );
        painter.circle_filled(
            egui::pos2(card_rect.max.x, card_rect.center().y),
            port_r,
            border_col,
        );

        // Card UI content clipped to card_rect (and canvas_rect)
        let inner_rect = card_rect.shrink(8.0 * state.zoom.clamp(0.7, 1.2));
        let mut child_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(inner_rect)
                .layout(egui::Layout::top_down(egui::Align::LEFT)),
        );
        child_ui.set_clip_rect(card_rect.intersect(canvas_rect));

        // Header line inside card
        child_ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(&node_def.title)
                    .strong()
                    .size((13.0 * state.zoom).clamp(9.5, 16.0))
                    .color(egui::Color32::WHITE),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if node_def.kind == WorkflowNodeKind::ToolCard {
                    if ui
                        .small_button("×")
                        .on_hover_text(t("harness.canvas.remove_tool_card_from_canvas") /* Remove Tool Card from Canvas */)
                        .clicked()
                    {
                        actions.remove_tool_card = Some(nid.clone());
                    }
                } else {
                    ui.label(
                        egui::RichText::new(node_status_label(node_st.status))
                            .size((9.5 * state.zoom).clamp(7.5, 12.0))
                            .strong()
                            .color(node_status_color(node_st.status)),
                    );
                }
            });
        });

        child_ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(node_kind_label(node_def.kind))
                    .size((9.5 * state.zoom).clamp(7.5, 11.5))
                    .color(node_kind_accent(node_def.kind)),
            );
            ui.label(
                egui::RichText::new(format!("· {}", scope_label(node_def.allowed_scope)))
                    .size((9.5 * state.zoom).clamp(7.5, 11.5))
                    .color(scope_badge_color(node_def.allowed_scope)),
            );
        });
        child_ui.separator();

        // Card-kind specific rich body
        match node_def.kind {
            WorkflowNodeKind::DesignBrief => {
                child_ui.label(
                    egui::RichText::new(&sess.spec.goal)
                        .size((11.5 * state.zoom).clamp(8.5, 14.0)),
                );
                let style = &sess.spec.style_preset;
                let req_len = sess.spec.requirements.len();
                let min_req = node_def.exit_gate.min_requirements;
                child_ui.label(
                    egui::RichText::new(tf("harness.canvas.style_style_reqs_req_len", &[("style", &style), ("req_len", &req_len), ("min_req", &min_req)]) /* Style: {style} · Reqs: {req_len}/{min_req} */)
                    .small()
                    .weak(),
                );
                if is_current {
                    child_ui.add_space(4.0);
                    if child_ui
                        .small_button(t("harness.canvas.advance_next_stage") /* Advance → Next Stage */)
                        .clicked()
                    {
                        actions.advance_current_node = true;
                    }
                }
            }
            WorkflowNodeKind::ReferenceBoard => {
                let imgs: Vec<_> = node_st
                    .artifacts
                    .iter()
                    .filter(|a| a.kind.is_image() && a.path.is_some())
                    .collect();
                if imgs.is_empty() {
                    child_ui.label(
                        egui::RichText::new(t("harness.canvas.drop_png_jpg_here_import") /* Drop PNG/JPG here, Import, or Capture Studio Viewport */)
                        .small()
                        .weak(),
                    );
                } else {
                    child_ui.horizontal_wrapped(|ui| {
                        let thumb_sz = (64.0 * state.zoom).clamp(38.0, 96.0);
                        for art in imgs.iter().take(3) {
                            let full_p = resolve_artifact_path(workspace_root, art.path.as_deref().unwrap_or(""));
                            if let Some(tex) = state.textures.get_or_load(ctx, &full_p) {
                                let img_resp = ui
                                    .add(
                                        egui::Image::new((tex.handle.id(), egui::vec2(thumb_sz, thumb_sz * 0.72)))
                                            .corner_radius(4.0)
                                            .sense(egui::Sense::click()),
                                    )
                                    .on_hover_text(tf("harness.canvas.title_click_to_enlarge", &[("title", &art.title)]) /* {title} (click to enlarge) */);
                                if img_resp.clicked() {
                                    state.lightbox_image = Some((art.title.clone(), full_p));
                                }
                            } else {
                                ui.label(egui::RichText::new(format!("[{}]", art.title)).small());
                            }
                        }
                        if imgs.len() > 3 {
                            ui.label(egui::RichText::new(format!("+{}", imgs.len() - 3)).small().weak());
                        }
                    });
                }
                child_ui.add_space(4.0);
                child_ui.horizontal_wrapped(|ui| {
                    if ui.small_button(t("harness.canvas.import_png") /* + Import PNG */).clicked() {
                        actions.import_reference_image = Some(nid.clone());
                    }
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.canvas.viewport_shot") /* Viewport Shot */).small(),
                        )
                        .clicked()
                    {
                        actions.capture_studio_viewport = Some(nid.clone());
                    }
                });
                child_ui.horizontal_wrapped(|ui| {
                    let approve_lbl = if node_st.approved_by_human {
                        t("harness.canvas.approved") /* Approved ✓ */
                    } else if nid == "color_script" {
                        t("harness.canvas.approve_colorscript") /* Approve ColorScript */
                    } else {
                        t("harness.canvas.approve_refs") /* Approve Refs */
                    };
                    if ui.small_button(approve_lbl).clicked() {
                        actions.approve_node = Some((nid.clone(), !node_st.approved_by_human));
                    }
                    let next_lbl = if nid == "color_script" {
                        t("harness.canvas.unlock_lookdev") /* Unlock Lookdev → */
                    } else {
                        t("harness.canvas.unlock_modeling") /* Unlock Modeling → */
                    };
                    if is_current && ui.small_button(next_lbl).clicked() {
                        actions.advance_current_node = true;
                    }
                });
            }
            WorkflowNodeKind::ExecutionStage => {
                let open_here: Vec<_> = active_tickets_all
                    .iter()
                    .filter(|t| !t.resolved && t.to_node == *nid)
                    .collect();
                if let Some(ticket) = open_here.last() {
                    egui::Frame::new()
                        .fill(egui::Color32::from_rgb(65, 32, 24))
                        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(245, 130, 65)))
                        .corner_radius(4.0)
                        .inner_margin(egui::Margin::same(5))
                        .show(&mut child_ui, |ui| {
                            ui.label(
                                egui::RichText::new(tf("harness.canvas.rework_id_cycle_cycle", &[("id", &ticket.id), ("cycle", &ticket.cycle)]) /* REWORK #{id} (cycle {cycle}) */)
                                .small()
                                .strong()
                                .color(egui::Color32::from_rgb(255, 160, 85)),
                            );
                            if let Some(first_issue) = ticket.issues.first() {
                                ui.label(egui::RichText::new(first_issue).small());
                            }
                        });
                } else {
                    child_ui.label(egui::RichText::new(&node_def.subtitle).small().weak());
                }
                // Declarative modular Harness Canvas tools (zero node-ID hardcoding!)
                draw_inline_canvas_tools(
                    &mut child_ui,
                    &node_def,
                    connected,
                    &sess.spec.goal,
                    tools_state,
                    &mut actions.tool_actions,
                );
                if let Some(ref ckpt) = node_st.last_checkpoint {
                    child_ui.label(
                        egui::RichText::new(tf("harness.canvas.last_ckpt_ckpt", &[("ckpt", &ckpt)]) /* Last ckpt: {ckpt} */)
                        .monospace()
                        .small()
                        .weak(),
                    );
                }
                if is_current {
                    child_ui.add_space(4.0);
                    child_ui.horizontal_wrapped(|ui| {
                        let next_title = wf
                            .template
                            .next_on_pass(nid)
                            .and_then(|next_id| wf.template.node(next_id))
                            .map(|n| n.title.as_str())
                            .unwrap_or_else(|| t("harness.canvas.next_stage") /* Next Stage */);
                        let submit_lbl = if wf
                            .template
                            .next_on_pass(nid)
                            .and_then(|next_id| wf.template.node(next_id))
                            .map(|n| n.kind == WorkflowNodeKind::VerificationGate)
                            .unwrap_or(false)
                        {
                            t("harness.canvas.submit_verify") /* Submit → Verify */.to_string()
                        } else {
                            let short = next_title.split('(').next().unwrap_or(next_title).trim();
                            tf("harness.canvas.next_short", &[("short", &short)]) /* Next → {short} */
                        };
                        if ui.small_button(submit_lbl).clicked() {
                            actions.advance_current_node = true;
                        }
                        if node_def.optional {
                            if ui
                                .small_button(
                                    egui::RichText::new(t("harness.canvas.skip_optional") /* Skip Optional → */)
                                        .color(egui::Color32::from_rgb(160, 195, 245)),
                                )
                                .on_hover_text(t("harness.canvas.skip_this_optional_stage_advance") /* Skip this optional stage and advance directly to the next stage */)
                                .clicked()
                            {
                                actions.skip_optional_current_node = true;
                            }
                        }
                        if ui
                            .add_enabled(
                                connected,
                                egui::Button::new(t("harness.canvas.save_ckpt") /* Save Ckpt */).small(),
                            )
                            .clicked()
                        {
                            actions.save_checkpoint =
                                Some(format!("wf_{}_manual", nid));
                        }
                    });
                }
            }
            WorkflowNodeKind::VerificationGate => {
                if node_def.exit_gate.require_grading_qc {
                    if let Some(ref gqc) = tools_state.last_grading_qc {
                        let passed = gqc.get("passed").and_then(|v| v.as_bool()).unwrap_or(false);
                        let score = gqc.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let col = if passed {
                            egui::Color32::from_rgb(90, 220, 135)
                        } else {
                            egui::Color32::from_rgb(245, 100, 95)
                        };
                        let pass_lbl = if passed {
                            t("harness.canvas.pass") /* PASS */
                        } else {
                            t("harness.canvas.fail") /* FAIL */
                        };
                        child_ui.label(
                            egui::RichText::new(tf("harness.canvas.grading_qc_pass_lbl_score", &[("pass_lbl", &pass_lbl), ("score", &format!("{:.0}", score))]) /* Grading QC: {pass_lbl} ({score}/100) */)
                            .strong()
                            .color(col),
                        );
                    } else {
                        child_ui.label(
                            egui::RichText::new(t("harness.canvas.run_scopes_qc_screening_pack") /* Run Scopes QC & Screening Pack */)
                            .small()
                            .weak(),
                        );
                    }
                    let imgs: Vec<_> = node_st
                        .artifacts
                        .iter()
                        .filter(|a| a.kind.is_image() && a.path.is_some())
                        .collect();
                    if !imgs.is_empty() {
                        child_ui.horizontal_wrapped(|ui| {
                            let thumb_sz = (60.0 * state.zoom).clamp(36.0, 90.0);
                            for art in imgs.iter().rev().take(3) {
                                let full_p = resolve_artifact_path(
                                    workspace_root,
                                    art.path.as_deref().unwrap_or(""),
                                );
                                if let Some(tex) = state.textures.get_or_load(ctx, &full_p) {
                                    let r = ui
                                        .add(
                                            egui::Image::new((
                                                tex.handle.id(),
                                                egui::vec2(thumb_sz, thumb_sz * 0.65),
                                            ))
                                            .corner_radius(3.0)
                                            .sense(egui::Sense::click()),
                                        )
                                        .on_hover_text(tf("harness.canvas.title_click_to_inspect", &[("title", &art.title)]) /* {title} (click to inspect) */);
                                    if r.clicked() {
                                        state.lightbox_image = Some((art.title.clone(), full_p));
                                    }
                                }
                            }
                        });
                    }
                } else if node_def.exit_gate.require_lighting_qc {
                    if let Some(ref lqc) = tools_state.last_lighting_qc {
                        let passed = lqc.get("passed").and_then(|v| v.as_bool()).unwrap_or(false);
                        let score = lqc.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let col = if passed {
                            egui::Color32::from_rgb(90, 220, 135)
                        } else {
                            egui::Color32::from_rgb(245, 100, 95)
                        };
                        let pass_lbl = if passed {
                            t("harness.canvas.pass") /* PASS */
                        } else {
                            t("harness.canvas.fail") /* FAIL */
                        };
                        child_ui.label(
                            egui::RichText::new(tf("harness.canvas.lighting_qc_pass_lbl_score", &[("pass_lbl", &pass_lbl), ("score", &format!("{:.0}", score))]) /* Lighting QC: {pass_lbl} ({score}/100) */)
                            .strong()
                            .color(col),
                        );
                    } else {
                        child_ui.label(
                            egui::RichText::new(t("harness.canvas.run_lighting_qc_dailies_pack") /* Run Lighting QC & Dailies Pack */)
                            .small()
                            .weak(),
                        );
                    }
                    // Render Dailies thumbnails directly on the Verify card!
                    let imgs: Vec<_> = node_st
                        .artifacts
                        .iter()
                        .filter(|a| a.kind.is_image() && a.path.is_some())
                        .collect();
                    if !imgs.is_empty() {
                        child_ui.horizontal_wrapped(|ui| {
                            let thumb_sz = (60.0 * state.zoom).clamp(36.0, 90.0);
                            for art in imgs.iter().rev().take(3) {
                                let full_p = resolve_artifact_path(
                                    workspace_root,
                                    art.path.as_deref().unwrap_or(""),
                                );
                                if let Some(tex) = state.textures.get_or_load(ctx, &full_p) {
                                    let r = ui
                                        .add(
                                            egui::Image::new((
                                                tex.handle.id(),
                                                egui::vec2(thumb_sz, thumb_sz * 0.65),
                                            ))
                                            .corner_radius(3.0)
                                            .sense(egui::Sense::click()),
                                        )
                                        .on_hover_text(tf("harness.canvas.title_click_to_inspect", &[("title", &art.title)]) /* {title} (click to inspect) */);
                                    if r.clicked() {
                                        state.lightbox_image = Some((art.title.clone(), full_p));
                                    }
                                }
                            }
                        });
                    }
                } else if let Some(ref rep) = sess.last_report {
                    let sc_col = if rep.passed {
                        egui::Color32::from_rgb(90, 220, 135)
                    } else {
                        egui::Color32::from_rgb(245, 100, 95)
                    };
                    child_ui.label(
                        egui::RichText::new(tf("harness.canvas.score_score_100_error_count", &[("score", &format!("{:.1}", rep.score)), ("error_count", &rep.error_count), ("warning_count", &rep.warning_count)]) /* Score: {score}/100 · {error_count} err / {warning_count} warn */)
                        .strong()
                        .color(sc_col),
                    );
                } else {
                    child_ui.label(
                        egui::RichText::new(t("harness.canvas.no_verification_run_yet") /* No verification run yet */)
                            .small()
                            .weak(),
                    );
                }
                child_ui.label(
                    egui::RichText::new(tf("harness.canvas.rework_cycles_rework_count_max", &[("rework_count", &node_st.rework_count), ("max_rework_cycles", &node_def.max_rework_cycles)]) /* Rework cycles: {rework_count}/{max_rework_cycles} */)
                    .small()
                    .weak(),
                );
                if is_current {
                    child_ui.add_space(4.0);
                    child_ui.horizontal_wrapped(|ui| {
                        let run_lbl = if node_def.exit_gate.require_grading_qc {
                            t("harness.canvas.run_scopes_qc_screening") /* Run Scopes QC & Screening */
                        } else if node_def.exit_gate.require_lighting_qc {
                            t("harness.canvas.run_qc_dailies") /* Run QC & Dailies */
                        } else {
                            t("harness.canvas.run_verify_gate") /* Run Verify Gate */
                        };
                        if ui.button(egui::RichText::new(run_lbl).strong()).clicked() {
                            actions.advance_current_node = true;
                        }
                        if node_def.exit_gate.require_human_approval {
                            let app_lbl = if node_st.approved_by_human {
                                t("harness.canvas.approved") /* Approved ✓ */
                            } else if node_def.exit_gate.require_grading_qc {
                                t("harness.canvas.approve_screening") /* Approve Screening */
                            } else {
                                t("harness.canvas.approve_dailies") /* Approve Dailies */
                            };
                            if ui.small_button(app_lbl).clicked() {
                                actions.approve_node =
                                    Some((nid.clone(), !node_st.approved_by_human));
                            }
                        }
                    });
                }
            }
            WorkflowNodeKind::FinalizeCurate => {
                child_ui.label(egui::RichText::new(&node_def.subtitle).small().weak());
                draw_inline_canvas_tools(
                    &mut child_ui,
                    &node_def,
                    connected,
                    &sess.spec.goal,
                    tools_state,
                    &mut actions.tool_actions,
                );
                if node_def.canvas_tools.is_empty() {
                    if let Some(ref best) = sess.best_verified_checkpoint {
                        child_ui.label(
                            egui::RichText::new(tf("harness.canvas.best_ckpt_best_best_verified", &[("best", &best), ("best_verified_score", &format!("{:.1}", sess.best_verified_score))]) /* Best Ckpt: {best} ({best_verified_score}) */)
                            .small()
                            .color(egui::Color32::from_rgb(100, 220, 145)),
                        );
                    }
                }
                if is_current && !wf.completed {
                    child_ui.add_space(4.0);
                    if child_ui
                        .small_button(t("harness.canvas.complete_workflow") /* Complete Workflow ✓ */)
                        .clicked()
                    {
                        actions.advance_current_node = true;
                    }
                }
            }
            WorkflowNodeKind::ToolCard => {
                child_ui.label(egui::RichText::new(&node_def.subtitle).small().weak());
                draw_inline_canvas_tools(
                    &mut child_ui,
                    &node_def,
                    connected,
                    &sess.spec.goal,
                    tools_state,
                    &mut actions.tool_actions,
                );
                // Show latest Scopes thumbnail directly on a Video Scopes ToolCard!
                if node_def.canvas_tools.iter().any(|t| t == "color_scopes") {
                    if let Some(ref png) = tools_state.last_scopes_png {
                        if let Some(tex) = state.textures.get_or_load(ctx, png) {
                            let w = child_ui.available_width().clamp(80.0, 240.0);
                            let aspect = (tex.size[1] as f32) / (tex.size[0].max(1) as f32);
                            let r = child_ui
                                .add(
                                    egui::Image::new((tex.handle.id(), egui::vec2(w, (w * aspect).min(95.0))))
                                        .corner_radius(3.0)
                                        .sense(egui::Sense::click()),
                                )
                                .on_hover_text(t("harness.canvas.click_inspect_4_panel_video") /* Click to inspect 4-Panel Video Scopes */);
                            if r.clicked() {
                                state.lightbox_image = Some((
                                    t("common.n_4_panel_video_scopes") /* 4-Panel Video Scopes */.to_string(),
                                    png.clone(),
                                ));
                            }
                        }
                    }
                }
            }
        }

        // Click anywhere on card body selects it
        if child_ui.rect_contains_pointer(card_rect) && ctx.input(|i| i.pointer.primary_clicked()) {
            state.selected_node_id = Some(nid.clone());
        }
    }

    // 4. Right Contextual Card Inspector Drawer
    let mut insp_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inspector_rect)
            .layout(egui::Layout::top_down(egui::Align::LEFT)),
    );
    egui::Frame::new()
        .fill(egui::Color32::from_rgb(22, 25, 31))
        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(46, 51, 64)))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::same(10))
        .show(&mut insp_ui, |ui| {
            ui.set_min_height(inspector_rect.height() - 22.0);
            egui::ScrollArea::vertical()
                .id_salt("canvas_right_inspector")
                .show(ui, |ui| {
                    let sel_id = state
                        .selected_node_id
                        .clone()
                        .unwrap_or_else(|| wf.current_node_id.clone());
                    let Some(sel_node) = wf.template.node(&sel_id).cloned() else {
                        ui.label(t("harness.canvas.select_card_2d_canvas") /* Select a card on the 2D Canvas. */);
                        return;
                    };
                    let sel_st = wf.node_states.get(&sel_id).cloned().unwrap_or_default();

                    ui.heading(&sel_node.title);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new(node_status_label(sel_st.status))
                                .strong()
                                .color(node_status_color(sel_st.status)),
                        );
                        ui.label(
                            egui::RichText::new(format!("· {}", scope_label(sel_node.allowed_scope)))
                                .color(scope_badge_color(sel_node.allowed_scope)),
                        );
                    });
                    if !sel_node.subtitle.is_empty() {
                        ui.label(egui::RichText::new(&sel_node.subtitle).small().weak());
                    }
                    if let Some(ref gate_msg) = sel_st.last_gate_message {
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(gate_msg)
                                .small()
                                .color(egui::Color32::from_rgb(245, 205, 110)),
                        );
                    }
                    draw_exit_gate_rules(ui, &sel_node.exit_gate);
                    ui.separator();

                    // Design Requirements section on DesignBrief
                    if sel_node.kind == WorkflowNodeKind::DesignBrief {
                        ui.strong(tf("harness.canvas.design_requirements_requirements_count", &[("requirements_count", &sess.spec.requirements.len())]) /* Design Requirements ({requirements_count}) */);
                        for req in &sess.spec.requirements {
                            ui.label(format!("• [{}] {}", req.id, req.description));
                        }
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut state.new_req_input)
                                    .desired_width(180.0)
                                    .hint_text(t("harness.canvas.add_modeling_requirement") /* Add modeling requirement... */),
                            );
                            if ui.small_button(t("common.add") /* + Add */).clicked()
                                && !state.new_req_input.trim().is_empty()
                            {
                                actions.add_requirement = Some(state.new_req_input.trim().to_string());
                                state.new_req_input.clear();
                            }
                        });
                        ui.separator();
                    }

                    // Reference Image Generator Provider section on ReferenceBoard
                    if sel_node.kind == WorkflowNodeKind::ReferenceBoard {
                        ui.strong(t("harness.canvas.reference_image_acquisition") /* Reference Image Acquisition */);
                        ui.horizontal_wrapped(|ui| {
                            if ui.button(t("harness.canvas.import_image") /* Import Image... */).clicked() {
                                actions.import_reference_image = Some(sel_id.clone());
                            }
                            if ui
                                .add_enabled(
                                    connected,
                                    egui::Button::new(t("harness.canvas.capture_studio_viewport") /* Capture Studio Viewport */),
                                )
                                .clicked()
                            {
                                actions.capture_studio_viewport = Some(sel_id.clone());
                            }
                        });
                        if !providers.image_providers.is_empty() {
                            ui.add_space(4.0);
                            if state.selected_provider_idx >= providers.image_providers.len() {
                                state.selected_provider_idx = 0;
                            }
                            let cur_lbl = providers.image_providers[state.selected_provider_idx]
                                .label
                                .clone();
                            egui::ComboBox::from_id_salt("ref_provider_combo")
                                .selected_text(cur_lbl)
                                .show_ui(ui, |ui| {
                                    for (idx, p) in providers.image_providers.iter().enumerate() {
                                        ui.selectable_value(
                                            &mut state.selected_provider_idx,
                                            idx,
                                            &p.label,
                                        );
                                    }
                                });
                            if state.ref_gen_prompt.is_empty() {
                                state.ref_gen_prompt = sess.spec.goal.clone();
                            }
                            ui.add(
                                egui::TextEdit::multiline(&mut state.ref_gen_prompt)
                                    .desired_rows(2)
                                    .desired_width(f32::INFINITY)
                                    .hint_text(t("harness.canvas.reference_image_prompt") /* Reference image prompt... */),
                            );
                            if ui
                                .button(t("harness.canvas.generate_via_provider") /* Generate via Provider */)
                                .clicked()
                            {
                                actions.generate_reference_via_provider = Some((
                                    sel_id.clone(),
                                    state.selected_provider_idx,
                                    state.ref_gen_prompt.clone(),
                                ));
                            }
                        } else {
                            ui.label(
                                egui::RichText::new(t("harness.canvas.tip_drop_png_jpg_onto") /* Tip: Drop PNG/JPG onto this window, let an MCP Agent call `splax_workflow_attach_artifact`, or configure a local provider in Templates & Providers. */)
                                .small()
                                .weak(),
                            );
                        }
                        ui.separator();
                    }

                    // Declarative Modular Tool Controls & Telemetry in Right Inspector
                    draw_inspector_canvas_tools(
                        ctx,
                        ui,
                        &sel_node,
                        connected,
                        &sess.spec.goal,
                        color_looks,
                        light_rigs,
                        &mut state.textures,
                        tools_state,
                        &mut actions.tool_actions,
                    );

                    // Artifacts List + Image Previews
                    ui.strong(tf("harness.canvas.attached_artifacts_artifacts_count", &[("artifacts_count", &sel_st.artifacts.len())]) /* Attached Artifacts ({artifacts_count}) */);
                    if sel_st.artifacts.is_empty() {
                        ui.label(
                            egui::RichText::new(t("harness.canvas.no_artifacts_attached_this_card") /* No artifacts attached to this card yet. */)
                            .small()
                            .weak(),
                        );
                    } else {
                        for art in &sel_st.artifacts {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    egui::RichText::new(format!("[{}]", artifact_kind_label(art.kind)))
                                        .small()
                                        .color(egui::Color32::from_rgb(155, 195, 250)),
                                );
                                ui.label(egui::RichText::new(&art.title).strong());
                            });
                            if let Some(ref raw_p) = art.path {
                                let full_p = resolve_artifact_path(workspace_root, raw_p);
                                if art.kind.is_image() {
                                    if let Some(tex) = state.textures.get_or_load(ctx, &full_p) {
                                        let w = ui.available_width().min(260.0);
                                        let aspect =
                                            (tex.size[1] as f32 / tex.size[0].max(1) as f32).clamp(0.4, 1.5);
                                        let r = ui.add(
                                            egui::Image::new((tex.handle.id(), egui::vec2(w, w * aspect)))
                                                .corner_radius(4.0)
                                                .sense(egui::Sense::click()),
                                        );
                                        if r.clicked() {
                                            state.lightbox_image = Some((art.title.clone(), full_p.clone()));
                                        }
                                    }
                                }
                                ui.label(egui::RichText::new(raw_p).monospace().small().weak());
                            }
                            if let Some(ref txt) = art.inline_text {
                                ui.label(egui::RichText::new(txt).small());
                            }
                            ui.add_space(4.0);
                        }
                    }

                    // Rework Tickets section
                    let related_tickets: Vec<_> = wf
                        .rework_tickets
                        .iter()
                        .filter(|t| t.to_node == sel_id || t.from_node == sel_id)
                        .collect();
                    if !related_tickets.is_empty() {
                        ui.separator();
                        ui.strong(tf("harness.canvas.rework_tickets_related_tickets_count", &[("related_tickets_count", &related_tickets.len())]) /* Rework Tickets ({related_tickets_count}) */);
                        for ticket in related_tickets.iter().rev().take(6) {
                            let badge = if ticket.resolved {
                                t("harness.canvas.resolved") /* RESOLVED */
                            } else {
                                t("harness.canvas.open") /* OPEN */
                            };
                            let col = if ticket.resolved {
                                egui::Color32::from_rgb(95, 210, 135)
                            } else {
                                egui::Color32::from_rgb(250, 130, 75)
                            };
                            ui.label(
                                egui::RichText::new(format!("#{} [{}] {}", ticket.id, badge, ticket.summary))
                                    .small()
                                    .color(col),
                            );
                            for iss in &ticket.issues {
                                ui.label(egui::RichText::new(format!("  - {iss}")).small().weak());
                            }
                            if !ticket.affected_entities.is_empty() {
                                ui.horizontal_wrapped(|ui| {
                                    for &eid in &ticket.affected_entities {
                                        if ui
                                            .add_enabled(
                                                connected,
                                                egui::Button::new(tf("harness.canvas.focus_eid", &[("eid", &eid)]) /* Focus #{eid} */)
                                                .small(),
                                            )
                                            .clicked()
                                        {
                                            actions.focus_entity_in_studio = Some(eid);
                                        }
                                    }
                                });
                            }
                        }
                        if ui
                            .small_button(t("harness.canvas.copy_rework_prompt_for_agent") /* Copy Rework Prompt for Agent */)
                            .clicked()
                        {
                            if let Some(latest) = related_tickets.last() {
                                let issues_joined = latest.issues.join("\n- ");
                                let prompt = tf("harness.canvas.splax_workflow_rework_ticket_id", &[("id", &latest.id), ("from_node", &latest.from_node), ("to_node", &latest.to_node), ("summary", &latest.summary), ("issues_joined", &issues_joined)]) /* SplaX Workflow Rework Ticket #{id} ({from_node} -> {to_node}):\n{summary}\nIssues:\n- {issues_joined}\nFix these issues and call `splax_workflow_advance` to re-verify. */;
                                ctx.copy_text(prompt);
                                actions.copy_prompt_feedback = Some(tf("harness.canvas.copied_rework_ticket_id_prompt", &[("id", &latest.id)]) /* Copied Rework Ticket #{id} prompt to clipboard */);
                            }
                        }
                    }

                    // Suggested Tools & Audit Trail
                    if !sel_node.suggested_tools.is_empty() {
                        ui.separator();
                        ui.strong(t("harness.canvas.suggested_mcp_tools") /* Suggested MCP Tools */);
                        ui.label(
                            egui::RichText::new(sel_node.suggested_tools.join(" · "))
                                .monospace()
                                .small()
                                .weak(),
                        );
                    }
                    if !wf.audit_log.is_empty() {
                        ui.separator();
                        ui.strong(tf("harness.canvas.governance_audit_log_audit_log", &[("audit_log_count", &wf.audit_log.len())]) /* Governance Audit Log ({audit_log_count}) */);
                        for entry in wf.audit_log.iter().rev().take(8) {
                            ui.label(
                                egui::RichText::new(format!(
                                    "#{} [{}] {} ({}) -> {}",
                                    entry.seq,
                                    audit_kind_label(entry.kind),
                                    entry.from_node,
                                    entry.actor,
                                    entry.reason
                                ))
                                .small()
                                .weak(),
                            );
                        }
                    }
                });
        });

    // ── Manual Rework Modal ──
    if state.show_rework_modal {
        let mut open = true;
        let selected_rework_label = wf
            .template
            .node(&state.rework_target_node)
            .map(|n| n.title.clone())
            .unwrap_or_else(|| state.rework_target_node.clone());
        egui::Window::new(t("harness.canvas.manual_rework_send_back_stage") /* Manual Rework — Send Back to Stage */)
        .id(egui::Id::new("harness_manual_rework_modal"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .show(ctx, |ui| {
            ui.label(t("harness.canvas.select_target_node_return_downstream") /* Select target node to return to (downstream stages will lock until re-verified): */);
            egui::ComboBox::from_id_salt("manual_rework_target")
                .selected_text(selected_rework_label)
                .show_ui(ui, |ui| {
                    for n in &wf.template.nodes {
                        if n.kind == WorkflowNodeKind::ToolCard {
                            continue;
                        }
                        ui.selectable_value(&mut state.rework_target_node, n.id.clone(), &n.title);
                    }
                });
            ui.add_space(6.0);
            ui.label(t("harness.canvas.rework_feedback_reason_required") /* Rework feedback reason (required): */);
            ui.add(
                egui::TextEdit::multiline(&mut state.rework_reason)
                    .desired_rows(3)
                    .desired_width(360.0)
                    .hint_text(t("harness.canvas.e_g_silhouette_needs_steeper") /* e.g., Silhouette needs steeper Gothic arch curve; attach new front reference. */),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let can_ok = !state.rework_reason.trim().is_empty();
                if ui
                    .add_enabled(can_ok, egui::Button::new(t("harness.canvas.confirm_rework") /* Confirm Rework */))
                    .clicked()
                {
                    actions.manual_rework = Some((
                        state.rework_target_node.clone(),
                        state.rework_reason.trim().to_string(),
                    ));
                    state.rework_reason.clear();
                    state.show_rework_modal = false;
                }
                if ui.button(t("common.cancel") /* Cancel */).clicked() {
                    state.show_rework_modal = false;
                }
            });
        });
        if !open {
            state.show_rework_modal = false;
        }
    }

    // ── Audited Admin Override Modal ──
    if state.show_override_modal {
        let mut open = true;
        let selected_override_label = wf
            .template
            .node(&state.override_target_node)
            .map(|n| n.title.clone())
            .unwrap_or_else(|| state.override_target_node.clone());
        egui::Window::new(t("harness.canvas.audited_admin_override") /* Audited Admin Override */)
            .id(egui::Id::new("harness_admin_override_modal"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new(t("harness.canvas.strict_mode_override_this_jump") /* Strict Mode Override: this jump will be permanently recorded in the Workflow Audit Log & trajectory.jsonl. */)
                    .color(egui::Color32::from_rgb(250, 185, 85)),
                );
                egui::ComboBox::from_id_salt("admin_override_target")
                    .selected_text(selected_override_label)
                    .show_ui(ui, |ui| {
                        for n in &wf.template.nodes {
                            ui.selectable_value(&mut state.override_target_node, n.id.clone(), &n.title);
                        }
                    });
                ui.add_space(6.0);
                ui.label(t("harness.canvas.mandatory_audit_reason") /* Mandatory Audit Reason: */);
                ui.add(
                    egui::TextEdit::multiline(&mut state.override_reason)
                        .desired_rows(3)
                        .desired_width(360.0)
                        .hint_text(t("harness.canvas.explain_why_bypassing_strict_gate") /* Explain why bypassing the strict gate is authorized... */),
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let can_ok = !state.override_reason.trim().is_empty();
                    if ui
                        .add_enabled(
                            can_ok,
                            egui::Button::new(t("harness.canvas.execute_audited_override") /* Execute Audited Override */),
                        )
                        .clicked()
                    {
                        actions.admin_override = Some((
                            state.override_target_node.clone(),
                            state.override_reason.trim().to_string(),
                        ));
                        state.override_reason.clear();
                        state.show_override_modal = false;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        state.show_override_modal = false;
                    }
                });
            });
        if !open {
            state.show_override_modal = false;
        }
    }

    actions
}

fn draw_exit_gate_rules(ui: &mut egui::Ui, gate: &NodeGateRule) {
    let mut rules: Vec<String> = Vec::new();
    if gate.require_goal {
        rules.push(t("harness.canvas.non_empty_session_goal_required") /* Non-empty session goal required */.to_string());
    }
    if gate.min_requirements > 0 {
        let n = gate.min_requirements;
        rules.push(tf("harness.canvas.least_n_requirement_s_contract", &[("n", &n)]) /* At least {n} requirement(s) / contract(s) */);
    }
    for req in &gate.required_artifacts {
        let k = artifact_kind_label(req.kind);
        let c = req.min_count;
        rules.push(tf("harness.canvas.required_artifact_k_c", &[("k", &k), ("c", &c)]) /* Required artifact: {k} >= {c} */);
    }
    if gate.require_human_approval {
        rules.push(
            t("harness.canvas.explicit_human_director_approval_required") /* Explicit human director approval required */
            .to_string(),
        );
    }
    if let Some(min_sc) = gate.min_verify_score {
        rules.push(tf("harness.canvas.deterministic_verify_score_min_sc", &[("min_sc", &format!("{:.0}", min_sc))]) /* Deterministic verify score >= {min_sc}/100 */);
    }
    if gate.require_zero_errors {
        rules.push(t("harness.canvas.zero_verification_errors_required") /* Zero verification errors required */.to_string());
    }
    if gate.require_render_health {
        rules.push(
            t("harness.canvas.render_health_pass_0_nan") /* Render health pass (0 NaN/Inf, valid exposure) */
            .to_string(),
        );
    }
    if gate.require_script_check {
        rules.push(t("harness.canvas.luau_script_check_pass") /* Luau script check pass */.to_string());
    }
    if gate.require_playtest_pass {
        rules.push(t("harness.canvas.headless_playtest_zero_errors") /* Headless playtest zero errors */.to_string());
    }
    if gate.require_lighting_qc {
        rules.push(
            t("harness.canvas.style_agnostic_lighting_qc_pass") /* Style-agnostic Lighting QC pass */
            .to_string(),
        );
    }
    if gate.require_lookdev_removed {
        rules.push(
            t("harness.canvas.all_temporary_lookdev_probe_spheres") /* All temporary Lookdev probe spheres removed */
            .to_string(),
        );
    }
    if gate.require_grading_qc {
        rules.push(
            t("harness.canvas.style_agnostic_di_grading_qc") /* Style-agnostic DI Grading QC pass */
            .to_string(),
        );
    }

    if !rules.is_empty() {
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(t("harness.canvas.exit_gate_rules") /* Exit Gate Rules */)
                .small()
                .strong()
                .color(egui::Color32::from_rgb(165, 200, 245)),
        );
        for rule in rules {
            ui.label(egui::RichText::new(format!("• {rule}")).small().weak());
        }
    }
}

/// Global image lightbox modal shared across Canvas Workflow and Modular Harness Tools tabs.
pub fn draw_lightbox_modal(ctx: &egui::Context, state: &mut CanvasViewState) {
    if let Some((title, path)) = state.lightbox_image.clone() {
        let mut open = true;
        egui::Window::new(tf("harness.canvas.image_preview_title", &[("title", &title)]) /* Image Preview — {title} */)
        .id(egui::Id::new("harness_image_lightbox_modal"))
        .open(&mut open)
        .resizable(true)
        .default_size([840.0, 560.0])
        .show(ctx, |ui| {
            if let Some(tex) = state.textures.get_or_load(ctx, &path) {
                let avail = ui.available_size();
                let sx = avail.x / tex.size[0].max(1) as f32;
                let sy = (avail.y - 28.0).max(120.0) / tex.size[1].max(1) as f32;
                let scale = sx.min(sy).min(1.5);
                ui.image((
                    tex.handle.id(),
                    egui::vec2(tex.size[0] as f32 * scale, tex.size[1] as f32 * scale),
                ));
            }
            ui.label(
                egui::RichText::new(path.display().to_string())
                    .monospace()
                    .small()
                    .weak(),
            );
        });
        if !open {
            state.lightbox_image = None;
        }
    }
}

fn fit_canvas_to_nodes(
    state: &mut CanvasViewState,
    nodes: &[WorkflowNodeDef],
    viewport_size: egui::Vec2,
) {
    if nodes.is_empty() {
        return;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for n in nodes {
        min_x = min_x.min(n.canvas_pos[0]);
        min_y = min_y.min(n.canvas_pos[1]);
        max_x = max_x.max(n.canvas_pos[0] + n.card_size[0]);
        max_y = max_y.max(n.canvas_pos[1] + n.card_size[1]);
    }
    let content_w = (max_x - min_x).max(200.0) + 120.0;
    let content_h = (max_y - min_y).max(200.0) + 180.0;
    let avail_w = (viewport_size.x * 0.72).max(320.0);
    let avail_h = (viewport_size.y - 60.0).max(260.0);
    state.zoom = (avail_w / content_w).min(avail_h / content_h).clamp(0.45, 1.25);
    state.pan = egui::vec2(
        (avail_w - (max_x - min_x) * state.zoom) * 0.5 - min_x * state.zoom,
        (avail_h - (max_y - min_y) * state.zoom) * 0.44 - min_y * state.zoom,
    );
}

fn draw_dot_grid(painter: &egui::Painter, rect: egui::Rect, pan: egui::Vec2, zoom: f32) {
    let spacing = (28.0 * zoom).clamp(12.0, 56.0);
    let start_x = rect.min.x + pan.x.rem_euclid(spacing);
    let start_y = rect.min.y + pan.y.rem_euclid(spacing);
    let dot_col = egui::Color32::from_rgb(36, 40, 50);
    let mut y = start_y;
    while y < rect.max.y {
        let mut x = start_x;
        while x < rect.max.x {
            painter.circle_filled(egui::pos2(x, y), 1.2, dot_col);
            x += spacing;
        }
        y += spacing;
    }
}

fn draw_workflow_edge(
    painter: &egui::Painter,
    from: egui::Rect,
    to: egui::Rect,
    kind: WorkflowEdgeKind,
    label: &str,
    zoom: f32,
    rework_active: bool,
) {
    let (color, width) = match kind {
        WorkflowEdgeKind::Sequence => (egui::Color32::from_rgb(105, 155, 225), 2.2 * zoom),
        WorkflowEdgeKind::OnPass => (egui::Color32::from_rgb(80, 215, 130), 2.6 * zoom),
        WorkflowEdgeKind::OnFailRework => (
            if rework_active {
                egui::Color32::from_rgb(255, 115, 65)
            } else {
                egui::Color32::from_rgb(215, 110, 85)
            },
            if rework_active { 3.2 * zoom } else { 2.2 * zoom },
        ),
        WorkflowEdgeKind::ArtifactFlow => (egui::Color32::from_rgb(90, 165, 195), 1.4 * zoom),
    };

    let (p0, p1, p2, p3, mid) = if kind == WorkflowEdgeKind::OnFailRework {
        // Sweep cleanly underneath the cards so the rework loop is visually unmistakable
        let start = egui::pos2(from.center().x, from.max.y);
        let end = egui::pos2(to.center().x, to.max.y);
        let drop = 95.0 * zoom;
        let c1 = egui::pos2(start.x, start.y + drop);
        let c2 = egui::pos2(end.x, end.y + drop);
        let m = egui::pos2((start.x + end.x) * 0.5, start.y.max(end.y) + drop * 0.78);
        (start, c1, c2, end, m)
    } else if kind == WorkflowEdgeKind::ArtifactFlow {
        // Arc gently over the top
        let start = egui::pos2(from.center().x, from.min.y);
        let end = egui::pos2(to.center().x, to.min.y);
        let lift = 68.0 * zoom;
        let c1 = egui::pos2(start.x, start.y - lift);
        let c2 = egui::pos2(end.x, end.y - lift);
        let m = egui::pos2((start.x + end.x) * 0.5, start.y.min(end.y) - lift * 0.76);
        (start, c1, c2, end, m)
    } else {
        let start = egui::pos2(from.max.x, from.center().y);
        let end = egui::pos2(to.min.x, to.center().y);
        let dx = ((end.x - start.x).abs() * 0.45).max(38.0 * zoom);
        let c1 = egui::pos2(start.x + dx, start.y);
        let c2 = egui::pos2(end.x - dx, end.y);
        let m = egui::pos2((start.x + end.x) * 0.5, (start.y + end.y) * 0.5 - 12.0 * zoom);
        (start, c1, c2, end, m)
    };

    let steps = 28;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let u = 1.0 - t;
        let pos = p0.to_vec2() * (u * u * u)
            + p1.to_vec2() * (3.0 * u * u * t)
            + p2.to_vec2() * (3.0 * u * t * t)
            + p3.to_vec2() * (t * t * t);
        pts.push(pos.to_pos2());
    }

    if kind == WorkflowEdgeKind::ArtifactFlow {
        for seg in pts.chunks(2) {
            if seg.len() == 2 {
                painter.line_segment([seg[0], seg[1]], egui::Stroke::new(width, color));
            }
        }
    } else {
        painter.add(egui::Shape::line(pts.clone(), egui::Stroke::new(width, color)));
    }

    // Arrowhead at p3
    if pts.len() >= 2 {
        let prev = pts[pts.len() - 2];
        let tip = pts[pts.len() - 1];
        let dir = (tip - prev).normalized();
        let perp = egui::vec2(-dir.y, dir.x);
        let sz = (8.5 * zoom).clamp(5.0, 12.0);
        let left = tip - dir * sz + perp * (sz * 0.52);
        let right = tip - dir * sz - perp * (sz * 0.52);
        painter.add(egui::Shape::convex_polygon(
            vec![tip, left, right],
            color,
            egui::Stroke::NONE,
        ));
    }

    if !label.is_empty() && zoom >= 0.55 {
        painter.text(
            mid,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional((10.5 * zoom).clamp(8.5, 13.0)),
            color,
        );
    }
}
