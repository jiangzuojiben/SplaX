//! Floating top-right collapsible Level-Design Tool Rail, pop-out options drawer,
//! hotkey routing, and continuous `RayPlace` / `RayStamp` viewport interaction.

use crate::actor_catalog::actor_catalog;
use crate::gizmos::GizmoSystem;
use crate::i18n::{t, tf};
use crate::theme;
use crate::viewport_tools::icons_local::{RailIcon, paint_rail_icon};
use crate::viewport_tools::overlay::draw_ray_target_preview;
use crate::viewport_tools::placement::{
    LevelToolMode, LevelToolsState, clone_entity_to_hit, drop_entity_to_floor, entity_transforms,
    find_actor_template, level_entity_rotation, randomize_entity_variation, reset_entity_scale,
    rotate_entity_yaw, scale_entity_factor, screen_uv_ray_hit_surface, snap_entity_to_grid,
    snap_entity_to_hit, spawn_actor_template_at_hit,
};
use egui::{Color32, CornerRadius, Pos2, Rect, Sense, Stroke, Ui, Vec2, pos2, vec2};
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{EntityId, Transform};
use engine_render_config::render_settings::{DebugCompareMode, DebugView};
use engine_runtime::host::EngineHost;
use glam::{Mat4, Vec3};

/// Output returned by the level-design tool rail & raycast interaction each frame.
#[derive(Default)]
pub struct RailFrameOut {
    /// True if pointer hovered/interacted with the floating rail or pop-out drawer.
    pub consumed_pointer: bool,
    /// True if an LMB/RMB click was consumed by `RayPlace`, `RayStamp`, or rail controls.
    pub consumed_click: bool,
    /// True when entering `RayPlace`/`RayStamp` so `shell.rs` switches away from brush tabs.
    pub request_select_gizmo_tab: bool,
    /// True when `RayStamp` spawned a clone from a locked source entity so `shell.rs`
    /// keeps the original selection instead of chaining `_Copy_Copy` selections.
    pub suppress_spawn_auto_select: bool,
    /// Optional status bar feedback message.
    pub status_message: Option<String>,
}

fn pointer_to_uv_aspect(viewport_rect: Rect, pointer_pos: Pos2) -> (f32, f32, f32) {
    let w = viewport_rect.width().max(1.0);
    let h = viewport_rect.height().max(1.0);
    let rel = pointer_pos - viewport_rect.min;
    let u = (rel.x / w).clamp(0.0, 1.0);
    let v = (rel.y / h).clamp(0.0, 1.0);
    (u, v, w / h)
}

fn rail_icon_button(
    ui: &mut Ui,
    icon: RailIcon,
    active: bool,
    enabled: bool,
    accent: Color32,
    tooltip: &str,
) -> egui::Response {
    let size = Vec2::splat(26.0);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    if ui.is_rect_visible(rect) {
        let fill = if !enabled {
            Color32::from_rgba_unmultiplied(28, 32, 42, 120)
        } else if active {
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 62)
        } else if resp.hovered() {
            Color32::from_rgba_unmultiplied(54, 62, 80, 215)
        } else {
            Color32::from_rgba_unmultiplied(30, 35, 46, 175)
        };
        let stroke = if active && enabled {
            Stroke::new(1.2_f32, accent)
        } else if resp.hovered() && enabled {
            Stroke::new(1.0_f32, Color32::from_rgb(108, 122, 152))
        } else {
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(64, 72, 92, 130))
        };
        ui.painter().rect(
            rect,
            CornerRadius::same(4),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );

        let icon_col = if !enabled {
            Color32::from_rgb(95, 102, 118)
        } else if active {
            accent
        } else if resp.hovered() {
            Color32::WHITE
        } else {
            Color32::from_rgb(206, 214, 228)
        };
        paint_rail_icon(ui.painter(), rect.shrink(5.0), icon, icon_col);
    }
    resp.on_hover_text(tooltip)
}

fn draw_rail_divider(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(22.0, 5.0), Sense::hover());
    ui.painter().line_segment(
        [
            pos2(rect.left() + 2.0, rect.center().y),
            pos2(rect.right() - 2.0, rect.center().y),
        ],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(88, 98, 120, 140)),
    );
}

/// Render the streamlined top-right Viewport Level-Design Quick Tool Rail, its optional pop-out
/// settings drawer, and handle all level-design hotkeys (`Ctrl+W`, `Ctrl+Shift+W`, `End`,
/// `[` / `]`, `-` / `=`, `Esc`) plus continuous `RayPlace` / `RayStamp` overlays.
#[allow(clippy::too_many_arguments)]
pub fn draw_and_interact_level_rail(
    ui: &mut Ui,
    viewport_rect: Rect,
    viewport_resp: &egui::Response,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    host: &mut EngineHost,
    selected_entity: Option<EntityId>,
    gizmos: &mut GizmoSystem,
    state: &mut LevelToolsState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> RailFrameOut {
    let mut out = RailFrameOut::default();
    if host.mode.is_playing() || viewport_rect.width() < 160.0 || viewport_rect.height() < 160.0 {
        state.cancel_mode();
        return out;
    }

    // Clear stale stamp source reference if entity was deleted externally
    if let Some(src) = state.stamp_source_entity {
        if host.state.world.hecs_entity(src).is_none() {
            state.stamp_source_entity = None;
        }
    }

    let has_sel = selected_entity.is_some();
    let wants_kb = ui.ctx().wants_keyboard_input();

    // ── 1. Top-Right Rail Anchor (avoids overlapping Split/Quad debug pills) ──
    let cmp = host.state.settings.debug_config.compare_mode;
    let has_top_right_debug_pill = (cmp == DebugCompareMode::SplitScreen
        && host.state.settings.debug_view != DebugView::Final)
        || cmp == DebugCompareMode::QuadOverview;
    let top_inset = if has_top_right_debug_pill { 38.0 } else { 10.0 };
    let right_inset = 10.0;

    let rail_w = if state.collapsed { 26.0 } else { 36.0 };
    let rail_max_h = (viewport_rect.height() - top_inset - 12.0).max(64.0);
    let rail_rect = Rect::from_min_size(
        pos2(
            viewport_rect.right() - right_inset - rail_w,
            viewport_rect.top() + top_inset,
        ),
        vec2(rail_w, rail_max_h),
    );

    // ── 2. Floating Vertical Tool Rail (7 focused level-design tools) ──
    let mut actual_rail_rect = rail_rect;
    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(rail_rect), |ui| {
        let frame_resp = egui::Frame::new()
            .fill(Color32::from_rgba_unmultiplied(18, 22, 30, 224))
            .stroke(Stroke::new(
                1.0_f32,
                Color32::from_rgba_unmultiplied(74, 86, 112, 190),
            ))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(4, 5))
            .show(ui, |ui| {
                ui.set_max_width(rail_w - 8.0);
                ui.vertical_centered(|ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;

                    // Collapse / expand rail button
                    let collapse_tip = if state.collapsed {
                        t("level_tools.expand_rail") /* Expand Level-Design Tool Rail */
                    } else {
                        t("level_tools.collapse_rail") /* Collapse Level-Design Tool Rail */
                    };
                    let (cr, cresp) = ui.allocate_exact_size(vec2(18.0, 14.0), Sense::click());
                    if cresp.hovered() {
                        ui.painter()
                            .rect_filled(cr, CornerRadius::same(3), theme::BG_HOVER);
                    }
                    paint_rail_icon(
                        ui.painter(),
                        cr.shrink(1.5),
                        if state.collapsed {
                            RailIcon::ChevronLeft
                        } else {
                            RailIcon::ChevronRight
                        },
                        theme::TEXT_SECONDARY,
                    );
                    if cresp.on_hover_text(collapse_tip).clicked() {
                        state.collapsed = !state.collapsed;
                        if state.collapsed {
                            state.drawer_open = false;
                        }
                    }

                    if state.collapsed {
                        return;
                    }

                    draw_rail_divider(ui);

                    // ── Group 1: Raycast Placement & Stamp ──
                    let ray_place_on = state.active_mode == LevelToolMode::RayPlace;
                    if rail_icon_button(
                        ui,
                        RailIcon::RaySnap,
                        ray_place_on,
                        has_sel,
                        Color32::from_rgb(76, 196, 255),
                        t("level_tools.ray_place_tip") /* Raycast Snap Place (Ctrl+W: snap to cursor now; click to toggle continuous Ray-Place) */,
                    )
                    .clicked()
                    {
                        if ray_place_on {
                            state.cancel_mode();
                        } else {
                            state.enter_ray_place();
                            out.request_select_gizmo_tab = true;
                        }
                    }

                    let stamp_on = state.active_mode == LevelToolMode::RayStamp;
                    let stamp_enabled = has_sel || state.active_place_template_id.is_some();
                    if rail_icon_button(
                        ui,
                        RailIcon::Stamp,
                        stamp_on,
                        stamp_enabled,
                        Color32::from_rgb(82, 224, 152),
                        t("level_tools.ray_stamp_tip") /* Ray Stamp Brush — Left-click viewport to stamp clones of selected entity or chosen Actor template (Ctrl+Shift+W: instant ray-clone) */,
                    )
                    .clicked()
                    {
                        if stamp_on {
                            state.cancel_mode();
                        } else {
                            state.enter_ray_stamp(selected_entity);
                            out.request_select_gizmo_tab = true;
                        }
                    }

                    draw_rail_divider(ui);

                    // ── Group 2: Surface Snap & Alignment ──
                    if rail_icon_button(
                        ui,
                        RailIcon::SnapGround,
                        false,
                        has_sel,
                        theme::ACCENT_BLUE,
                        t("level_tools.snap_ground_tip") /* Drop to Surface (End) — snaps entity bottom flush onto surface underneath */,
                    )
                    .clicked()
                    {
                        if let Some(eid) = selected_entity {
                            out.status_message = drop_entity_to_floor(
                                &host.state.world,
                                &mut host.state.assets,
                                eid,
                                state,
                                commands_out,
                            );
                        }
                    }

                    if rail_icon_button(
                        ui,
                        RailIcon::NormalAlign,
                        state.align_normal,
                        true,
                        Color32::from_rgb(95, 210, 255),
                        t("level_tools.align_normal_tip") /* Align to Surface Normal — tilt entity +Y to match hit slope normal */,
                    )
                    .clicked()
                    {
                        state.align_normal = !state.align_normal;
                    }

                    let snap_tip = tf(
                        "level_tools.grid_snap_tip",
                        &[("step", &format!("{:.2}", gizmos.snap.grid_step))],
                    ) /* Toggle Grid Snap ({step}m) — Shift+Click to snap selected entity to grid now */;
                    if rail_icon_button(
                        ui,
                        RailIcon::Magnet,
                        gizmos.snap.enabled,
                        true,
                        theme::PAUSE_AMBER,
                        &snap_tip,
                    )
                    .clicked()
                    {
                        if ui.input(|i| i.modifiers.shift) {
                            if let Some(eid) = selected_entity {
                                out.status_message = snap_entity_to_grid(
                                    &host.state.world,
                                    eid,
                                    gizmos.snap.grid_step,
                                    commands_out,
                                );
                            }
                        } else {
                            gizmos.snap.enabled = !gizmos.snap.enabled;
                        }
                    }

                    draw_rail_divider(ui);

                    // ── Group 3: Upright & Natural Variation ──
                    if rail_icon_button(
                        ui,
                        RailIcon::LevelUpright,
                        false,
                        has_sel,
                        theme::ACCENT_BLUE,
                        t("level_tools.level_upright_tip") /* Level Upright (Pitch/Roll = 0°; Shift+Click resets full rotation) */,
                    )
                    .clicked()
                    {
                        if let Some(eid) = selected_entity {
                            let reset_yaw = ui.input(|i| i.modifiers.shift);
                            out.status_message = level_entity_rotation(
                                &host.state.world,
                                eid,
                                reset_yaw,
                                commands_out,
                            );
                        }
                    }

                    if rail_icon_button(
                        ui,
                        RailIcon::Randomize,
                        false,
                        has_sel,
                        Color32::from_rgb(198, 138, 255),
                        t("level_tools.randomize_tip") /* Randomize Natural Variation (Yaw + Scale Jitter + Optional Tilt) */,
                    )
                    .clicked()
                    {
                        if let Some(eid) = selected_entity {
                            out.status_message = randomize_entity_variation(
                                &host.state.world,
                                &mut host.state.assets,
                                eid,
                                state,
                                commands_out,
                            );
                        }
                    }

                    draw_rail_divider(ui);

                    // ── Group 4: Tool Options Drawer ──
                    if rail_icon_button(
                        ui,
                        RailIcon::Settings,
                        state.drawer_open,
                        true,
                        theme::ACCENT_BLUE,
                        t("level_tools.drawer_tip") /* Open / Close Level-Design Tool Options Drawer */,
                    )
                    .clicked()
                    {
                        state.drawer_open = !state.drawer_open;
                    }
                });
            });
        actual_rail_rect = frame_resp.response.rect;
    });

    if ui.rect_contains_pointer(actual_rail_rect) {
        out.consumed_pointer = true;
        out.consumed_click = true;
    }

    // ── 3. Pop-Out Tool Options Drawer (to the left of the rail) ──
    if state.drawer_open && !state.collapsed {
        let dw = 232.0_f32.min((viewport_rect.width() - rail_w - 28.0).max(168.0));
        let dh = (viewport_rect.height() - top_inset - 14.0).max(160.0);
        let d_bounds = Rect::from_min_size(
            pos2(actual_rail_rect.left() - dw - 6.0, actual_rail_rect.top()),
            vec2(dw, dh),
        );
        let mut drawer_rect = Rect::NOTHING;
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(d_bounds), |ui| {
            let d_resp = egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(18, 22, 31, 236))
                .stroke(Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(78, 92, 120, 210),
                ))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(dw - 16.0);
                    ui.horizontal(|ui| {
                        let (ir, _) = ui.allocate_exact_size(Vec2::splat(13.0), Sense::hover());
                        paint_rail_icon(
                            ui.painter(),
                            ir,
                            RailIcon::RaySnap,
                            Color32::from_rgb(76, 196, 255),
                        );
                        ui.label(
                            egui::RichText::new(t("level_tools.drawer_title") /* Level-Design Tools */)
                                .strong()
                                .size(12.0),
                        );
                    });
                    ui.separator();

                    // Stamp brush source selector (Selected Entity or any catalog ActorTemplate)
                    let current_brush_label = state
                        .active_place_template_id
                        .and_then(find_actor_template)
                        .map(|tmpl| tmpl.display_label())
                        .unwrap_or(t("level_tools.selected_entity") /* Selected Entity */);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(t("level_tools.stamp_source") /* Stamp Source */)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        egui::ComboBox::from_id_salt("level_tools_stamp_source")
                            .width(126.0)
                            .selected_text(current_brush_label)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(
                                        state.active_place_template_id.is_none(),
                                        t("level_tools.selected_entity") /* Selected Entity */,
                                    )
                                    .clicked()
                                {
                                    state.select_entity_stamp_source(selected_entity);
                                }
                                ui.separator();
                                for tmpl in actor_catalog() {
                                    let is_sel =
                                        state.active_place_template_id == Some(tmpl.id);
                                    if ui.selectable_label(is_sel, tmpl.display_label()).clicked() {
                                        state.set_stamp_template(tmpl.id);
                                        out.request_select_gizmo_tab = true;
                                        out.status_message = Some(tf(
                                            "level_tools.status_brush_selected",
                                            &[("name", &tmpl.display_label())],
                                        ) /* Ray Stamp Brush set to '{name}' — click in Viewport to place (RMB / Esc to exit) */);
                                    }
                                }
                            });
                    });
                    ui.add_space(4.0);

                    // Rotation step selector + 180° flip
                    ui.label(
                        egui::RichText::new(t("level_tools.rot_step_label") /* Rotation Step ([ / ]) */)
                            .size(10.5)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        for deg in [15.0f32, 30.0, 45.0, 90.0] {
                            let active = (state.rot_step_deg - deg).abs() < 0.1;
                            if ui.selectable_label(active, format!("{deg:.0}°")).clicked() {
                                state.rot_step_deg = deg;
                            }
                        }
                        if ui
                            .add_enabled(has_sel, egui::Button::new("180°").small())
                            .on_hover_text(t("level_tools.flip_180_tip") /* Flip Selected 180° around Y */)
                            .clicked()
                        {
                            if let Some(eid) = selected_entity {
                                out.status_message =
                                    rotate_entity_yaw(&host.state.world, eid, 180.0, commands_out);
                            }
                        }
                    });
                    ui.add_space(4.0);

                    // Scale step selector + 1× reset + keep bottom grounded
                    ui.label(
                        egui::RichText::new(t("level_tools.scale_step_label") /* Scale Step (- / =) */)
                            .size(10.5)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        for pct in [10.0f32, 15.0, 25.0, 50.0] {
                            let active = (state.scale_step_pct - pct).abs() < 0.1;
                            if ui.selectable_label(active, format!("{pct:.0}%")).clicked() {
                                state.scale_step_pct = pct;
                            }
                        }
                        if ui
                            .add_enabled(has_sel, egui::Button::new("1×").small())
                            .on_hover_text(t("level_tools.reset_scale_tip") /* Reset Scale to (1, 1, 1) */)
                            .clicked()
                        {
                            if let Some(eid) = selected_entity {
                                out.status_message = reset_entity_scale(
                                    &host.state.world,
                                    &mut host.state.assets,
                                    eid,
                                    state.keep_bottom_on_scale,
                                    commands_out,
                                );
                            }
                        }
                    });
                    ui.checkbox(
                        &mut state.keep_bottom_on_scale,
                        t("level_tools.keep_bottom_on_scale") /* Anchor bottom when scaling */,
                    );
                    ui.add_space(4.0);

                    // Surface snapping offset & Grid step
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(t("level_tools.surface_offset") /* Surface Offset */)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        ui.add(
                            egui::DragValue::new(&mut state.surface_offset)
                                .speed(0.01)
                                .range(-0.5..=1.0)
                                .fixed_decimals(2)
                                .suffix(" m"),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        ui.label(
                            egui::RichText::new(t("level_tools.grid_step") /* Grid */)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        for step in [0.1f32, 0.25, 0.5, 1.0] {
                            let active = (gizmos.snap.grid_step - step).abs() < 0.005;
                            if ui.selectable_label(active, format!("{step}")).clicked() {
                                gizmos.snap.grid_step = step;
                            }
                        }
                    });
                    ui.add_space(4.0);
                    ui.separator();

                    // Natural scatter / randomize settings
                    ui.label(
                        egui::RichText::new(t("level_tools.variation_header") /* Random / Stamp Variation */)
                            .size(10.5)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.checkbox(
                        &mut state.stamp_randomize,
                        t("level_tools.stamp_randomize") /* Auto-randomize on Stamp */,
                    );
                    ui.checkbox(
                        &mut state.random_yaw,
                        t("level_tools.random_yaw") /* Random Yaw (0°..360°) */,
                    );
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(t("level_tools.scale_jitter") /* Scale Jitter */)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        let mut pct = state.random_scale_jitter * 100.0;
                        if ui
                            .add(
                                egui::DragValue::new(&mut pct)
                                    .speed(1.0)
                                    .range(0.0..=50.0)
                                    .fixed_decimals(0)
                                    .suffix("%"),
                            )
                            .changed()
                        {
                            state.random_scale_jitter = (pct * 0.01).clamp(0.0, 0.5);
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(t("level_tools.tilt_jitter") /* Organic Tilt */)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        ui.add(
                            egui::DragValue::new(&mut state.random_tilt_deg)
                                .speed(0.5)
                                .range(0.0..=20.0)
                                .fixed_decimals(1)
                                .suffix("°"),
                        );
                    });

                    ui.add_space(4.0);
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if ui
                            .add_enabled(
                                has_sel,
                                egui::Button::new(t("level_tools.snap_grid_now") /* Snap Grid */).small(),
                            )
                            .clicked()
                        {
                            if let Some(eid) = selected_entity {
                                out.status_message = snap_entity_to_grid(
                                    &host.state.world,
                                    eid,
                                    gizmos.snap.grid_step,
                                    commands_out,
                                );
                            }
                        }
                        if ui
                            .add_enabled(
                                has_sel,
                                egui::Button::new(t("level_tools.reset_rot_btn") /* Reset Rot */).small(),
                            )
                            .clicked()
                        {
                            if let Some(eid) = selected_entity {
                                out.status_message = level_entity_rotation(
                                    &host.state.world,
                                    eid,
                                    true,
                                    commands_out,
                                );
                            }
                        }
                    });

                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(
                            t("level_tools.hotkeys_hint") /* Ctrl+W Ray · Ctrl+Shift+W Clone · End Drop · [/] Yaw · -/= Scale */,
                        )
                        .size(9.5)
                        .color(theme::TEXT_MUTED),
                    );
                });
            drawer_rect = d_resp.response.rect;
        });
        if ui.rect_contains_pointer(drawer_rect) {
            out.consumed_pointer = true;
            out.consumed_click = true;
        }
    }

    // ── 4. Keyboard Shortcuts (`Ctrl+W`, `Ctrl+Shift+W`, `End`, `[` / `]`, `-` / `=`, `Esc`) ──
    if !wants_kb {
        let (
            ctrl_w,
            ctrl_shift_w,
            key_end,
            key_lbracket,
            key_rbracket,
            key_minus,
            key_plus,
            key_esc,
        ) = ui.ctx().input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            let no_mod =
                !ctrl && !i.modifiers.alt && !i.modifiers.shift && !i.pointer.secondary_down();
            (
                ctrl && !i.modifiers.shift && !i.modifiers.alt && i.key_pressed(egui::Key::W),
                ctrl && i.modifiers.shift && !i.modifiers.alt && i.key_pressed(egui::Key::W),
                no_mod && i.key_pressed(egui::Key::End),
                no_mod && i.key_pressed(egui::Key::OpenBracket),
                no_mod && i.key_pressed(egui::Key::CloseBracket),
                no_mod && i.key_pressed(egui::Key::Minus),
                no_mod && (i.key_pressed(egui::Key::Equals) || i.key_pressed(egui::Key::Plus)),
                i.key_pressed(egui::Key::Escape),
            )
        });

        if key_esc && state.is_modal_active() {
            state.cancel_mode();
        }

        if let Some(eid) = selected_entity {
            let grid_snap = gizmos.snap.enabled.then_some(gizmos.snap.grid_step);
            if ctrl_w {
                let ptr = ui
                    .ctx()
                    .pointer_hover_pos()
                    .filter(|p| viewport_rect.contains(*p))
                    .unwrap_or_else(|| viewport_rect.center());
                let (u, v, aspect) = pointer_to_uv_aspect(viewport_rect, ptr);
                let fallback_y = entity_transforms(&host.state.world, eid)
                    .map(|(_, g, _)| g.transform_point3(Vec3::ZERO).y.min(0.0))
                    .unwrap_or(0.0);
                if let Some(hit) = screen_uv_ray_hit_surface(
                    &host.state.world,
                    &mut host.state.assets,
                    camera,
                    u,
                    v,
                    aspect,
                    Some(eid),
                    fallback_y,
                ) {
                    out.status_message = snap_entity_to_hit(
                        &host.state.world,
                        &mut host.state.assets,
                        eid,
                        hit,
                        state,
                        grid_snap,
                        commands_out,
                    );
                }
            } else if ctrl_shift_w {
                let ptr = ui
                    .ctx()
                    .pointer_hover_pos()
                    .filter(|p| viewport_rect.contains(*p))
                    .unwrap_or_else(|| viewport_rect.center());
                let (u, v, aspect) = pointer_to_uv_aspect(viewport_rect, ptr);
                let (_, global, _) = entity_transforms(&host.state.world, eid).unwrap_or((
                    Transform::default(),
                    Mat4::IDENTITY,
                    Mat4::IDENTITY,
                ));
                let fallback_y = global.transform_point3(Vec3::ZERO).y.min(0.0);
                if let Some(hit) = screen_uv_ray_hit_surface(
                    &host.state.world,
                    &mut host.state.assets,
                    camera,
                    u,
                    v,
                    aspect,
                    Some(eid),
                    fallback_y,
                ) {
                    out.status_message = clone_entity_to_hit(
                        &host.state.world,
                        &mut host.state.assets,
                        eid,
                        hit,
                        state,
                        grid_snap,
                        false,
                        None,
                        commands_out,
                    );
                }
            } else if key_end {
                out.status_message = drop_entity_to_floor(
                    &host.state.world,
                    &mut host.state.assets,
                    eid,
                    state,
                    commands_out,
                );
            } else if key_lbracket {
                out.status_message = rotate_entity_yaw(
                    &host.state.world,
                    eid,
                    -state.rot_step_deg,
                    commands_out,
                );
            } else if key_rbracket {
                out.status_message = rotate_entity_yaw(
                    &host.state.world,
                    eid,
                    state.rot_step_deg,
                    commands_out,
                );
            } else if key_minus {
                let f = 1.0 / (1.0 + state.scale_step_pct * 0.01);
                out.status_message = scale_entity_factor(
                    &host.state.world,
                    &mut host.state.assets,
                    eid,
                    f,
                    state.keep_bottom_on_scale,
                    commands_out,
                );
            } else if key_plus {
                let f = 1.0 + state.scale_step_pct * 0.01;
                out.status_message = scale_entity_factor(
                    &host.state.world,
                    &mut host.state.assets,
                    eid,
                    f,
                    state.keep_bottom_on_scale,
                    commands_out,
                );
            }
        }
    }

    // ── 5. Interactive Continuous `RayPlace` / `RayStamp` Overlay & Click Handling ──
    if state.is_modal_active() && !out.consumed_pointer {
        let pointer_in_vp = ui
            .ctx()
            .pointer_hover_pos()
            .filter(|p| viewport_rect.contains(*p));
        let rmb_clicked = viewport_resp.clicked_by(egui::PointerButton::Secondary);
        if rmb_clicked {
            state.cancel_mode();
            out.consumed_click = true;
        } else if let Some(ptr) = pointer_in_vp {
            let (u, v, aspect) = pointer_to_uv_aspect(viewport_rect, ptr);
            let excluded = match state.active_mode {
                LevelToolMode::RayPlace => selected_entity,
                LevelToolMode::RayStamp | LevelToolMode::None => None,
            };
            let ref_entity = match state.active_mode {
                LevelToolMode::RayStamp => state.stamp_source_entity.or(selected_entity),
                _ => selected_entity,
            };
            let fallback_y = ref_entity
                .and_then(|eid| entity_transforms(&host.state.world, eid))
                .map(|(_, g, _)| g.transform_point3(Vec3::ZERO).y.min(0.0))
                .unwrap_or(0.0);

            if let Some(hit) = screen_uv_ray_hit_surface(
                &host.state.world,
                &mut host.state.assets,
                camera,
                u,
                v,
                aspect,
                excluded,
                fallback_y,
            ) {
                let (accent, badge) = match state.active_mode {
                    LevelToolMode::RayPlace => (
                        Color32::from_rgb(76, 196, 255),
                        t("level_tools.mode_ray_place_badge") /* Ray Snap (LMB / RMB exit) */,
                    ),
                    LevelToolMode::RayStamp => (
                        Color32::from_rgb(82, 224, 152),
                        t("level_tools.mode_ray_stamp_badge") /* Ray Stamp (LMB / RMB exit) */,
                    ),
                    LevelToolMode::None => (theme::ACCENT_BLUE, ""),
                };
                draw_ray_target_preview(ui, viewport_rect, camera, virt_size, hit, accent, badge);

                if viewport_resp.clicked_by(egui::PointerButton::Primary) {
                    out.consumed_click = true;
                    let grid_snap = gizmos.snap.enabled.then_some(gizmos.snap.grid_step);
                    match state.active_mode {
                        LevelToolMode::RayPlace => {
                            if let Some(eid) = selected_entity {
                                out.status_message = snap_entity_to_hit(
                                    &host.state.world,
                                    &mut host.state.assets,
                                    eid,
                                    hit,
                                    state,
                                    grid_snap,
                                    commands_out,
                                );
                            }
                        }
                        LevelToolMode::RayStamp => {
                            let apply_rand = state.stamp_randomize;
                            if let Some(tid) = state.active_place_template_id {
                                if let Some(tmpl) = find_actor_template(tid) {
                                    out.status_message = Some(spawn_actor_template_at_hit(
                                        &host.state.world,
                                        tmpl,
                                        selected_entity,
                                        hit,
                                        state,
                                        grid_snap,
                                        apply_rand,
                                        commands_out,
                                    ));
                                    out.suppress_spawn_auto_select = true;
                                }
                            } else if let Some(src_eid) =
                                state.stamp_source_entity.or(selected_entity)
                            {
                                // Lock the source entity on first stamp if not already locked
                                state.stamp_source_entity = Some(src_eid);
                                let serial = state.next_stamp_serial();
                                out.status_message = clone_entity_to_hit(
                                    &host.state.world,
                                    &mut host.state.assets,
                                    src_eid,
                                    hit,
                                    state,
                                    grid_snap,
                                    apply_rand,
                                    Some(serial),
                                    commands_out,
                                );
                                out.suppress_spawn_auto_select = true;
                            }
                        }
                        LevelToolMode::None => {}
                    }
                }
            }
        }
    }

    out
}
