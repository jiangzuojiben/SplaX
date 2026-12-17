//! Dockable Elemental Reaction & Brush Debugger (`EditorTab::ElementDebugger`)
//! plus 3D Viewport Element Badges, Wind Direction Arrows, and Play-mode Test Sprayer.

use crate::gizmos::Projector;
use crate::i18n::{UiLanguage, current_language, t, tf};
use crate::theme;
use egui::{Color32, Pos2, Rect, RichText, Stroke, Vec2};
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{EffectiveActive, EntityId, Name, Parent};
use engine_ecs::world::GameWorld;
use engine_element::{
    ElementBrushComp, ElementType, ElementalComp, ReactionKind, WeightClass, entity_world_pos,
    resolve_reaction,
};
use engine_runtime::host::EngineHost;
use glam::Vec3;
use std::collections::HashMap;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ElementDebugSubTab {
    #[default]
    Entities,
    Matrix,
    Log,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ElementTraitFilter {
    #[default]
    All,
    Solidified,
    Light,
    DualElement,
    Brush,
}

/// Persistent UI state for Studio's Element Debugger & 3D Viewport Element Overlay / Test Sprayer.
#[derive(Clone, Debug)]
pub struct ElementDebugPanelState {
    pub sub_tab: ElementDebugSubTab,
    pub show_viewport_overlay: bool,
    pub spray_mode_enabled: bool,
    pub active_test_element: ElementType,
    pub filter_element: Option<ElementType>,
    pub filter_trait: ElementTraitFilter,
    pub search: String,
    pub clear_log_requested: bool,
}

impl Default for ElementDebugPanelState {
    fn default() -> Self {
        Self {
            sub_tab: ElementDebugSubTab::Entities,
            show_viewport_overlay: true,
            spray_mode_enabled: false,
            active_test_element: ElementType::Fire,
            filter_element: None,
            filter_trait: ElementTraitFilter::All,
            search: String::new(),
            clear_log_requested: false,
        }
    }
}

/// Deferred runtime actions emitted by the Element Debugger panel or Viewport Test Sprayer.
#[derive(Clone, Debug, Default)]
pub struct ElementDebugActions {
    pub apply_to_entity: Option<(EntityId, ElementType)>,
    pub spray_ray: Option<(ElementType, [f32; 3], [f32; 3])>,
    pub select_entity: Option<EntityId>,
    pub start_play: bool,
    pub clear_log: bool,
}

pub fn elem_color32(e: ElementType) -> Color32 {
    let [r, g, b] = e.color_rgb();
    Color32::from_rgb(r, g, b)
}

pub fn elem_short_label(e: ElementType) -> &'static str {
    if current_language() == UiLanguage::ZhCn {
        e.label_zh()
    } else {
        e.label_en()
    }
}

pub fn reaction_short_label(r: ReactionKind) -> &'static str {
    if current_language() == UiLanguage::ZhCn {
        r.label_zh()
    } else {
        r.label_en()
    }
}

pub fn reaction_description(r: ReactionKind) -> &'static str {
    if current_language() == UiLanguage::ZhCn {
        r.description_zh()
    } else {
        r.description_en()
    }
}

/// Draw the dockable `元素调试台` (`Element Debugger`) panel.
pub fn draw_element_debugger_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    state: &mut ElementDebugPanelState,
    selected_entity: Option<EntityId>,
    actions: &mut ElementDebugActions,
) {
    let is_playing = host.mode.is_playing();
    let world = host.active_world();

    // ── Header Control Strip ──
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
        ui.checkbox(
            &mut state.show_viewport_overlay,
            t("elem_debug.overlay_toggle") /* 3D Viewport Badges & Wind */,
        );
        ui.separator();

        let spray_btn_col = if state.spray_mode_enabled {
            elem_color32(state.active_test_element)
        } else {
            theme::TEXT_SECONDARY
        };
        let spray_btn = egui::Button::new(
            RichText::new(t("elem_debug.spray_tool") /* Viewport Test Brush */)
                .size(11.5)
                .color(if state.spray_mode_enabled {
                    Color32::from_rgb(16, 18, 22)
                } else {
                    spray_btn_col
                }),
        )
        .fill(if state.spray_mode_enabled {
            spray_btn_col
        } else {
            theme::BG_CARD
        });
        if ui
            .add(spray_btn)
            .on_hover_text(
                t("elem_debug.spray_tool_tip") /* In Play mode, click anywhere in the Scene viewport to throw elemental Gaussian splat particles. */,
            )
            .clicked()
        {
            state.spray_mode_enabled = !state.spray_mode_enabled;
        }

        if !is_playing {
            if ui
                .small_button(t("elem_debug.enter_play") /* ▶ Enter Play to Test */)
                .clicked()
            {
                actions.start_play = true;
            }
        } else {
            ui.label(
                RichText::new(tf(
                    "elem_debug.live_stats",
                    &[
                        ("proj", &host.element_runtime.projectiles.len()),
                        ("reactions", &host.element_runtime.total_reactions),
                    ],
                ) /* Live · {proj} splats · {reactions} reactions */)
                .size(11.0)
                .color(theme::PLAY_GREEN),
            );
        }
    });

    // ── Active Test Element Picker Bar ──
    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(t("elem_debug.test_element_lbl") /* Test Element: */)
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        for &elem in &ElementType::ACTIVE {
            let active = state.active_test_element == elem;
            let col = elem_color32(elem);
            let btn = egui::Button::new(
                RichText::new(elem_short_label(elem))
                    .size(11.0)
                    .strong()
                    .color(if active {
                        Color32::from_rgb(14, 16, 20)
                    } else {
                        col
                    }),
            )
            .fill(if active { col } else { theme::BG_CARD })
            .stroke(Stroke::new(1.0, col.linear_multiply(if active { 1.0 } else { 0.45 })));
            if ui.add(btn).clicked() {
                state.active_test_element = elem;
            }
        }
        if is_playing {
            if let Some(sel) = selected_entity {
                ui.separator();
                if ui
                    .small_button(tf(
                        "elem_debug.apply_to_selected",
                        &[("elem", &elem_short_label(state.active_test_element))],
                    ) /* Apply {elem} to Selected */)
                    .clicked()
                {
                    actions.apply_to_entity = Some((sel, state.active_test_element));
                }
            }
        }
    });

    ui.separator();

    // ── Sub-Tab Selector ──
    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut state.sub_tab,
            ElementDebugSubTab::Entities,
            t("elem_debug.tab.entities") /* Scene Elements */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            ElementDebugSubTab::Matrix,
            t("elem_debug.tab.matrix") /* 7×7 Reaction Matrix */,
        );
        let log_label = tf(
            "elem_debug.tab.log",
            &[("count", &host.element_runtime.reaction_log.len())],
        ) /* Reaction Log ({count}) */;
        ui.selectable_value(&mut state.sub_tab, ElementDebugSubTab::Log, log_label);
    });
    ui.add_space(4.0);

    match state.sub_tab {
        ElementDebugSubTab::Entities => {
            draw_scene_elements_tab(ui, world, is_playing, state, selected_entity, actions);
        }
        ElementDebugSubTab::Matrix => {
            draw_reaction_matrix_tab(ui, is_playing, state, selected_entity, actions);
        }
        ElementDebugSubTab::Log => {
            draw_reaction_log_tab(ui, host, actions);
        }
    }
}

fn draw_scene_elements_tab(
    ui: &mut egui::Ui,
    world: &GameWorld,
    is_playing: bool,
    state: &mut ElementDebugPanelState,
    selected_entity: Option<EntityId>,
    actions: &mut ElementDebugActions,
) {
    // Filter bar
    ui.horizontal_wrapped(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .hint_text(t("elem_debug.search_hint") /* Search entity name... */)
                .desired_width(140.0),
        );
        egui::ComboBox::from_id_salt("elem_debug_filter_elem")
            .selected_text(match state.filter_element {
                None => t("elem_debug.filter.all_elements") /* All Elements */,
                Some(e) => elem_short_label(e),
            })
            .width(92.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.filter_element,
                    None,
                    t("elem_debug.filter.all_elements") /* All Elements */,
                );
                for &e in &ElementType::ALL {
                    ui.selectable_value(&mut state.filter_element, Some(e), elem_short_label(e));
                }
            });
        egui::ComboBox::from_id_salt("elem_debug_filter_trait")
            .selected_text(match state.filter_trait {
                ElementTraitFilter::All => t("elem_debug.trait.all") /* All Traits */,
                ElementTraitFilter::Solidified => t("elem_debug.trait.solidified") /* Solidified */,
                ElementTraitFilter::Light => t("elem_debug.trait.light") /* Light */,
                ElementTraitFilter::DualElement => t("elem_debug.trait.dual") /* Dual-Element */,
                ElementTraitFilter::Brush => t("elem_debug.trait.brush") /* Brush Holder */,
            })
            .width(98.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.filter_trait,
                    ElementTraitFilter::All,
                    t("elem_debug.trait.all") /* All Traits */,
                );
                ui.selectable_value(
                    &mut state.filter_trait,
                    ElementTraitFilter::Solidified,
                    t("elem_debug.trait.solidified") /* Solidified */,
                );
                ui.selectable_value(
                    &mut state.filter_trait,
                    ElementTraitFilter::Light,
                    t("elem_debug.trait.light") /* Light */,
                );
                ui.selectable_value(
                    &mut state.filter_trait,
                    ElementTraitFilter::DualElement,
                    t("elem_debug.trait.dual") /* Dual-Element */,
                );
                ui.selectable_value(
                    &mut state.filter_trait,
                    ElementTraitFilter::Brush,
                    t("elem_debug.trait.brush") /* Brush Holder */,
                );
            });
    });
    ui.add_space(4.0);

    // Precompute hierarchy depth so nested multi-part composite objects read cleanly!
    let mut parent_map: HashMap<EntityId, EntityId> = HashMap::new();
    for &id in world.entity_ids() {
        if let Some(p) = world.get_comp::<Parent>(id) {
            parent_map.insert(id, p.0);
        }
    }
    let query_lower = state.search.trim().to_ascii_lowercase();

    egui::ScrollArea::vertical()
        .id_salt("elem_debug_entities_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut shown = 0usize;
            for &id in world.entity_ids() {
                let elem_opt = world.get_comp::<ElementalComp>(id).map(|e| (*e).clone());
                let brush_opt = world.get_comp::<ElementBrushComp>(id).map(|b| (*b).clone());
                if elem_opt.is_none() && brush_opt.is_none() {
                    continue;
                }

                let name = world
                    .get_comp::<Name>(id)
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|| format!("Entity#{}", id.0));
                if !query_lower.is_empty() && !name.to_ascii_lowercase().contains(&query_lower) {
                    continue;
                }

                if let Some(fe) = state.filter_element {
                    let matches_elem = elem_opt.as_ref().is_some_and(|e| {
                        e.primary == fe || e.secondary == Some(fe)
                    }) || brush_opt.as_ref().is_some_and(|b| b.dipped_element == fe);
                    if !matches_elem {
                        continue;
                    }
                }
                match state.filter_trait {
                    ElementTraitFilter::All => {}
                    ElementTraitFilter::Solidified => {
                        if !elem_opt.as_ref().is_some_and(|e| e.solidified) {
                            continue;
                        }
                    }
                    ElementTraitFilter::Light => {
                        if !elem_opt
                            .as_ref()
                            .is_some_and(|e| e.weight == WeightClass::Light)
                        {
                            continue;
                        }
                    }
                    ElementTraitFilter::DualElement => {
                        if !elem_opt.as_ref().is_some_and(|e| e.secondary.is_some()) {
                            continue;
                        }
                    }
                    ElementTraitFilter::Brush => {
                        if brush_opt.is_none() {
                            continue;
                        }
                    }
                }

                shown += 1;
                let mut depth = 0usize;
                let mut cur = id;
                while let Some(&pid) = parent_map.get(&cur) {
                    if depth >= 6 {
                        break;
                    }
                    depth += 1;
                    cur = pid;
                }
                let active = world
                    .get_comp::<EffectiveActive>(id)
                    .map(|a| a.0)
                    .unwrap_or(true);
                let is_sel = selected_entity == Some(id);

                egui::Frame::NONE
                    .fill(if is_sel {
                        theme::ACCENT_BLUE_DIM
                    } else if shown % 2 == 0 {
                        theme::BG_WINDOW
                    } else {
                        Color32::TRANSPARENT
                    })
                    .corner_radius(3.0)
                    .inner_margin(egui::Margin::symmetric(6, 3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if depth > 0 {
                                ui.add_space((depth as f32) * 12.0);
                                ui.label(RichText::new("└").size(10.5).color(theme::TEXT_MUTED));
                            }
                            let name_col = if !active {
                                theme::TEXT_MUTED
                            } else if is_sel {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            };
                            if ui
                                .add(
                                    egui::Label::new(
                                        RichText::new(&name).size(11.5).color(name_col),
                                    )
                                    .sense(egui::Sense::click()),
                                )
                                .clicked()
                            {
                                actions.select_entity = Some(id);
                            }

                            if let Some(ref e) = elem_opt {
                                draw_element_pill(ui, e.primary);
                                if let Some(sec) = e.secondary {
                                    ui.label(RichText::new("+").size(10.0).color(theme::TEXT_MUTED));
                                    draw_element_pill(ui, sec);
                                }
                                if e.solidified {
                                    draw_small_tag(
                                        ui,
                                        t("elem_debug.badge.solid") /* Solid */,
                                        Color32::from_rgb(245, 194, 78),
                                    );
                                }
                                if e.weight == WeightClass::Light {
                                    draw_small_tag(
                                        ui,
                                        t("elem_debug.badge.light") /* Light */,
                                        Color32::from_rgb(132, 232, 198),
                                    );
                                }
                                let bl = e.effective_burn_level();
                                if bl > 0 && is_playing {
                                    draw_small_tag(
                                        ui,
                                        if bl >= 2 { "🔥Lv2" } else { "🔥Lv1" },
                                        Color32::from_rgb(255, 108, 44),
                                    );
                                }
                                if e.flourishing_remaining_sec > 0.0 && is_playing {
                                    draw_small_tag(ui, "✨", Color32::from_rgb(148, 255, 128));
                                }
                            }

                            if let Some(ref b) = brush_opt {
                                draw_small_tag(
                                    ui,
                                    &format!(
                                        "{} {:.0}/{:.0}",
                                        elem_short_label(b.dipped_element),
                                        b.charge,
                                        b.max_charge
                                    ),
                                    elem_color32(b.dipped_element),
                                );
                            }

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if is_playing && active && elem_opt.is_some() {
                                        if ui
                                            .small_button(format!(
                                                "+{}",
                                                elem_short_label(state.active_test_element)
                                            ))
                                            .on_hover_text(
                                                t("elem_debug.apply_row_tip") /* Apply selected test element directly onto this object */,
                                            )
                                            .clicked()
                                        {
                                            actions.apply_to_entity =
                                                Some((id, state.active_test_element));
                                        }
                                    }
                                },
                            );
                        });
                    });
            }

            if shown == 0 {
                ui.add_space(12.0);
                ui.weak(
                    t("elem_debug.no_entities") /* No elemental entities in this scene. Add an Elemental component in Properties or place one from Place Actors. */,
                );
            }
        });
}

fn draw_reaction_matrix_tab(
    ui: &mut egui::Ui,
    is_playing: bool,
    state: &mut ElementDebugPanelState,
    selected_entity: Option<EntityId>,
    actions: &mut ElementDebugActions,
) {
    ui.label(
        RichText::new(
            t("elem_debug.matrix_hint") /* Ordered Matrix: Row = Target Element (Scene Object), Column = Applied Element (Brush Particle). Click a cell in Play mode to apply onto the selected entity. */,
        )
        .size(11.0)
        .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);

    egui::ScrollArea::both()
        .id_salt("elem_debug_matrix_scroll")
        .show(ui, |ui| {
            egui::Grid::new("elem_reaction_matrix_grid")
                .striped(true)
                .spacing([4.0, 4.0])
                .show(ui, |ui| {
                    // Top-left corner header
                    ui.label(
                        RichText::new(t("elem_debug.matrix_corner") /* Target \ Applied */)
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    for &applied in &ElementType::ACTIVE {
                        ui.centered_and_justified(|ui| {
                            draw_element_pill(ui, applied);
                        });
                    }
                    ui.end_row();

                    for &target in &ElementType::ACTIVE {
                        draw_element_pill(ui, target);
                        for &applied in &ElementType::ACTIVE {
                            let reaction = resolve_reaction(target, applied);
                            let [r, g, b] = reaction.color_rgb();
                            let bg = if reaction.is_none() {
                                Color32::from_rgba_unmultiplied(38, 42, 50, 140)
                            } else {
                                Color32::from_rgba_unmultiplied(r, g, b, 52)
                            };
                            let fg = if reaction.is_none() {
                                theme::TEXT_MUTED
                            } else {
                                Color32::from_rgb(r, g, b)
                            };
                            let text = if reaction.is_none() {
                                "—"
                            } else {
                                reaction_short_label(reaction)
                            };
                            let btn = egui::Button::new(RichText::new(text).size(10.5).color(fg))
                                .fill(bg)
                                .min_size(Vec2::new(66.0, 22.0));
                            let resp = ui.add(btn).on_hover_text(format!(
                                "{} + {} → {}\n{}",
                                elem_short_label(target),
                                elem_short_label(applied),
                                reaction_short_label(reaction),
                                reaction_description(reaction)
                            ));
                            if resp.clicked() {
                                state.active_test_element = applied;
                                if is_playing {
                                    if let Some(sel) = selected_entity {
                                        actions.apply_to_entity = Some((sel, applied));
                                    }
                                }
                            }
                        }
                        ui.end_row();
                    }
                });
        });
}

fn draw_reaction_log_tab(
    ui: &mut egui::Ui,
    host: &EngineHost,
    actions: &mut ElementDebugActions,
) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(tf(
                "elem_debug.log_total",
                &[("total", &host.element_runtime.total_reactions)],
            ) /* Total triggered: {total} */)
            .size(11.0)
            .color(theme::TEXT_MUTED),
        );
        if ui
            .small_button(t("elem_debug.clear_log") /* Clear Log */)
            .clicked()
        {
            actions.clear_log = true;
        }
    });
    ui.add_space(4.0);

    egui::ScrollArea::vertical()
        .id_salt("elem_debug_log_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if host.element_runtime.reaction_log.is_empty() {
                ui.weak(
                    t("elem_debug.log_empty") /* No reactions recorded yet. Enter Play mode and throw elements with the brush or Viewport Test Brush! */,
                );
                return;
            }
            for rec in host.element_runtime.reaction_log.iter().rev() {
                let [r, g, b] = rec.reaction.color_rgb();
                let rcol = Color32::from_rgb(r, g, b);
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(r, g, b, 20))
                    .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(r, g, b, 64)))
                    .corner_radius(3.0)
                    .inner_margin(egui::Margin::symmetric(6, 4))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("#{} [{:.1}s]", rec.seq, rec.time_sec))
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            );
                            if ui
                                .add(
                                    egui::Label::new(
                                        RichText::new(&rec.target_name)
                                            .size(11.0)
                                            .strong()
                                            .color(theme::TEXT_PRIMARY),
                                    )
                                    .sense(egui::Sense::click()),
                                )
                                .clicked()
                            {
                                actions.select_entity = Some(rec.target_entity);
                            }
                            draw_element_pill(ui, rec.target_element);
                            ui.label(RichText::new("+").size(10.0).color(theme::TEXT_MUTED));
                            draw_element_pill(ui, rec.applied_element);
                            ui.label(RichText::new("→").size(10.5).color(theme::TEXT_MUTED));
                            ui.label(
                                RichText::new(reaction_short_label(rec.reaction))
                                    .size(11.5)
                                    .strong()
                                    .color(rcol),
                            );
                            if rec.target_solidified {
                                draw_small_tag(
                                    ui,
                                    t("elem_debug.badge.solid") /* Solid */,
                                    Color32::from_rgb(245, 194, 78),
                                );
                            }
                        });
                        if !rec.detail.is_empty() {
                            ui.label(
                                RichText::new(&rec.detail)
                                    .size(10.0)
                                    .color(theme::TEXT_SECONDARY),
                            );
                        }
                    });
                ui.add_space(2.0);
            }
        });
}

fn draw_element_pill(ui: &mut egui::Ui, elem: ElementType) {
    let col = elem_color32(elem);
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 38))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 140),
        ))
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(
                RichText::new(elem_short_label(elem))
                    .size(10.5)
                    .strong()
                    .color(col),
            );
        });
}

fn draw_small_tag(ui: &mut egui::Ui, text: &str, col: Color32) {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 28))
        .corner_radius(2.0)
        .inner_margin(egui::Margin::symmetric(4, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(9.5).color(col));
        });
}

/// Draw crisp 3D Viewport elemental badges, Wind directional arrows, and per-splat zone circles.
pub fn draw_element_viewport_overlay(
    ui: &egui::Ui,
    viewport_rect: Rect,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    world: &GameWorld,
    selected: Option<EntityId>,
    state: &ElementDebugPanelState,
    is_playing: bool,
) {
    if !viewport_rect.is_positive() {
        return;
    }
    let painter = ui.painter_at(viewport_rect);
    let proj = Projector::new(camera, viewport_rect, virt_size.0.max(1), virt_size.1.max(1));

    for &id in world.entity_ids() {
        let is_sel = selected == Some(id);
        if !state.show_viewport_overlay && !is_sel {
            continue;
        }
        let active = world
            .get_comp::<EffectiveActive>(id)
            .map(|a| a.0)
            .unwrap_or(true);
        if !active {
            continue;
        }
        let Some(elem) = world.get_comp::<ElementalComp>(id) else {
            continue;
        };
        if elem.primary == ElementType::Default && elem.secondary.is_none() && !is_sel {
            continue;
        }

        let pos = entity_world_pos(world, id);

        // Draw 3D Wind Direction Arrow & influence ring for Wind sources!
        if elem.is_wind_source() {
            let dir = elem.normalized_wind_dir();
            let arrow_len = (elem.wind_strength * 1.15).clamp(1.0, 3.6);
            let start = pos + Vec3::new(0.0, 0.35, 0.0);
            let tip = start + dir * arrow_len;
            let wind_col = elem_color32(ElementType::Wind);
            if let (Some(p0), Some(p1)) = (proj.project(start), proj.project(tip)) {
                painter.line_segment([p0, p1], Stroke::new(2.4, wind_col));
                // Arrowhead chevron in screen space
                let d2 = (p1 - p0).normalized();
                let n2 = Vec2::new(-d2.y, d2.x);
                let head_a = p1 - d2 * 9.0 + n2 * 5.0;
                let head_b = p1 - d2 * 9.0 - n2 * 5.0;
                painter.line_segment([p1, head_a], Stroke::new(2.2, wind_col));
                painter.line_segment([p1, head_b], Stroke::new(2.2, wind_col));
            }
            // Influence radius ring on XZ plane when selected or overlay active
            let segs = 24;
            let ring_col = Color32::from_rgba_unmultiplied(
                wind_col.r(),
                wind_col.g(),
                wind_col.b(),
                if is_sel { 130 } else { 55 },
            );
            let mut prev: Option<Pos2> = None;
            for i in 0..=segs {
                let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
                let pt = pos + Vec3::new(ang.cos() * elem.wind_radius, 0.08, ang.sin() * elem.wind_radius);
                let cur = proj.project(pt);
                if let (Some(a), Some(b)) = (prev, cur) {
                    painter.line_segment([a, b], Stroke::new(1.1, ring_col));
                }
                prev = cur;
            }
        }

        // Floating crisp badge above object
        let badge_world = pos + Vec3::new(0.0, 0.85, 0.0);
        if let Some(sp) = proj.project(badge_world) {
            if viewport_rect.contains(sp) {
                let mut text = elem_short_label(elem.primary).to_string();
                if let Some(sec) = elem.secondary {
                    text.push('+');
                    text.push_str(elem_short_label(sec));
                }
                let is_zh = current_language() == UiLanguage::ZhCn;
                if elem.solidified {
                    text.push_str(if is_zh { "·固" } else { "·S" });
                }
                if elem.weight == WeightClass::Light {
                    text.push_str(if is_zh { "·轻" } else { "·L" });
                }
                let bl = elem.effective_burn_level();
                if bl >= 2 && is_playing {
                    text.push_str(" 🔥2");
                } else if bl == 1 && is_playing && elem.primary != ElementType::Fire {
                    text.push_str(" 🔥1");
                }
                if elem.flourishing_remaining_sec > 0.0 && is_playing {
                    text.push_str(" ✨");
                }

                let col = elem_color32(elem.primary);
                let font = egui::FontId::proportional(10.5);
                let galley = painter.layout_no_wrap(text, font, col);
                let bg_rect = Rect::from_center_size(
                    sp,
                    galley.size() + Vec2::new(10.0, 4.0),
                );
                painter.rect_filled(
                    bg_rect,
                    3.0,
                    Color32::from_rgba_unmultiplied(16, 20, 28, if is_sel { 225 } else { 175 }),
                );
                painter.rect_stroke(
                    bg_rect,
                    3.0,
                    Stroke::new(
                        if is_sel { 1.5 } else { 1.0 },
                        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), if is_sel { 230 } else { 140 }),
                    ),
                    egui::StrokeKind::Inside,
                );
                painter.galley(bg_rect.min + Vec2::new(5.0, 2.0), galley, col);
            }
        }
    }

    // Active Viewport Test Sprayer Banner (bottom-center pill when enabled)
    if state.spray_mode_enabled {
        let col = elem_color32(state.active_test_element);
        let msg = if is_playing {
            tf(
                "elem_debug.viewport_spray_banner",
                &[("elem", &elem_short_label(state.active_test_element))],
            ) /* Element Test Brush [{elem}] · Left-Click Viewport to Cast · ESC to Exit */
        } else {
            t("elem_debug.viewport_spray_need_play") /* Element Test Brush armed — Enter Play Mode to Cast */
                .to_string()
        };
        let font = egui::FontId::proportional(11.5);
        let galley = painter.layout_no_wrap(msg, font, Color32::WHITE);
        let center = Pos2::new(viewport_rect.center().x, viewport_rect.bottom() - 24.0);
        let bg = Rect::from_center_size(center, galley.size() + Vec2::new(16.0, 8.0));
        painter.rect_filled(bg, 4.0, Color32::from_rgba_unmultiplied(18, 22, 30, 225));
        painter.rect_stroke(bg, 4.0, Stroke::new(1.5, col), egui::StrokeKind::Inside);
        painter.galley(bg.min + Vec2::new(8.0, 4.0), galley, Color32::WHITE);
    }
}

/// Convert a viewport screen position into a world-space `(origin, dir)` ray matching `OrbitCamera`.
pub fn viewport_screen_ray(
    camera: &OrbitCamera,
    viewport_rect: Rect,
    pointer_pos: Pos2,
    virt_size: (u32, u32),
) -> Option<([f32; 3], [f32; 3])> {
    if !viewport_rect.is_positive() {
        return None;
    }
    let u_norm = ((pointer_pos.x - viewport_rect.min.x) / viewport_rect.width()).clamp(0.0, 1.0);
    let v_norm = ((pointer_pos.y - viewport_rect.min.y) / viewport_rect.height()).clamp(0.0, 1.0);
    let ndc_x = u_norm * 2.0 - 1.0;
    let ndc_y = 1.0 - v_norm * 2.0;

    let uniform = camera.build_uniform(virt_size.0.max(1), virt_size.1.max(1), 0.0);
    let vp = glam::Mat4::from_cols_array_2d(&uniform.view_proj);
    if vp.determinant().abs() < 1e-8 {
        return None;
    }
    let inv_vp = vp.inverse();
    let p_near = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let p_far = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    if p_near.w.abs() < 1e-6 || p_far.w.abs() < 1e-6 {
        return None;
    }
    let near_w = p_near.truncate() / p_near.w;
    let far_w = p_far.truncate() / p_far.w;
    let dir = (far_w - near_w).normalize_or_zero();
    if dir.length_squared() < 1e-6 {
        return None;
    }
    Some((near_w.to_array(), dir.to_array()))
}
